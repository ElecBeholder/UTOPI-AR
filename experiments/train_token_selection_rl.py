"""
用REINFORCE学习最优的visual token选择。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import sys
import os
import json
import numpy as np
import cv2
from decord import VideoReader, cpu

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 配置
VIDEO_NFRAMES = 100
FIXED_RESOLUTION = 532 * 532
KEEP_RATIO = 0.5
NUM_ITERATIONS = 500
LEARNING_RATE = 0.1
NUM_SAMPLES = 5

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255  # VQA.json中的问题索引

# 全局变量存储当前的mask
CURRENT_MASK = None

def main():
    global CURRENT_MASK

    # 加载模型
    print("Loading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        'Qwen/Qwen2.5-VL-7B-Instruct',
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model.eval()

    # 保存原始的token_drop方法
    original_token_drop = model.model.token_drop

    # 定义新的token_drop方法
    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global CURRENT_MASK

        batch_size, seq_len, _ = hidden_states.size()
        vision_start_id = model.config.vision_start_token_id
        vision_end_id = model.config.vision_end_token_id

        sample_input_ids = input_ids[0].squeeze(0)
        start_indices = (sample_input_ids == vision_start_id).nonzero(as_tuple=True)[0]
        end_indices = (sample_input_ids == vision_end_id).nonzero(as_tuple=True)[0]

        visual_indices = []
        for s, e in zip(start_indices, end_indices):
            visual_indices.extend(range(s + 1, e))

        # 创建完整的keep mask
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)

        # 应用我们的mask到visual tokens
        if CURRENT_MASK is not None:
            mask = CURRENT_MASK.to(hidden_states.device)
            for j, idx in enumerate(visual_indices):
                if j < len(mask):
                    keep_mask[idx] = mask[j]

        # 过滤hidden states和position embeddings
        dropped_hidden = hidden_states[0][keep_mask].unsqueeze(0)

        pos_ids = position_ids[:, 0]
        pos_emb1 = position_embeddings[0][:, 0]
        pos_emb2 = position_embeddings[1][:, 0]

        dropped_pos_emb1 = pos_emb1.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)
        dropped_pos_emb2 = pos_emb2.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)
        dropped_pos_ids = pos_ids.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)

        return dropped_hidden, (dropped_pos_emb1, dropped_pos_emb2), dropped_pos_ids

    # 替换token_drop
    model.model.token_drop = custom_token_drop

    # 找到VQA问题
    with open(VQA_JSON_PATH, 'r') as f:
        vqa_data = json.load(f)

    vqa_item = vqa_data[TARGET_INDEX]
    video_name = vqa_item['video_name']

    question = vqa_item['question']
    options = vqa_item['options']
    correct_idx = vqa_item['correct_answer']
    correct_letter = chr(65 + correct_idx)

    print(f"Question: {question}")
    print(f"Correct: {correct_letter}")

    # 准备输入
    video_path = os.path.join(ARIA_VIDEO_BASE, video_name, f"{video_name}.mp4")
    prompt = f"{question}\n\nOptions:\nA. {options[0]}\nB. {options[1]}\nC. {options[2]}\nD. {options[3]}\nE. {options[4]}\n\nAnswer with only A/B/C/D/E."

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": f"file://{video_path}", "nframes": VIDEO_NFRAMES,
             "min_pixels": FIXED_RESOLUTION, "max_pixels": FIXED_RESOLUTION},
            {"type": "text", "text": prompt},
        ],
    }]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)
    inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    inputs = inputs.to("cuda")

    # 计算visual token数量
    vision_start_id = model.config.vision_start_token_id
    vision_end_id = model.config.vision_end_token_id
    input_ids = inputs.input_ids[0]
    start_indices = (input_ids == vision_start_id).nonzero(as_tuple=True)[0]
    end_indices = (input_ids == vision_end_id).nonzero(as_tuple=True)[0]
    num_visual_tokens = sum(e - s - 1 for s, e in zip(start_indices, end_indices))
    print(f"Visual tokens: {num_visual_tokens}")

    # 获取正确答案的token id
    correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]

    # 初始化可学习参数
    logits = torch.zeros(num_visual_tokens, requires_grad=True, device='cuda')
    optimizer = torch.optim.Adam([logits], lr=LEARNING_RATE)

    baseline = 0.0
    best_reward = 0.0

    # 训练循环
    for iteration in range(NUM_ITERATIONS):
        rewards = []
        log_probs_list = []

        for _ in range(NUM_SAMPLES):
            # 采样mask
            probs = torch.sigmoid(logits)
            samples = torch.bernoulli(probs)

            # 确保保留50%的tokens
            num_keep = int(num_visual_tokens * KEEP_RATIO)
            if samples.sum() > num_keep:
                keep_indices = samples.nonzero(as_tuple=True)[0]
                drop = keep_indices[torch.randperm(len(keep_indices))[num_keep:]]
                samples[drop] = 0
            elif samples.sum() < num_keep:
                drop_indices = (1 - samples).nonzero(as_tuple=True)[0]
                add = drop_indices[torch.randperm(len(drop_indices))[:num_keep - int(samples.sum())]]
                samples[add] = 1

            mask = samples.bool()

            # 计算log prob
            log_prob = (mask.float() * probs.log() + (~mask).float() * (1 - probs).log()).sum()

            # 设置mask并forward
            CURRENT_MASK = mask
            with torch.no_grad():
                outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                               drop_absolute=False, video_path=video_path)

            # 获取答案概率
            last_logits = outputs.logits[0, -1, :]
            answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id].item()

            rewards.append(answer_prob)
            log_probs_list.append(log_prob)

            if answer_prob > best_reward:
                best_reward = answer_prob

        # REINFORCE更新
        avg_reward = np.mean(rewards)
        baseline = 0.9 * baseline + 0.1 * avg_reward

        loss = 0
        for log_prob, reward in zip(log_probs_list, rewards):
            loss -= log_prob * (reward - baseline)
        loss /= NUM_SAMPLES

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        probs = torch.sigmoid(logits)
        print(f"Iter {iteration+1}: reward={avg_reward:.4f}, best={best_reward:.4f}, "
              f"prob_range=[{probs.min():.3f}, {probs.max():.3f}]")

    # 保存结果
    final_probs = torch.sigmoid(logits).detach().cpu().numpy()
    results = {
        'video': video_name,
        'question': question,
        'correct': correct_letter,
        'best_reward': best_reward,
        'probabilities': final_probs.tolist(),
    }

    with open(os.path.join(BASE_DIR, f"token_selection_rl_{video_name}.json"), 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nBest reward: {best_reward:.4f}")
    print(f"Top 10 tokens: {np.argsort(final_probs)[-10:][::-1]}")

    # 可视化
    grid_t, grid_h, grid_w = inputs.video_grid_thw[0].tolist()
    h_patches, w_patches = grid_h // 2, grid_w // 2
    tokens_per_temporal_patch = h_patches * w_patches

    # 读取原始视频帧
    vr = VideoReader(video_path, ctx=cpu(0))
    total_frames = len(vr)
    frame_indices = np.linspace(0, total_frames - 1, VIDEO_NFRAMES, dtype=int)
    frames = vr.get_batch(frame_indices).asnumpy()

    # 生成可视化视频
    out_path = os.path.join(BASE_DIR, f"token_vis_rl_{video_name}.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

    # 归一化所有概率到0-1用于可视化
    vis_probs = (final_probs - final_probs.min()) / (final_probs.max() - final_probs.min())

    # temporal_patch_size=2, 每2帧共享一组token
    for i in range(VIDEO_NFRAMES):
        frame = frames[i].copy()

        # 每2帧对应一个temporal patch
        t_idx = i // 2
        if t_idx >= grid_t:
            t_idx = grid_t - 1

        start_idx = t_idx * tokens_per_temporal_patch
        end_idx = start_idx + tokens_per_temporal_patch
        frame_probs = vis_probs[start_idx:end_idx].reshape(h_patches, w_patches)

        # 生成热力图 (双三次插值更平滑)
        heatmap = cv2.resize(frame_probs, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0, 1)
        heatmap = (heatmap * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)

        # 叠加
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(frame_bgr, 0.5, heatmap, 0.5, 0)
        writer.write(overlay)

    writer.release()
    print(f"Visualization saved to {out_path}")

if __name__ == "__main__":
    main()
