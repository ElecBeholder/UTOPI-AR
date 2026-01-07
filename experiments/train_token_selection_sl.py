"""
用STE (Straight-Through Estimator) 学习最优的visual token选择。
监督学习版本：用Saliency Head预测每个token的重要性分数。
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
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 配置
VIDEO_NFRAMES = 10
FIXED_RESOLUTION = 532 * 532
KEEP_RATIO = 0.5
NUM_ITERATIONS = 500
LEARNING_RATE = 1e-4  # 降低学习率，避免sigmoid饱和

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255  # VQA.json中的问题索引

# 视频片段配置
VIDEO_START_SEC = 15.0
VIDEO_END_SEC = 30.0

# 全局变量
SALIENCY_HEAD = None
CURRENT_SALIENCY_SCORES = None  # 原始saliency分数（用于监控）
CURRENT_STE_WEIGHTS = None      # STE权重（用于可视化，正向时=hard_mask）
CURRENT_HARD_MASK = None


class SaliencyHead(nn.Module):
    """
    输入visual token embedding，输出saliency score (0-1)
    参数量: 3584*256 + 256 + 256*1 + 1 ≈ 920K
    """
    def __init__(self, hidden_dim=3584, bottleneck_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x):
        # x: [num_tokens, hidden_dim]
        # 返回: [num_tokens] saliency scores (0-1)
        return torch.sigmoid(self.net(x)).squeeze(-1)


def main():
    global SALIENCY_HEAD, CURRENT_STE_WEIGHTS, CURRENT_HARD_MASK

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

    # 初始化Saliency Head
    hidden_dim = model.config.hidden_size  # 3584
    SALIENCY_HEAD = SaliencyHead(hidden_dim=hidden_dim, bottleneck_dim=256).cuda()
    SALIENCY_HEAD.train()
    print(f"SaliencyHead initialized, params: {sum(p.numel() for p in SALIENCY_HEAD.parameters()):,}")

    # 定义新的token_drop方法：先乘后选
    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global SALIENCY_HEAD, CURRENT_SALIENCY_SCORES, CURRENT_STE_WEIGHTS, CURRENT_HARD_MASK

        batch_size, seq_len, hidden_dim = hidden_states.size()
        vision_start_id = model.config.vision_start_token_id
        vision_end_id = model.config.vision_end_token_id

        sample_input_ids = input_ids[0].squeeze(0)
        start_indices = (sample_input_ids == vision_start_id).nonzero(as_tuple=True)[0]
        end_indices = (sample_input_ids == vision_end_id).nonzero(as_tuple=True)[0]

        visual_indices = []
        for s, e in zip(start_indices, end_indices):
            visual_indices.extend(range(s + 1, e))

        num_visual_tokens = len(visual_indices)

        # 提取visual token embeddings
        visual_embeddings = hidden_states[0, visual_indices, :].float()  # [num_visual, hidden_dim]

        # 通过Saliency Head预测分数
        saliency_scores = SALIENCY_HEAD(visual_embeddings)  # [num_visual]

        # Top-K选择
        num_keep = int(num_visual_tokens * KEEP_RATIO)
        _, keep_indices = saliency_scores.topk(num_keep)
        hard_mask = torch.zeros_like(saliency_scores)
        hard_mask[keep_indices] = 1.0

        # STE权重：正向用hard，反向梯度通过saliency_scores
        ste_weights = hard_mask + saliency_scores - saliency_scores.detach()

        # 保存用于监控和可视化
        CURRENT_SALIENCY_SCORES = saliency_scores  # 原始分数（用于监控）
        CURRENT_STE_WEIGHTS = ste_weights          # STE权重（正向=hard_mask）
        CURRENT_HARD_MASK = hard_mask

        # 构建全序列权重（非visual token权重为1）
        full_weights = torch.ones(seq_len, device=hidden_states.device, dtype=hidden_states.dtype)
        for j, idx in enumerate(visual_indices):
            full_weights[idx] = ste_weights[j]

        # 先乘：hidden_states * weights
        weighted_hidden = hidden_states * full_weights.unsqueeze(0).unsqueeze(-1)

        # 构建keep_mask
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
        for j, idx in enumerate(visual_indices):
            if hard_mask[j] == 0:
                keep_mask[idx] = False

        # 再选：indexing
        dropped_hidden = weighted_hidden[:, keep_mask, :]

        # Position embeddings过滤（不需要梯度）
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

    # 读取视频片段 (15-30秒)
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = vr.get_avg_fps()
    start_frame = int(VIDEO_START_SEC * fps)
    end_frame = int(VIDEO_END_SEC * fps)
    end_frame = min(end_frame, len(vr) - 1)

    # 在片段内均匀采样
    segment_frame_indices = np.linspace(start_frame, end_frame, VIDEO_NFRAMES, dtype=int)
    segment_frames = vr.get_batch(segment_frame_indices).asnumpy()

    # 转换为PIL Image列表
    frame_images = [Image.fromarray(frame) for frame in segment_frames]

    print(f"Video: {video_name}, fps={fps:.1f}, using frames {start_frame}-{end_frame} ({VIDEO_START_SEC}-{VIDEO_END_SEC}s)")

    messages = [{
        "role": "user",
        "content": [
            {"type": "video", "video": frame_images,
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

    # 优化器只优化Saliency Head（加权重衰减防止权重过大）
    optimizer = torch.optim.Adam(SALIENCY_HEAD.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    best_prob = 0.0
    best_saliency = None

    # 训练循环
    for iteration in range(NUM_ITERATIONS):
        # Forward（不用no_grad，允许梯度流动）
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)

        # 计算loss
        last_logits = outputs.logits[0, -1, :]
        answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]

        # 最大化概率 = 最小化负对数概率
        loss = -torch.log(answer_prob + 1e-8)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if answer_prob.item() > best_prob:
            best_prob = answer_prob.item()
            # 保存当前最好的saliency scores（用原始分数）
            best_saliency = CURRENT_SALIENCY_SCORES.detach().cpu().numpy().copy()

        if (iteration + 1) % 10 == 0 or iteration == 0:
            current_scores = CURRENT_SALIENCY_SCORES.detach()  # 用原始saliency分数
            print(f"Iter {iteration+1}: loss={loss.item():.4f}, prob={answer_prob.item():.4f}, "
                  f"best={best_prob:.4f}, saliency_range=[{current_scores.min():.6f}, {current_scores.max():.6f}]")

    # 获取最终的saliency scores
    with torch.no_grad():
        # 再forward一次获取最终scores
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)
        final_saliency = CURRENT_SALIENCY_SCORES.detach().cpu().numpy()

    # 保存结果
    results = {
        'video': video_name,
        'question': question,
        'correct': correct_letter,
        'best_prob': best_prob,
        'final_saliency': final_saliency.tolist(),
        'best_saliency': best_saliency.tolist() if best_saliency is not None else None,
    }

    with open(os.path.join(BASE_DIR, f"token_selection_sl_{video_name}.json"), 'w') as f:
        json.dump(results, f, indent=2)

    # 保存Saliency Head模型
    torch.save(SALIENCY_HEAD.state_dict(), os.path.join(BASE_DIR, f"saliency_head_{video_name}.pt"))

    print(f"\nBest prob: {best_prob:.4f}")
    print(f"Top 10 tokens: {np.argsort(final_saliency)[-10:][::-1]}")

    # 可视化（使用best_saliency如果有的话）
    vis_saliency = best_saliency if best_saliency is not None else final_saliency

    grid_t, grid_h, grid_w = inputs.video_grid_thw[0].tolist()
    h_patches, w_patches = grid_h // 2, grid_w // 2
    tokens_per_temporal_patch = h_patches * w_patches

    # 使用已经提取的片段帧
    frames = segment_frames

    # 生成可视化视频
    out_path = os.path.join(BASE_DIR, f"token_vis_sl_{video_name}.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

    # 归一化saliency到0-1用于可视化
    vis_scores = (vis_saliency - vis_saliency.min()) / (vis_saliency.max() - vis_saliency.min() + 1e-8)

    # temporal_patch_size=2, 每2帧共享一组token
    for i in range(VIDEO_NFRAMES):
        frame = frames[i].copy()

        # 每2帧对应一个temporal patch
        t_idx = i // 2
        if t_idx >= grid_t:
            t_idx = grid_t - 1

        start_idx = t_idx * tokens_per_temporal_patch
        end_idx = start_idx + tokens_per_temporal_patch
        frame_scores = vis_scores[start_idx:end_idx].reshape(h_patches, w_patches)

        # 生成热力图 (双三次插值更平滑)
        heatmap = cv2.resize(frame_scores, (w, h), interpolation=cv2.INTER_CUBIC)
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
