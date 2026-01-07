"""
使用 Gumbel Top-K + 温度退火 学习visual token选择
- Gumbel噪声让选择具有随机性，避免陷入局部最优
- 温度退火：高温时近乎随机探索，低温时收敛到确定性选择
- 简化网络防止过拟合

参考:
- Kool et al., 2019 "Stochastic Beams and Where to Find Them"
- Jang et al., 2016 "Categorical Reparameterization with Gumbel-Softmax"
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
import math

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 配置
VIDEO_NFRAMES = 8
FIXED_RESOLUTION = 532 * 532
NUM_ITERATIONS = 200
LEARNING_RATE = 1e-3  # 简单网络可以用更高学习率

# 温度退火配置
TEMP_START = 3.0      # 初始高温，接近随机
TEMP_END = 0.8        # 最终低温，接近确定性
TEMP_ANNEAL_STEPS = 150  # 退火步数

# 渐进式pruning配置
KEEP_RATIO_START = 1.0   # 初始保留全部
KEEP_RATIO_END = 0.5     # 最终保留一半
KEEP_RATIO_ANNEAL_STEPS = 100  # pruning退火步数（可以比温度退火更快开始prune）

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255

# 视频片段配置
VIDEO_START_SEC = 15.0
VIDEO_END_SEC = 30.0

# 全局变量
SALIENCY_HEAD = None
CURRENT_LOGITS = None  # 原始logits（sigmoid之前）
CURRENT_TEMPERATURE = TEMP_START
CURRENT_KEEP_RATIO = KEEP_RATIO_START
CURRENT_HARD_MASK = None


class SimpleSaliencyHead(nn.Module):
    """
    极简网络：直接线性映射
    参数量: 3584 * 1 + 1 = 3585 (约3.6K)
    """
    def __init__(self, hidden_dim=3584):
        super().__init__()
        self.linear = nn.Linear(hidden_dim, 1)
        # 初始化为小值，让初始输出接近0
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x):
        # 返回原始logits，不加sigmoid
        return self.linear(x).squeeze(-1)


def sample_gumbel(shape, device, eps=1e-20):
    """采样Gumbel(0, 1)噪声"""
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_topk(logits, k, temperature, hard=True):
    """
    Gumbel Top-K 采样

    Args:
        logits: [n] 原始分数
        k: 保留的数量
        temperature: 温度参数，高温=更随机，低温=更确定
        hard: 是否返回hard mask（用于forward），梯度通过soft scores传播

    Returns:
        hard_mask: [n] 0/1 mask
        soft_scores: [n] 用于梯度传播的软分数
    """
    # 加入Gumbel噪声
    gumbel_noise = sample_gumbel(logits.shape, logits.device)
    perturbed_logits = logits + gumbel_noise * temperature

    # Top-K选择
    _, topk_indices = perturbed_logits.topk(k)
    hard_mask = torch.zeros_like(logits)
    hard_mask[topk_indices] = 1.0

    if hard:
        # Straight-through: forward用hard，backward通过soft
        # 使用sigmoid让梯度更平滑
        soft_scores = torch.sigmoid(logits / max(temperature, 0.1))
        # STE: hard_mask在forward，soft_scores在backward
        return hard_mask, hard_mask + soft_scores - soft_scores.detach()
    else:
        return hard_mask, torch.sigmoid(logits)


def get_temperature(iteration, total_steps, temp_start, temp_end):
    """余弦退火温度调度"""
    if iteration >= total_steps:
        return temp_end
    # 余弦退火
    progress = iteration / total_steps
    return temp_end + 0.5 * (temp_start - temp_end) * (1 + math.cos(math.pi * progress))


def get_keep_ratio(iteration, total_steps, ratio_start, ratio_end):
    """线性递减keep_ratio调度"""
    if iteration >= total_steps:
        return ratio_end
    # 线性递减（比余弦更直观）
    progress = iteration / total_steps
    return ratio_start - (ratio_start - ratio_end) * progress


def main():
    global SALIENCY_HEAD, CURRENT_LOGITS, CURRENT_TEMPERATURE, CURRENT_KEEP_RATIO, CURRENT_HARD_MASK

    print("=" * 60)
    print("Gumbel Top-K + 温度退火 + 渐进式Pruning")
    print(f"温度: {TEMP_START} -> {TEMP_END} (over {TEMP_ANNEAL_STEPS} steps)")
    print(f"Keep ratio: {KEEP_RATIO_START} -> {KEEP_RATIO_END} (over {KEEP_RATIO_ANNEAL_STEPS} steps)")
    print("=" * 60)

    # 加载模型
    print("\nLoading model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        'Qwen/Qwen2.5-VL-7B-Instruct',
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model.eval()

    # 简化的Saliency Head
    hidden_dim = model.config.hidden_size
    SALIENCY_HEAD = SimpleSaliencyHead(hidden_dim=hidden_dim).cuda()
    SALIENCY_HEAD.train()
    print(f"SimpleSaliencyHead params: {sum(p.numel() for p in SALIENCY_HEAD.parameters()):,}")

    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global SALIENCY_HEAD, CURRENT_LOGITS, CURRENT_TEMPERATURE, CURRENT_KEEP_RATIO, CURRENT_HARD_MASK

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
        visual_embeddings = hidden_states[0, visual_indices, :].float()

        # 获取logits
        logits = SALIENCY_HEAD(visual_embeddings)
        CURRENT_LOGITS = logits

        # Gumbel Top-K (使用渐进式keep_ratio)
        num_keep = int(num_visual_tokens * CURRENT_KEEP_RATIO)
        num_keep = max(num_keep, 1)  # 至少保留1个token
        hard_mask, ste_weights = gumbel_topk(logits, num_keep, CURRENT_TEMPERATURE, hard=True)
        CURRENT_HARD_MASK = hard_mask.detach().clone()

        # 构建全序列权重
        full_weights = torch.ones(seq_len, device=hidden_states.device, dtype=hidden_states.dtype)
        for j, idx in enumerate(visual_indices):
            full_weights[idx] = ste_weights[j]

        weighted_hidden = hidden_states * full_weights.unsqueeze(0).unsqueeze(-1)

        # 构建keep_mask
        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
        for j, idx in enumerate(visual_indices):
            if hard_mask[j] == 0:
                keep_mask[idx] = False

        dropped_hidden = weighted_hidden[:, keep_mask, :]

        # Position embeddings
        pos_ids = position_ids[:, 0]
        pos_emb1 = position_embeddings[0][:, 0]
        pos_emb2 = position_embeddings[1][:, 0]

        dropped_pos_emb1 = pos_emb1.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)
        dropped_pos_emb2 = pos_emb2.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)
        dropped_pos_ids = pos_ids.transpose(0, 1)[keep_mask].transpose(0, 1).unsqueeze(1)

        return dropped_hidden, (dropped_pos_emb1, dropped_pos_emb2), dropped_pos_ids

    model.model.token_drop = custom_token_drop

    # 加载数据
    with open(VQA_JSON_PATH, 'r') as f:
        vqa_data = json.load(f)

    vqa_item = vqa_data[TARGET_INDEX]
    video_name = vqa_item['video_name']
    question = vqa_item['question']
    options = vqa_item['options']
    correct_idx = vqa_item['correct_answer']
    correct_letter = chr(65 + correct_idx)

    print(f"\nQuestion: {question}")
    print(f"Correct: {correct_letter}")

    video_path = os.path.join(ARIA_VIDEO_BASE, video_name, f"{video_name}.mp4")
    prompt = f"{question}\n\nOptions:\nA. {options[0]}\nB. {options[1]}\nC. {options[2]}\nD. {options[3]}\nE. {options[4]}\n\nAnswer with only A/B/C/D/E."

    # 读取视频片段
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = vr.get_avg_fps()
    start_frame = int(VIDEO_START_SEC * fps)
    end_frame = int(VIDEO_END_SEC * fps)
    end_frame = min(end_frame, len(vr) - 1)

    segment_frame_indices = np.linspace(start_frame, end_frame, VIDEO_NFRAMES, dtype=int)
    segment_frames = vr.get_batch(segment_frame_indices).asnumpy()
    frame_images = [Image.fromarray(frame) for frame in segment_frames]

    print(f"Video: {video_name}, using {VIDEO_START_SEC}-{VIDEO_END_SEC}s")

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

    # Visual token数量
    vision_start_id = model.config.vision_start_token_id
    vision_end_id = model.config.vision_end_token_id
    input_ids = inputs.input_ids[0]
    start_indices = (input_ids == vision_start_id).nonzero(as_tuple=True)[0]
    end_indices = (input_ids == vision_end_id).nonzero(as_tuple=True)[0]
    num_visual_tokens = sum(e - s - 1 for s, e in zip(start_indices, end_indices))
    print(f"Visual tokens: {num_visual_tokens}")

    correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]

    # 优化器（简单网络不需要weight decay）
    optimizer = torch.optim.Adam(SALIENCY_HEAD.parameters(), lr=LEARNING_RATE)

    best_prob = 0.0
    best_logits = None
    history = []

    for iteration in range(NUM_ITERATIONS):
        # 更新温度和keep_ratio
        CURRENT_TEMPERATURE = get_temperature(iteration, TEMP_ANNEAL_STEPS, TEMP_START, TEMP_END)
        CURRENT_KEEP_RATIO = get_keep_ratio(iteration, KEEP_RATIO_ANNEAL_STEPS, KEEP_RATIO_START, KEEP_RATIO_END)

        # Forward
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)

        last_logits = outputs.logits[0, -1, :]
        answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]
        loss = -torch.log(answer_prob + 1e-8)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if answer_prob.item() > best_prob:
            best_prob = answer_prob.item()
            best_logits = CURRENT_LOGITS.detach().cpu().numpy().copy()

        current_logits = CURRENT_LOGITS.detach()
        num_kept = int(CURRENT_HARD_MASK.sum().item())
        history.append({
            'iter': iteration + 1,
            'prob': answer_prob.item(),
            'temp': CURRENT_TEMPERATURE,
            'keep_ratio': CURRENT_KEEP_RATIO,
            'num_kept': num_kept,
            'logits_min': current_logits.min().item(),
            'logits_max': current_logits.max().item(),
            'logits_std': current_logits.std().item(),
        })

        if (iteration + 1) % 10 == 0 or iteration == 0:
            print(f"Iter {iteration+1}: prob={answer_prob.item():.4f}, "
                  f"temp={CURRENT_TEMPERATURE:.2f}, keep={CURRENT_KEEP_RATIO:.2f} ({num_kept}), "
                  f"logits=[{current_logits.min():.2f}, {current_logits.max():.2f}]")

    # 最终评估（低温，最终keep_ratio）
    print("\n" + "=" * 60)
    print(f"最终评估 (temp=0.01, keep_ratio={KEEP_RATIO_END})")
    print("=" * 60)

    CURRENT_TEMPERATURE = 0.01
    CURRENT_KEEP_RATIO = KEEP_RATIO_END
    with torch.no_grad():
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)
        last_logits = outputs.logits[0, -1, :]
        final_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]
        final_logits = CURRENT_LOGITS.detach().cpu().numpy()

    print(f"Final prob: {final_prob.item():.4f}")
    print(f"Best prob during training: {best_prob:.4f}")

    # 保存结果
    results = {
        'video': video_name,
        'question': question,
        'correct': correct_letter,
        'best_prob': best_prob,
        'final_prob': final_prob.item(),
        'final_logits': final_logits.tolist(),
        'best_logits': best_logits.tolist() if best_logits is not None else None,
        'history': history,
    }

    with open(os.path.join(BASE_DIR, f"token_selection_gumbel_{video_name}.json"), 'w') as f:
        json.dump(results, f, indent=2)

    torch.save(SALIENCY_HEAD.state_dict(), os.path.join(BASE_DIR, f"saliency_head_gumbel_{video_name}.pt"))

    # 可视化
    vis_logits = best_logits if best_logits is not None else final_logits
    # 转换为0-1分数用于可视化
    vis_scores = 1 / (1 + np.exp(-vis_logits))  # sigmoid
    vis_scores = (vis_scores - vis_scores.min()) / (vis_scores.max() - vis_scores.min() + 1e-8)

    grid_t, grid_h, grid_w = inputs.video_grid_thw[0].tolist()
    h_patches, w_patches = grid_h // 2, grid_w // 2
    tokens_per_temporal_patch = h_patches * w_patches

    frames = segment_frames
    out_path = os.path.join(BASE_DIR, f"token_vis_gumbel_{video_name}.mp4")
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

    for i in range(VIDEO_NFRAMES):
        frame = frames[i].copy()
        t_idx = i // 2
        if t_idx >= grid_t:
            t_idx = grid_t - 1

        start_idx = t_idx * tokens_per_temporal_patch
        end_idx = start_idx + tokens_per_temporal_patch
        frame_scores = vis_scores[start_idx:end_idx].reshape(h_patches, w_patches)

        heatmap = cv2.resize(frame_scores, (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap = np.clip(heatmap, 0, 1)
        heatmap = (heatmap * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)

        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(frame_bgr, 0.5, heatmap, 0.5, 0)
        writer.write(overlay)

    writer.release()
    print(f"Visualization saved to {out_path}")


if __name__ == "__main__":
    main()
