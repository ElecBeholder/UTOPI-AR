"""
实验1: Token动态追踪
验证：在训练过程中，token是否有"轮换"？被丢弃的token是否有机会被重新选中？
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
NUM_ITERATIONS = 40
LEARNING_RATE = 1e-4

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255

# 视频片段配置
VIDEO_START_SEC = 15.0
VIDEO_END_SEC = 30.0

SALIENCY_HEAD = None
CURRENT_SALIENCY_SCORES = None
CURRENT_HARD_MASK = None


class SaliencyHead(nn.Module):
    def __init__(self, hidden_dim=3584, bottleneck_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.ReLU(),
            nn.Linear(bottleneck_dim, 1),
        )

    def forward(self, x):
        return torch.sigmoid(self.net(x)).squeeze(-1)


def main():
    global SALIENCY_HEAD, CURRENT_SALIENCY_SCORES, CURRENT_HARD_MASK

    print("=" * 60)
    print("实验1: Token动态追踪")
    print("验证token是否有轮换机会")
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

    hidden_dim = model.config.hidden_size
    SALIENCY_HEAD = SaliencyHead(hidden_dim=hidden_dim, bottleneck_dim=256).cuda()
    SALIENCY_HEAD.train()

    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global SALIENCY_HEAD, CURRENT_SALIENCY_SCORES, CURRENT_HARD_MASK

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

        saliency_scores = SALIENCY_HEAD(visual_embeddings)
        CURRENT_SALIENCY_SCORES = saliency_scores

        num_keep = int(num_visual_tokens * KEEP_RATIO)
        _, keep_indices = saliency_scores.topk(num_keep)
        hard_mask = torch.zeros_like(saliency_scores)
        hard_mask[keep_indices] = 1.0
        CURRENT_HARD_MASK = hard_mask.detach().clone()

        ste_weights = hard_mask + saliency_scores - saliency_scores.detach()

        full_weights = torch.ones(seq_len, device=hidden_states.device, dtype=hidden_states.dtype)
        for j, idx in enumerate(visual_indices):
            full_weights[idx] = ste_weights[j]

        weighted_hidden = hidden_states * full_weights.unsqueeze(0).unsqueeze(-1)

        keep_mask = torch.ones(seq_len, dtype=torch.bool, device=hidden_states.device)
        for j, idx in enumerate(visual_indices):
            if hard_mask[j] == 0:
                keep_mask[idx] = False

        dropped_hidden = weighted_hidden[:, keep_mask, :]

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

    correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]
    optimizer = torch.optim.Adam(SALIENCY_HEAD.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)

    # 记录每个iteration的token状态
    all_scores_history = []  # [iter, num_tokens]
    all_masks_history = []   # [iter, num_tokens]

    print(f"\nQuestion: {question}")
    print(f"Correct: {correct_letter}")
    print(f"\n开始训练，追踪每个token的状态变化...\n")

    for iteration in range(NUM_ITERATIONS):
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)

        last_logits = outputs.logits[0, -1, :]
        answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]
        loss = -torch.log(answer_prob + 1e-8)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 记录状态
        scores = CURRENT_SALIENCY_SCORES.detach().cpu().numpy()
        masks = CURRENT_HARD_MASK.cpu().numpy()
        all_scores_history.append(scores.copy())
        all_masks_history.append(masks.copy())

        if (iteration + 1) % 20 == 0 or iteration == 0:
            print(f"Iter {iteration+1}: prob={answer_prob.item():.4f}, "
                  f"score_range=[{scores.min():.4f}, {scores.max():.4f}]")

    # 分析token动态
    print("\n" + "=" * 60)
    print("分析Token动态")
    print("=" * 60)

    all_scores = np.array(all_scores_history)  # [num_iters, num_tokens]
    all_masks = np.array(all_masks_history)    # [num_iters, num_tokens]
    num_tokens = all_scores.shape[1]

    # 1. 统计每个token被选中的次数
    selection_counts = all_masks.sum(axis=0)  # [num_tokens]

    print(f"\n[Token被选中次数分布] (共{NUM_ITERATIONS}次迭代)")
    print(f"  总是被选中 (100次): {(selection_counts == NUM_ITERATIONS).sum()} tokens")
    print(f"  从不被选中 (0次): {(selection_counts == 0).sum()} tokens")
    print(f"  有时被选中 (1-99次): {((selection_counts > 0) & (selection_counts < NUM_ITERATIONS)).sum()} tokens")

    # 2. 计算token状态变化次数（从选中变为不选中，或反过来）
    state_changes = np.abs(np.diff(all_masks, axis=0)).sum(axis=0)  # [num_tokens]

    print(f"\n[Token状态变化次数]")
    print(f"  从不变化: {(state_changes == 0).sum()} tokens")
    print(f"  变化1-5次: {((state_changes >= 1) & (state_changes <= 5)).sum()} tokens")
    print(f"  变化>5次: {(state_changes > 5).sum()} tokens")
    print(f"  平均变化次数: {state_changes.mean():.2f}")

    # 3. 看score的变化趋势
    initial_scores = all_scores[0]
    final_scores = all_scores[-1]
    score_changes = final_scores - initial_scores

    # 初始被选中的token vs 初始被丢弃的token
    initial_kept = all_masks[0] == 1
    initial_dropped = all_masks[0] == 0

    print(f"\n[Score变化分析]")
    print(f"  初始被选中的token ({initial_kept.sum()}个):")
    print(f"    初始score: {initial_scores[initial_kept].mean():.4f} ± {initial_scores[initial_kept].std():.4f}")
    print(f"    最终score: {final_scores[initial_kept].mean():.4f} ± {final_scores[initial_kept].std():.4f}")
    print(f"    变化: {score_changes[initial_kept].mean():.4f}")

    print(f"  初始被丢弃的token ({initial_dropped.sum()}个):")
    print(f"    初始score: {initial_scores[initial_dropped].mean():.4f} ± {initial_scores[initial_dropped].std():.4f}")
    print(f"    最终score: {final_scores[initial_dropped].mean():.4f} ± {final_scores[initial_dropped].std():.4f}")
    print(f"    变化: {score_changes[initial_dropped].mean():.4f}")

    # 4. Sigmoid饱和分析
    print(f"\n[Sigmoid饱和分析]")
    print(f"  初始score < 0.01: {(initial_scores < 0.01).sum()} tokens")
    print(f"  初始score > 0.99: {(initial_scores > 0.99).sum()} tokens")
    print(f"  最终score < 0.01: {(final_scores < 0.01).sum()} tokens")
    print(f"  最终score > 0.99: {(final_scores > 0.99).sum()} tokens")

    # 5. 检查是否有token从"从不选中"变成"被选中"
    # 看最后10次迭代
    last_10_masks = all_masks[-10:]
    first_10_masks = all_masks[:10]

    tokens_initially_never_selected = (first_10_masks.sum(axis=0) == 0)
    tokens_finally_selected = (last_10_masks.sum(axis=0) > 0)
    recovered_tokens = tokens_initially_never_selected & tokens_finally_selected

    print(f"\n[Token恢复分析]")
    print(f"  前10次从不被选中的token: {tokens_initially_never_selected.sum()}")
    print(f"  其中后来被选中过的: {recovered_tokens.sum()}")

    # 保存详细数据
    results = {
        'selection_counts': selection_counts.tolist(),
        'state_changes': state_changes.tolist(),
        'initial_scores': initial_scores.tolist(),
        'final_scores': final_scores.tolist(),
    }
    with open(os.path.join(BASE_DIR, "exp1_token_dynamics.json"), 'w') as f:
        json.dump(results, f)

    print(f"\n详细数据已保存到 {os.path.join(BASE_DIR, 'exp1_token_dynamics.json')}")


if __name__ == "__main__":
    main()
