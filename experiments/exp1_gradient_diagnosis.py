"""
实验1: 梯度诊断
验证假设：被丢弃token的saliency_scores是否真的没有梯度
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import sys
import os
import json

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# 配置
VIDEO_NFRAMES = 10
FIXED_RESOLUTION = 532 * 532
KEEP_RATIO = 0.5

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255

SALIENCY_HEAD = None
GRADIENT_INFO = {}  # 存储梯度信息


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
    global SALIENCY_HEAD, GRADIENT_INFO

    print("=" * 60)
    print("实验1: 梯度诊断 - 验证被丢弃token是否有梯度")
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

    # 用于记录saliency_scores的hook
    saliency_scores_ref = [None]
    hard_mask_ref = [None]

    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global SALIENCY_HEAD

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

        # 保留saliency_scores的引用，用于后续检查梯度
        saliency_scores = SALIENCY_HEAD(visual_embeddings)
        saliency_scores.retain_grad()  # 关键：保留非叶子节点的梯度
        saliency_scores_ref[0] = saliency_scores

        num_keep = int(num_visual_tokens * KEEP_RATIO)
        _, keep_indices = saliency_scores.topk(num_keep)
        hard_mask = torch.zeros_like(saliency_scores)
        hard_mask[keep_indices] = 1.0
        hard_mask_ref[0] = hard_mask.detach().clone()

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

    correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]
    optimizer = torch.optim.Adam(SALIENCY_HEAD.parameters(), lr=1e-4)

    print("\n" + "=" * 60)
    print("运行一次forward-backward，检查梯度分布")
    print("=" * 60)

    # Forward
    outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                   drop_absolute=False, video_path=video_path)

    last_logits = outputs.logits[0, -1, :]
    answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]
    loss = -torch.log(answer_prob + 1e-8)

    # Backward
    optimizer.zero_grad()
    loss.backward()

    # 分析梯度
    saliency_scores = saliency_scores_ref[0]
    hard_mask = hard_mask_ref[0]

    if saliency_scores.grad is not None:
        grad = saliency_scores.grad

        kept_grad = grad[hard_mask == 1]
        dropped_grad = grad[hard_mask == 0]

        print(f"\n[梯度分析]")
        print(f"  Total tokens: {len(grad)}")
        print(f"  Kept tokens: {len(kept_grad)}")
        print(f"  Dropped tokens: {len(dropped_grad)}")

        print(f"\n[Kept tokens的梯度]")
        print(f"  非零梯度数量: {(kept_grad != 0).sum().item()}")
        print(f"  梯度范围: [{kept_grad.min().item():.6f}, {kept_grad.max().item():.6f}]")
        print(f"  梯度均值: {kept_grad.mean().item():.6f}")
        print(f"  梯度std: {kept_grad.std().item():.6f}")

        print(f"\n[Dropped tokens的梯度]")
        print(f"  非零梯度数量: {(dropped_grad != 0).sum().item()}")
        if len(dropped_grad) > 0:
            print(f"  梯度范围: [{dropped_grad.min().item():.6f}, {dropped_grad.max().item():.6f}]")
            print(f"  梯度均值: {dropped_grad.mean().item():.6f}")
            print(f"  梯度std: {dropped_grad.std().item():.6f}")

        if (dropped_grad == 0).all():
            print("\n" + "!" * 60)
            print("!!! 确认：被丢弃的token完全没有梯度 !!!")
            print("!!! 这就是问题的根源 !!!")
            print("!" * 60)
    else:
        print("\n警告: saliency_scores没有梯度！")

    # 检查网络权重的梯度
    print(f"\n[网络权重梯度]")
    for name, param in SALIENCY_HEAD.named_parameters():
        if param.grad is not None:
            print(f"  {name}: grad_norm={param.grad.norm().item():.6f}")


if __name__ == "__main__":
    main()
