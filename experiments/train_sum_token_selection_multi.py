"""
使用 SUM 模型进行 Video Token Pruning 训练 - 多样本版本
基于 train_sum_token_selection.py，扩展为多个VQA样本训练

核心改动:
1. 使用同一视频的42个VQA问题进行训练
2. 另外42个VQA问题用于验证
3. 迭代次数和退火步数加倍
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
from torchvision import transforms
import random

# 添加 TimeChat-Online 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# 添加 SUM 模型路径
sys.path.insert(0, '/home/wang/gazedemo/SUM')
from net.models.SUM import SUM

# 路径配置
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
SUM_WEIGHT_PATH = '/home/wang/gazedemo/SUM/net/pre_trained_weights/sum_model.pth'

# 配置
VIDEO_NFRAMES = 8
FIXED_RESOLUTION = 532 * 532
NUM_ITERATIONS = 400  # 加倍: 200 -> 400
LEARNING_RATE = 1e-4

# SUM 模型配置
SUM_INPUT_SIZE = 256
CONDITION_INDEX = 1  # 眼动追踪条件

# 温度退火配置 (加倍)
TEMP_START = 5.0
TEMP_END = 0.8
TEMP_ANNEAL_STEPS = 300  # 加倍: 150 -> 300

# 渐进式pruning配置 (加倍)
KEEP_RATIO_START = 1.0
KEEP_RATIO_END = 0.5
KEEP_RATIO_ANNEAL_STEPS = 200  # 加倍: 100 -> 200

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_VIDEO_NAME = "loc4_script2_seq4_rec1"

# 视频片段配置
VIDEO_START_SEC = 15.0
VIDEO_END_SEC = 30.0

# 验证频率
VAL_EVERY_ITERS = 50  # 每20个iteration验证一次

# 全局变量
SUM_MODEL = None
FRAME_IMAGES = None
CURRENT_SALIENCY_LOGITS = None
CURRENT_TEMPERATURE = TEMP_START
CURRENT_KEEP_RATIO = KEEP_RATIO_START
CURRENT_HARD_MASK = None
VIDEO_GRID_THW = None

# 图像预处理
TRANSFORM = transforms.Compose([
    transforms.Resize((SUM_INPUT_SIZE, SUM_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def preprocess_frames(frame_images):
    """将 PIL 图像列表转换为 SUM 输入张量"""
    tensors = [TRANSFORM(img) for img in frame_images]
    return torch.stack(tensors).cuda()


def saliency_map_to_token_scores(saliency_maps, grid_t, grid_h, grid_w):
    """将 SUM 输出的显著性图映射到 token 分数"""
    num_frames = saliency_maps.shape[0]
    h_patches = grid_h // 2
    w_patches = grid_w // 2

    all_scores = []

    for t_idx in range(grid_t):
        frame_idx_1 = min(t_idx * 2, num_frames - 1)
        frame_idx_2 = min(t_idx * 2 + 1, num_frames - 1)

        smap1 = saliency_maps[frame_idx_1, 0]
        smap2 = saliency_maps[frame_idx_2, 0]

        smap = torch.max(smap1, smap2)

        smap_resized = F.interpolate(
            smap.unsqueeze(0).unsqueeze(0),
            size=(h_patches, w_patches),
            mode='area'
        ).squeeze()

        frame_scores = smap_resized.flatten()
        all_scores.append(frame_scores)

    return torch.cat(all_scores)


def sample_gumbel(shape, device, eps=1e-20):
    """采样Gumbel(0, 1)噪声"""
    U = torch.rand(shape, device=device)
    return -torch.log(-torch.log(U + eps) + eps)


def gumbel_topk(logits, k, temperature, hard=True):
    """Gumbel Top-K 采样"""
    gumbel_noise = sample_gumbel(logits.shape, logits.device)
    perturbed_logits = logits + gumbel_noise * temperature

    _, topk_indices = perturbed_logits.topk(k)
    hard_mask = torch.zeros_like(logits)
    hard_mask[topk_indices] = 1.0

    if hard:
        soft_scores = torch.sigmoid(logits / max(temperature, 0.1))
        return hard_mask, hard_mask + soft_scores - soft_scores.detach()
    else:
        return hard_mask, torch.sigmoid(logits)


def get_temperature(iteration, total_steps, temp_start, temp_end):
    """余弦退火温度调度"""
    if iteration >= total_steps:
        return temp_end
    progress = iteration / total_steps
    return temp_end + 0.5 * (temp_start - temp_end) * (1 + math.cos(math.pi * progress))


def get_keep_ratio(iteration, total_steps, ratio_start, ratio_end):
    """线性递减keep_ratio调度"""
    if iteration >= total_steps:
        return ratio_end
    progress = iteration / total_steps
    return ratio_start - (ratio_start - ratio_end) * progress


def save_visualization(saliency_maps, frames, video_name, iteration, out_dir, grid_thw=None):
    """保存显著性可视化视频"""
    h, w = frames[0].shape[:2]
    out_path = os.path.join(out_dir, f"sum_multi_vis_{video_name}_iter{iteration:04d}.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

    if grid_thw is not None:
        grid_t, grid_h, grid_w = grid_thw
        h_patches = grid_h // 2
        w_patches = grid_w // 2
    else:
        h_patches = 19
        w_patches = 19

    for i in range(len(frames)):
        frame = frames[i].copy()
        smap = saliency_maps[i, 0]
        smap_downsampled = cv2.resize(smap, (w_patches, h_patches), interpolation=cv2.INTER_AREA)
        heatmap = cv2.resize(smap_downsampled, (w, h), interpolation=cv2.INTER_NEAREST)
        heatmap = np.clip(heatmap, 0, 1)
        heatmap = (heatmap * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_TURBO)
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(frame_bgr, 0.5, heatmap, 0.5, 0)
        writer.write(overlay)

    writer.release()
    print(f"  -> Visualization saved to {out_path}")


def load_and_freeze_sum_model():
    """加载 SUM 模型并冻结大部分层"""
    print("\nLoading SUM model...")

    sum_model = SUM(
        num_classes=1,
        input_channels=3,
        depths=[2, 2, 27, 2],
        depths_decoder=[2, 2, 2, 1],
        drop_path_rate=0.3,
    ).cuda()

    checkpoint = torch.load(SUM_WEIGHT_PATH, map_location='cuda')
    sum_model.load_state_dict(checkpoint)
    print(f"Loaded SUM weights from {SUM_WEIGHT_PATH}")

    # 冻结策略: 只训练解码器最后一层
    for param in sum_model.salu_mamba.patch_embed.parameters():
        param.requires_grad = False

    for param in sum_model.salu_mamba.layers.parameters():
        param.requires_grad = False

    for i, layer in enumerate(sum_model.salu_mamba.layers_up):
        if i < 3:
            for param in layer.parameters():
                param.requires_grad = False

    total_params = sum(p.numel() for p in sum_model.parameters())
    trainable_params = sum(p.numel() for p in sum_model.parameters() if p.requires_grad)
    print(f"SUM total params: {total_params:,}")
    print(f"SUM trainable params: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    sum_model.train()
    return sum_model


def load_video_questions(vqa_json_path, video_name):
    """加载指定视频的所有VQA问题"""
    with open(vqa_json_path, 'r') as f:
        vqa_data = json.load(f)

    video_questions = []
    for i, item in enumerate(vqa_data):
        if item['video_name'] == video_name:
            video_questions.append({
                'index': i,
                'question': item['question'],
                'options': item['options'],
                'correct_answer': item['correct_answer'],
            })

    return video_questions


def split_train_val(questions, seed=42):
    """将问题分成训练集和验证集"""
    random.seed(seed)
    shuffled = questions.copy()
    random.shuffle(shuffled)

    mid = len(shuffled) // 2
    train_set = shuffled[:mid]
    val_set = shuffled[mid:]

    return train_set, val_set


def prepare_inputs(processor, frame_images, question, options):
    """准备模型输入"""
    prompt = f"{question}\n\nOptions:\nA. {options[0]}\nB. {options[1]}\nC. {options[2]}\nD. {options[3]}\nE. {options[4]}\n\nAnswer with only A/B/C/D/E."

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

    return inputs


def evaluate_on_set(model, processor, frame_images, question_set, video_path, keep_ratio=None):
    """在问题集上评估

    Args:
        keep_ratio: 保留的token比例，默认使用KEEP_RATIO_END (0.5)
    """
    global CURRENT_TEMPERATURE, CURRENT_KEEP_RATIO

    # 使用低温进行评估
    old_temp = CURRENT_TEMPERATURE
    old_ratio = CURRENT_KEEP_RATIO
    CURRENT_TEMPERATURE = 0.01
    CURRENT_KEEP_RATIO = keep_ratio if keep_ratio is not None else KEEP_RATIO_END

    correct = 0
    total = len(question_set)
    probs = []

    with torch.no_grad():
        for q in question_set:
            inputs = prepare_inputs(processor, frame_images, q['question'], q['options'])
            correct_letter = chr(65 + q['correct_answer'])
            correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]

            outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                           drop_absolute=False, video_path=video_path)

            last_logits = outputs.logits[0, -1, :]
            prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id].item()
            probs.append(prob)

            # 检查预测是否正确
            answer_tokens = [processor.tokenizer.encode(c, add_special_tokens=False)[0] for c in 'ABCDE']
            answer_logits = last_logits[answer_tokens]
            predicted_idx = answer_logits.argmax().item()
            if predicted_idx == q['correct_answer']:
                correct += 1

    CURRENT_TEMPERATURE = old_temp
    CURRENT_KEEP_RATIO = old_ratio

    accuracy = correct / total if total > 0 else 0
    avg_prob = sum(probs) / len(probs) if probs else 0

    return accuracy, avg_prob, probs


def main():
    global SUM_MODEL, FRAME_IMAGES, CURRENT_SALIENCY_LOGITS, CURRENT_TEMPERATURE
    global CURRENT_KEEP_RATIO, CURRENT_HARD_MASK, VIDEO_GRID_THW

    print("=" * 60)
    print("SUM Model Token Selection Training - Multi-Sample Version")
    print(f"温度: {TEMP_START} -> {TEMP_END} (over {TEMP_ANNEAL_STEPS} steps)")
    print(f"Keep ratio: {KEEP_RATIO_START} -> {KEEP_RATIO_END} (over {KEEP_RATIO_ANNEAL_STEPS} steps)")
    print(f"Iterations: {NUM_ITERATIONS}")
    print(f"Target video: {TARGET_VIDEO_NAME}")
    print("=" * 60)

    # 加载该视频的所有VQA问题
    all_questions = load_video_questions(VQA_JSON_PATH, TARGET_VIDEO_NAME)
    print(f"\nLoaded {len(all_questions)} questions for video {TARGET_VIDEO_NAME}")

    # 分成训练集和验证集
    train_set, val_set = split_train_val(all_questions)
    print(f"Train set: {len(train_set)} questions")
    print(f"Validation set: {len(val_set)} questions")

    # 加载 Qwen2.5-VL 模型
    print("\nLoading Qwen2.5-VL model...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        'Qwen/Qwen2.5-VL-7B-Instruct',
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
    model.eval()

    # 加载并冻结 SUM 模型
    SUM_MODEL = load_and_freeze_sum_model()

    def custom_token_drop(method, threshold, absolute, hidden_states, pixel_values_videos,
                          video_grid_thw, position_embeddings, position_ids, input_ids,
                          dr_save_path=None, video_path=None, custom_drop_mask=None):
        global SUM_MODEL, FRAME_IMAGES, CURRENT_SALIENCY_LOGITS, CURRENT_TEMPERATURE
        global CURRENT_KEEP_RATIO, CURRENT_HARD_MASK, VIDEO_GRID_THW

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

        frame_tensors = preprocess_frames(FRAME_IMAGES)

        condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
        condition[:, CONDITION_INDEX] = 1.0

        saliency_maps = SUM_MODEL(frame_tensors, condition)

        grid_t, grid_h, grid_w = video_grid_thw[0].tolist()
        VIDEO_GRID_THW = (grid_t, grid_h, grid_w)
        token_scores = saliency_map_to_token_scores(saliency_maps, grid_t, grid_h, grid_w)

        if len(token_scores) != num_visual_tokens:
            token_scores = F.interpolate(
                token_scores.unsqueeze(0).unsqueeze(0),
                size=(num_visual_tokens,),
                mode='linear',
                align_corners=False
            ).squeeze()

        token_scores = torch.clamp(token_scores, 1e-6, 1 - 1e-6)
        saliency_logits = torch.log(token_scores / (1 - token_scores))
        CURRENT_SALIENCY_LOGITS = saliency_logits

        num_keep = int(num_visual_tokens * CURRENT_KEEP_RATIO)
        num_keep = max(num_keep, 1)
        hard_mask, ste_weights = gumbel_topk(saliency_logits, num_keep, CURRENT_TEMPERATURE, hard=True)
        CURRENT_HARD_MASK = hard_mask.detach().clone()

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

    # 读取视频帧
    video_path = os.path.join(ARIA_VIDEO_BASE, TARGET_VIDEO_NAME, f"{TARGET_VIDEO_NAME}.mp4")
    vr = VideoReader(video_path, ctx=cpu(0))
    fps = vr.get_avg_fps()
    start_frame = int(VIDEO_START_SEC * fps)
    end_frame = int(VIDEO_END_SEC * fps)
    end_frame = min(end_frame, len(vr) - 1)

    segment_frame_indices = np.linspace(start_frame, end_frame, VIDEO_NFRAMES, dtype=int)
    segment_frames = vr.get_batch(segment_frame_indices).asnumpy()
    frame_images = [Image.fromarray(frame) for frame in segment_frames]
    FRAME_IMAGES = frame_images

    print(f"\nVideo: {TARGET_VIDEO_NAME}, using {VIDEO_START_SEC}-{VIDEO_END_SEC}s")

    # 优化器
    trainable_params = [p for p in SUM_MODEL.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE)

    # 训练记录
    history = []
    best_val_acc = 0.0
    best_val_prob = 0.0
    best_saliency_maps = None

    # 初始评估 - 保留全部tokens (100%)，使用未finetune的SUM
    print("\n" + "=" * 60)
    print("Initial evaluation - 100% tokens (no drop, unfinetuned SUM)...")
    print("=" * 60)

    init_train_acc_full, init_train_prob_full, _ = evaluate_on_set(
        model, processor, frame_images, train_set, video_path, keep_ratio=1.0)
    init_val_acc_full, init_val_prob_full, _ = evaluate_on_set(
        model, processor, frame_images, val_set, video_path, keep_ratio=1.0)

    print(f"[100% tokens] Train - Acc: {init_train_acc_full:.4f}, Avg Prob: {init_train_prob_full:.4f}")
    print(f"[100% tokens] Val   - Acc: {init_val_acc_full:.4f}, Avg Prob: {init_val_prob_full:.4f}")

    # 初始评估 - 使用未finetune的SUM drop 50%
    print("\n" + "=" * 60)
    print("Initial evaluation - 50% tokens (unfinetuned SUM)...")
    print("=" * 60)

    init_train_acc_drop, init_train_prob_drop, _ = evaluate_on_set(
        model, processor, frame_images, train_set, video_path, keep_ratio=KEEP_RATIO_END)
    init_val_acc_drop, init_val_prob_drop, _ = evaluate_on_set(
        model, processor, frame_images, val_set, video_path, keep_ratio=KEEP_RATIO_END)

    print(f"[50% tokens, unfinetuned SUM] Train - Acc: {init_train_acc_drop:.4f}, Avg Prob: {init_train_prob_drop:.4f}")
    print(f"[50% tokens, unfinetuned SUM] Val   - Acc: {init_val_acc_drop:.4f}, Avg Prob: {init_val_prob_drop:.4f}")

    # 清理CUDA缓存，避免评估后状态不稳定
    torch.cuda.empty_cache()

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

    for iteration in range(NUM_ITERATIONS):
        # 更新温度和keep_ratio
        CURRENT_TEMPERATURE = get_temperature(iteration, TEMP_ANNEAL_STEPS, TEMP_START, TEMP_END)
        CURRENT_KEEP_RATIO = get_keep_ratio(iteration, KEEP_RATIO_ANNEAL_STEPS, KEEP_RATIO_START, KEEP_RATIO_END)

        # 随机选择一个训练样本
        q = random.choice(train_set)
        inputs = prepare_inputs(processor, frame_images, q['question'], q['options'])
        correct_letter = chr(65 + q['correct_answer'])
        correct_token_id = processor.tokenizer.encode(correct_letter, add_special_tokens=False)[0]

        # Forward
        outputs = model(**inputs, drop_method='feature', drop_threshold=0.5,
                       drop_absolute=False, video_path=video_path)

        last_logits = outputs.logits[0, -1, :]
        answer_prob = F.softmax(last_logits.float(), dim=-1)[correct_token_id]
        loss = -torch.log(answer_prob + 1e-8)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        current_logits = CURRENT_SALIENCY_LOGITS.detach() if CURRENT_SALIENCY_LOGITS is not None else None
        num_kept = int(CURRENT_HARD_MASK.sum().item()) if CURRENT_HARD_MASK is not None else 0

        iter_record = {
            'iter': iteration + 1,
            'prob': answer_prob.item(),
            'loss': loss.item(),
            'temp': CURRENT_TEMPERATURE,
            'keep_ratio': CURRENT_KEEP_RATIO,
            'num_kept': num_kept,
            'question_idx': q['index'],
        }

        print(f"Iter {iteration+1}: prob={answer_prob.item():.4f}, loss={loss.item():.4f}, "
              f"temp={CURRENT_TEMPERATURE:.2f}, keep={CURRENT_KEEP_RATIO:.2f} ({num_kept})")

        # 定期验证
        if (iteration + 1) % VAL_EVERY_ITERS == 0:
            train_acc, train_prob, _ = evaluate_on_set(model, processor, frame_images, train_set, video_path)
            val_acc, val_prob, _ = evaluate_on_set(model, processor, frame_images, val_set, video_path)

            iter_record['train_acc'] = train_acc
            iter_record['train_prob'] = train_prob
            iter_record['val_acc'] = val_acc
            iter_record['val_prob'] = val_prob

            print(f"  [Val] Train Acc: {train_acc:.4f}, Prob: {train_prob:.4f} | "
                  f"Val Acc: {val_acc:.4f}, Prob: {val_prob:.4f}")

            # 保存最佳模型（基于验证集准确率）
            if val_acc > best_val_acc or (val_acc == best_val_acc and val_prob > best_val_prob):
                best_val_acc = val_acc
                best_val_prob = val_prob
                with torch.no_grad():
                    frame_tensors = preprocess_frames(FRAME_IMAGES)
                    condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
                    condition[:, CONDITION_INDEX] = 1.0
                    best_saliency_maps = SUM_MODEL(frame_tensors, condition).detach().cpu().numpy()

                # 保存最佳权重
                torch.save(SUM_MODEL.state_dict(), os.path.join(BASE_DIR, f"sum_multi_best_{TARGET_VIDEO_NAME}.pt"))
                print(f"  -> New best model saved! Val Acc: {val_acc:.4f}, Prob: {val_prob:.4f}")

        history.append(iter_record)

        # 每 50 个 iteration 保存可视化
        if (iteration + 1) % 50 == 0:
            with torch.no_grad():
                frame_tensors = preprocess_frames(FRAME_IMAGES)
                condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
                condition[:, CONDITION_INDEX] = 1.0
                current_saliency_maps = SUM_MODEL(frame_tensors, condition).cpu().numpy()
            save_visualization(current_saliency_maps, segment_frames, TARGET_VIDEO_NAME, iteration + 1, BASE_DIR, VIDEO_GRID_THW)

    # 最终评估
    print("\n" + "=" * 60)
    print(f"最终评估 (temp=0.01, keep_ratio={KEEP_RATIO_END})")
    print("=" * 60)

    final_train_acc, final_train_prob, train_probs = evaluate_on_set(model, processor, frame_images, train_set, video_path)
    final_val_acc, final_val_prob, val_probs = evaluate_on_set(model, processor, frame_images, val_set, video_path)

    print(f"Final Train - Acc: {final_train_acc:.4f}, Avg Prob: {final_train_prob:.4f}")
    print(f"Final Val   - Acc: {final_val_acc:.4f}, Avg Prob: {final_val_prob:.4f}")
    print(f"Best Val    - Acc: {best_val_acc:.4f}, Avg Prob: {best_val_prob:.4f}")

    # 获取最终显著性图
    with torch.no_grad():
        frame_tensors = preprocess_frames(FRAME_IMAGES)
        condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
        condition[:, CONDITION_INDEX] = 1.0
        final_saliency_maps = SUM_MODEL(frame_tensors, condition).cpu().numpy()

    # 保存结果
    results = {
        'video': TARGET_VIDEO_NAME,
        'num_train': len(train_set),
        'num_val': len(val_set),
        'initial_100pct': {
            'train_acc': init_train_acc_full,
            'train_prob': init_train_prob_full,
            'val_acc': init_val_acc_full,
            'val_prob': init_val_prob_full,
        },
        'initial_50pct_unfinetuned': {
            'train_acc': init_train_acc_drop,
            'train_prob': init_train_prob_drop,
            'val_acc': init_val_acc_drop,
            'val_prob': init_val_prob_drop,
        },
        'final': {
            'train_acc': final_train_acc,
            'train_prob': final_train_prob,
            'val_acc': final_val_acc,
            'val_prob': final_val_prob,
        },
        'best_val': {
            'acc': best_val_acc,
            'prob': best_val_prob,
        },
        'history': history,
        'train_set': [{'index': q['index'], 'question': q['question']} for q in train_set],
        'val_set': [{'index': q['index'], 'question': q['question']} for q in val_set],
        'config': {
            'learning_rate': LEARNING_RATE,
            'num_iterations': NUM_ITERATIONS,
            'temp_start': TEMP_START,
            'temp_end': TEMP_END,
            'temp_anneal_steps': TEMP_ANNEAL_STEPS,
            'keep_ratio_start': KEEP_RATIO_START,
            'keep_ratio_end': KEEP_RATIO_END,
            'keep_ratio_anneal_steps': KEEP_RATIO_ANNEAL_STEPS,
            'condition_index': CONDITION_INDEX,
            'val_every_iters': VAL_EVERY_ITERS,
        }
    }

    with open(os.path.join(BASE_DIR, f"sum_multi_results_{TARGET_VIDEO_NAME}.json"), 'w') as f:
        json.dump(results, f, indent=2)

    # 保存最终权重
    torch.save(SUM_MODEL.state_dict(), os.path.join(BASE_DIR, f"sum_multi_final_{TARGET_VIDEO_NAME}.pt"))
    print(f"\nSaved final SUM weights to {BASE_DIR}/sum_multi_final_{TARGET_VIDEO_NAME}.pt")

    # 保存最终可视化
    save_visualization(final_saliency_maps, segment_frames, TARGET_VIDEO_NAME, NUM_ITERATIONS, BASE_DIR, VIDEO_GRID_THW)

    # 保存最佳结果可视化
    if best_saliency_maps is not None:
        save_visualization(best_saliency_maps, segment_frames, TARGET_VIDEO_NAME + "_best", 0, BASE_DIR, VIDEO_GRID_THW)


if __name__ == "__main__":
    main()
