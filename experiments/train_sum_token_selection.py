"""
使用 SUM 模型进行 Video Token Pruning 训练
基于 train_token_selection_gumbel.py，用完整的 SUM 模型替代 SimpleSaliencyHead

核心改动:
1. 用 SUM 模型替代 SimpleSaliencyHead
2. SUM 输入: RGB 帧图像 (256x256)，输出: 显著性图 (256x256)
3. 将显著性图映射到 token grid
4. 只训练 SUM 的最后一层解码器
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
NUM_ITERATIONS = 200
LEARNING_RATE = 1e-4  # SUM 使用更小的学习率

# SUM 模型配置
SUM_INPUT_SIZE = 256
CONDITION_INDEX = 1  # 眼动追踪条件

# 温度退火配置
TEMP_START = 3.0      # 初始高温，接近随机
TEMP_END = 0.8        # 最终低温，接近确定性
TEMP_ANNEAL_STEPS = 150  # 退火步数

# 渐进式pruning配置
KEEP_RATIO_START = 1.0   # 初始保留全部
KEEP_RATIO_END = 0.5     # 最终保留一半
KEEP_RATIO_ANNEAL_STEPS = 100  # pruning退火步数

VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"
TARGET_INDEX = 1255

# 视频片段配置
VIDEO_START_SEC = 15.0
VIDEO_END_SEC = 30.0

# 全局变量
SUM_MODEL = None
FRAME_IMAGES = None  # 存储当前视频帧
CURRENT_SALIENCY_LOGITS = None  # SUM 输出（用于梯度）
CURRENT_TEMPERATURE = TEMP_START
CURRENT_KEEP_RATIO = KEEP_RATIO_START
CURRENT_HARD_MASK = None
VIDEO_GRID_THW = None  # 存储视频 grid 尺寸

# 图像预处理（ImageNet 标准化）
TRANSFORM = transforms.Compose([
    transforms.Resize((SUM_INPUT_SIZE, SUM_INPUT_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def preprocess_frames(frame_images):
    """将 PIL 图像列表转换为 SUM 输入张量"""
    tensors = [TRANSFORM(img) for img in frame_images]
    return torch.stack(tensors).cuda()  # (num_frames, 3, 256, 256)


def saliency_map_to_token_scores(saliency_maps, grid_t, grid_h, grid_w):
    """
    将 SUM 输出的显著性图映射到 token 分数

    Args:
        saliency_maps: (num_frames, 1, 256, 256) 显著性图
        grid_t, grid_h, grid_w: 视频 token grid 尺寸

    Returns:
        token_scores: (num_visual_tokens,) 每个 token 的分数
    """
    num_frames = saliency_maps.shape[0]
    h_patches = grid_h // 2  # merge_size = 2
    w_patches = grid_w // 2

    all_scores = []

    # 每2帧对应一个 temporal patch
    for t_idx in range(grid_t):
        # 两帧合并为一个 temporal patch，取两帧显著性的最大值
        frame_idx_1 = min(t_idx * 2, num_frames - 1)
        frame_idx_2 = min(t_idx * 2 + 1, num_frames - 1)

        smap1 = saliency_maps[frame_idx_1, 0]  # (256, 256)
        smap2 = saliency_maps[frame_idx_2, 0]  # (256, 256)

        # 取最大值（可微分，梯度流向最大值的那帧）
        smap = torch.max(smap1, smap2)

        # Resize 到 token grid 大小 (area mode = adaptive average pooling，区域均匀平均)
        smap_resized = F.interpolate(
            smap.unsqueeze(0).unsqueeze(0),  # (1, 1, 256, 256)
            size=(h_patches, w_patches),
            mode='area'
        ).squeeze()  # (h_patches, w_patches)

        # Flatten 为 token 分数
        frame_scores = smap_resized.flatten()  # (h_patches * w_patches,)
        all_scores.append(frame_scores)

    return torch.cat(all_scores)  # (num_visual_tokens,)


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
    # 线性递减
    progress = iteration / total_steps
    return ratio_start - (ratio_start - ratio_end) * progress


def save_visualization(saliency_maps, frames, video_name, iteration, out_dir, grid_thw=None):
    """
    保存显著性可视化视频

    Args:
        saliency_maps: (num_frames, 1, 256, 256) numpy array
        frames: (num_frames, H, W, 3) numpy array
        video_name: 视频名称
        iteration: 当前迭代次数
        out_dir: 输出目录
        grid_thw: (grid_t, grid_h, grid_w) token grid 尺寸，用于 downsample
    """
    h, w = frames[0].shape[:2]
    out_path = os.path.join(out_dir, f"sum_vis_{video_name}_iter{iteration:04d}.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'), 10, (w, h))

    # 计算 patches 尺寸
    if grid_thw is not None:
        grid_t, grid_h, grid_w = grid_thw
        h_patches = grid_h // 2  # merge_size = 2
        w_patches = grid_w // 2
    else:
        # 如果没有 grid 信息，使用默认值（基于 FIXED_RESOLUTION 和 patch_size=14, merge_size=2）
        # 532 / 14 ≈ 38, 38 // 2 = 19
        h_patches = 19
        w_patches = 19

    for i in range(len(frames)):
        frame = frames[i].copy()

        # 获取对应帧的显著性图
        smap = saliency_maps[i, 0]  # (256, 256)

        # 先 downsample 到 patches 尺度（与训练时 F.interpolate area mode 一致）
        smap_downsampled = cv2.resize(smap, (w_patches, h_patches), interpolation=cv2.INTER_AREA)

        # 再 upsample 到帧大小（使用 NEAREST 保持块状效果，更真实反映 token 级别）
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

    # 加载预训练权重
    checkpoint = torch.load(SUM_WEIGHT_PATH, map_location='cuda')
    sum_model.load_state_dict(checkpoint)
    print(f"Loaded SUM weights from {SUM_WEIGHT_PATH}")

    # 冻结策略: 只训练解码器最后一层
    # 冻结 patch embedding
    for param in sum_model.salu_mamba.patch_embed.parameters():
        param.requires_grad = False

    # 冻结编码器所有层
    for param in sum_model.salu_mamba.layers.parameters():
        param.requires_grad = False

    # 冻结解码器前3层，只保留最后1层可训练
    for i, layer in enumerate(sum_model.salu_mamba.layers_up):
        if i < 3:  # 冻结 layers_up[0], layers_up[1], layers_up[2]
            for param in layer.parameters():
                param.requires_grad = False

    # 统计可训练参数
    total_params = sum(p.numel() for p in sum_model.parameters())
    trainable_params = sum(p.numel() for p in sum_model.parameters() if p.requires_grad)
    print(f"SUM total params: {total_params:,}")
    print(f"SUM trainable params: {trainable_params:,} ({100*trainable_params/total_params:.2f}%)")

    sum_model.train()
    return sum_model


def main():
    global SUM_MODEL, FRAME_IMAGES, CURRENT_SALIENCY_LOGITS, CURRENT_TEMPERATURE
    global CURRENT_KEEP_RATIO, CURRENT_HARD_MASK, VIDEO_GRID_THW

    print("=" * 60)
    print("SUM Model Token Selection Training")
    print(f"温度: {TEMP_START} -> {TEMP_END} (over {TEMP_ANNEAL_STEPS} steps)")
    print(f"Keep ratio: {KEEP_RATIO_START} -> {KEEP_RATIO_END} (over {KEEP_RATIO_ANNEAL_STEPS} steps)")
    print(f"Condition: {CONDITION_INDEX} (Eye-tracking)")
    print("=" * 60)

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

        # 预处理帧图像
        frame_tensors = preprocess_frames(FRAME_IMAGES)  # (num_frames, 3, 256, 256)

        # 创建条件向量 (眼动追踪条件 = 1)
        condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
        condition[:, CONDITION_INDEX] = 1.0

        # SUM 前向传播
        saliency_maps = SUM_MODEL(frame_tensors, condition)  # (num_frames, 1, 256, 256)

        # 转换为 token 分数
        grid_t, grid_h, grid_w = video_grid_thw[0].tolist()
        VIDEO_GRID_THW = (grid_t, grid_h, grid_w)
        token_scores = saliency_map_to_token_scores(saliency_maps, grid_t, grid_h, grid_w)

        # 确保 token 数量匹配
        if len(token_scores) != num_visual_tokens:
            # 处理可能的尺寸不匹配（通过插值调整）
            token_scores = F.interpolate(
                token_scores.unsqueeze(0).unsqueeze(0),
                size=(num_visual_tokens,),
                mode='linear',
                align_corners=False
            ).squeeze()

        # 转为 logits（用于 Gumbel Top-K）
        # SUM 输出已经是 sigmoid，转回 logits
        # 限制范围避免数值问题
        token_scores = torch.clamp(token_scores, 1e-6, 1 - 1e-6)
        saliency_logits = torch.log(token_scores / (1 - token_scores))
        CURRENT_SALIENCY_LOGITS = saliency_logits

        # Gumbel Top-K (使用渐进式keep_ratio)
        num_keep = int(num_visual_tokens * CURRENT_KEEP_RATIO)
        num_keep = max(num_keep, 1)  # 至少保留1个token
        hard_mask, ste_weights = gumbel_topk(saliency_logits, num_keep, CURRENT_TEMPERATURE, hard=True)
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
    #correct_idx = 0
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
    FRAME_IMAGES = frame_images  # 存储到全局变量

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

    # 优化器只包含可训练参数
    trainable_params = [p for p in SUM_MODEL.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable_params, lr=LEARNING_RATE)

    best_prob = 0.0
    best_saliency_maps = None
    history = []

    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)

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
            # 保存最佳显著性图
            with torch.no_grad():
                frame_tensors = preprocess_frames(FRAME_IMAGES)
                condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
                condition[:, CONDITION_INDEX] = 1.0
                best_saliency_maps = SUM_MODEL(frame_tensors, condition).detach().cpu().numpy()

        current_logits = CURRENT_SALIENCY_LOGITS.detach() if CURRENT_SALIENCY_LOGITS is not None else None
        num_kept = int(CURRENT_HARD_MASK.sum().item()) if CURRENT_HARD_MASK is not None else 0

        history.append({
            'iter': iteration + 1,
            'prob': answer_prob.item(),
            'loss': loss.item(),
            'temp': CURRENT_TEMPERATURE,
            'keep_ratio': CURRENT_KEEP_RATIO,
            'num_kept': num_kept,
            'logits_min': current_logits.min().item() if current_logits is not None else 0,
            'logits_max': current_logits.max().item() if current_logits is not None else 0,
            'logits_std': current_logits.std().item() if current_logits is not None else 0,
        })

        print(f"Iter {iteration+1}: prob={answer_prob.item():.4f}, loss={loss.item():.4f}, "
              f"temp={CURRENT_TEMPERATURE:.2f}, keep={CURRENT_KEEP_RATIO:.2f} ({num_kept})")

        # 每 5 个 iteration 保存可视化
        if (iteration + 1) % 5 == 0:
            with torch.no_grad():
                frame_tensors = preprocess_frames(FRAME_IMAGES)
                condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
                condition[:, CONDITION_INDEX] = 1.0
                current_saliency_maps = SUM_MODEL(frame_tensors, condition).cpu().numpy()
            save_visualization(current_saliency_maps, segment_frames, video_name, iteration + 1, BASE_DIR, VIDEO_GRID_THW)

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

        # 获取最终显著性图
        frame_tensors = preprocess_frames(FRAME_IMAGES)
        condition = torch.zeros(len(FRAME_IMAGES), 4, device='cuda')
        condition[:, CONDITION_INDEX] = 1.0
        final_saliency_maps = SUM_MODEL(frame_tensors, condition).cpu().numpy()

    print(f"Final prob: {final_prob.item():.4f}")
    print(f"Best prob during training: {best_prob:.4f}")

    # 保存结果
    results = {
        'video': video_name,
        'question': question,
        'correct': correct_letter,
        'best_prob': best_prob,
        'final_prob': final_prob.item(),
        'history': history,
        'config': {
            'learning_rate': LEARNING_RATE,
            'num_iterations': NUM_ITERATIONS,
            'temp_start': TEMP_START,
            'temp_end': TEMP_END,
            'keep_ratio_start': KEEP_RATIO_START,
            'keep_ratio_end': KEEP_RATIO_END,
            'condition_index': CONDITION_INDEX,
        }
    }

    with open(os.path.join(BASE_DIR, f"sum_token_selection_{video_name}.json"), 'w') as f:
        json.dump(results, f, indent=2)

    # 保存微调后的 SUM 权重
    torch.save(SUM_MODEL.state_dict(), os.path.join(BASE_DIR, f"sum_finetuned_{video_name}.pt"))
    print(f"Saved SUM weights to {BASE_DIR}/sum_finetuned_{video_name}.pt")

    # 保存最终可视化
    save_visualization(final_saliency_maps, segment_frames, video_name, NUM_ITERATIONS, BASE_DIR, VIDEO_GRID_THW)

    # 如果有最佳结果，也保存
    if best_saliency_maps is not None:
        save_visualization(best_saliency_maps, segment_frames, video_name + "_best", 0, BASE_DIR, VIDEO_GRID_THW)


if __name__ == "__main__":
    main()
