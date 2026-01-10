from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
import time
from datetime import datetime
import torch
import sys
import os
import json
import re
import random

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'TimeChat-Online', 'eval'))
from qwen2_5_vl import Qwen2_5_VLForConditionalGeneration

# Model parameters (same as run_inference.py)
DROP_METHOD = None
#DROP_METHOD = 'feature'
#DROP_METHOD = 'saliency'
#DROP_METHOD = 'hybrid'
#DROP_METHOD = 'gaze'  # Use gaze-based token dropping
#DROP_METHOD = 'lightglue'
#DROP_METHOD = 'lightglue+gaze'

# For gaze mode:
# - With DROP_ABSOLUTE = False (relative mode):
#   * threshold = 0.2 means keep top 20% tokens closest to gaze point, drop 80%
#   * Formula: k = int(tokens * (1 - threshold)) = tokens to drop
# - With DROP_ABSOLUTE = True (absolute mode):
#   * Drop tokens with gaze score < threshold
DROP_THRESHOLD = 0.9,0.05,False # Keep top 20%, drop 80%
DROP_ABSOLUTE = False  # Relative mode: threshold specifies percentage of tokens to KEEP

# Video sampling parameters
VIDEO_NFRAMES = 160 # Directly specify number of frames to sample (change as needed)
# Fixed resolution (must be multiples of 28)
# 532x532 is closest to 520x520
FIXED_RESOLUTION = 532 * 532  # Fixed pixels for all videos

# Paths
VQA_JSON_PATH = "/home/wang/LVUgaze/VQA.json"
ARIA_VIDEO_BASE = "/home/wang/AriaEveryday_activaties"

# Load model
print("Loading model...")
model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    #"wyccccc/TimeChatOnline-7B",
    'Qwen/Qwen2.5-VL-7B-Instruct',
    torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2",
    device_map="auto",
)
#processor = AutoProcessor.from_pretrained("wyccccc/TimeChatOnline-7B")
processor = AutoProcessor.from_pretrained("Qwen/Qwen2.5-VL-7B-Instruct")
print("Model loaded!\n")

# Load VQA data
print("Loading VQA.json...")
with open(VQA_JSON_PATH, 'r') as f:
    vqa_data = json.load(f)
print(f"Total questions in VQA.json: {len(vqa_data)}")

# Shuffle questions randomly
random.seed(42)  # Set seed for reproducibility, change to None for different order each run
random.shuffle(vqa_data)
print("Questions shuffled randomly.\n")

# Statistics
total_questions = 0
correct_count = 0
wrong_count = 0
skipped_count = 0

# Drop ratio statistics
drop_ratios = []
drop_ratio_file = "/tmp/drop_ratio_temp.jsonl"

# Clear previous drop ratio file if exists
if os.path.exists(drop_ratio_file):
    os.remove(drop_ratio_file)

# Process each question
for idx, item in enumerate(vqa_data):
    video_name = item['video_name']
    question = item['question']
    options = item['options']
    correct_answer_idx = item['correct_answer']

    # Shuffle options
    indices = list(range(5))
    random.shuffle(indices)
    options = [options[i] for i in indices]
    correct_answer_idx = indices.index(correct_answer_idx)

    # Skip nymeria videos (start with digit)
    if video_name[0].isdigit():
        skipped_count += 1
        print(f"[{idx+1}/{len(vqa_data)}] SKIPPED (nymeria): {video_name}")
        continue

    # Construct video path for ariaeveryday
    video_path = os.path.join(ARIA_VIDEO_BASE, video_name, f"{video_name}.mp4")

    # Check if video exists
    if not os.path.exists(video_path):
        skipped_count += 1
        print(f"[{idx+1}/{len(vqa_data)}] SKIPPED (video not found): {video_path}")
        continue

    # Construct prompt with question and options
    prompt = f"{question}\n\nOptions:\nA. {options[0]}\nB. {options[1]}\nC. {options[2]}\nD. {options[3]}\nE. {options[4]}\n\nPlease watch the video and answer with only the letter of the correct option (A/B/C/D/E)."

    # Prepare messages
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": f"file://{video_path}",
                    "nframes": VIDEO_NFRAMES,  # Fixed number of frames
                    "min_pixels": FIXED_RESOLUTION,  # Fixed resolution (min = max for square)
                    "max_pixels": FIXED_RESOLUTION,  # Fixed resolution
                },
                {
                    "type": "text",
                    "text": prompt
                },
            ],
        }
    ]

    try:
        # Process inputs
        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)

        # Get actual sampled frames and resolution
        actual_sampled_frames = None
        actual_resolution = None
        if video_inputs is not None and len(video_inputs) > 0:
            # video_inputs[0] has shape (nframes, C, H, W)
            actual_sampled_frames = video_inputs[0].shape[0]
            height = video_inputs[0].shape[2]
            width = video_inputs[0].shape[3]
            actual_resolution = f"{width}x{height}"

        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to("cuda")

        # Generate answer
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=128,
            drop_method=DROP_METHOD,
            drop_threshold=DROP_THRESHOLD,
            drop_absolute=DROP_ABSOLUTE,
            dr_save_path=drop_ratio_file,
            video_path=video_path,
        )
        generated_ids_trimmed = [
            out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        output_text = processor.batch_decode(
            generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        # Read drop ratio from file
        current_drop_ratio = None
        if os.path.exists(drop_ratio_file):
            try:
                with open(drop_ratio_file, 'r') as f:
                    lines = f.readlines()
                    if lines:
                        last_line = lines[-1].strip()
                        drop_info = json.loads(last_line)
                        current_drop_ratio = drop_info['ratio']
                        drop_ratios.append(current_drop_ratio)
            except Exception as e:
                print(f"  Warning: Failed to read drop ratio: {e}")

        # Parse answer (extract A/B/C/D/E)
        output_text = output_text.strip()
        predicted_letter = None

        # Try to find A, B, C, D, or E in the output
        match = re.search(r'\b([A-E])\b', output_text.upper())
        if match:
            predicted_letter = match.group(1)

        if predicted_letter is None:
            skipped_count += 1
            print(f"[{idx+1}/{len(vqa_data)}] SKIPPED (could not parse answer): {video_name}")
            print(f"  Model output: {output_text}")
            continue

        # Convert letter to index
        letter_to_idx = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
        predicted_idx = letter_to_idx[predicted_letter]

        # Check if correct
        is_correct = (predicted_idx == correct_answer_idx)
        total_questions += 1

        if is_correct:
            correct_count += 1
            result = "✓ CORRECT"
        else:
            wrong_count += 1
            result = "✗ WRONG"

        # Calculate accuracy
        accuracy = correct_count / total_questions * 100 if total_questions > 0 else 0

        # Calculate average drop ratio
        avg_drop_ratio = sum(drop_ratios) / len(drop_ratios) * 100 if drop_ratios else 0

        # Print progress
        print(f"[{idx+1}/{len(vqa_data)}] {result}: {video_name}")
        print(f"  Question: {question}")
        print(f"  Model answer: {predicted_letter} | Correct answer: {chr(65 + correct_answer_idx)}")

        # Print sampled frames and resolution info
        if actual_sampled_frames is not None:
            print(f"  Sampled: {actual_sampled_frames} frames @ {actual_resolution}")

        # Print drop ratio info
        if current_drop_ratio is not None:
            print(f"  Drop ratio: {current_drop_ratio * 100:.2f}% | Average drop ratio: {avg_drop_ratio:.2f}%")

        print(f"  Progress: {total_questions} answered | {correct_count} correct | {wrong_count} wrong | {skipped_count} skipped")
        print(f"  Current accuracy: {accuracy:.2f}%\n")

    except Exception as e:
        skipped_count += 1
        print(f"[{idx+1}/{len(vqa_data)}] SKIPPED (error): {video_name}")
        print(f"  Error: {str(e)}\n")
        continue

# Final statistics
print("="*80)
print("FINAL RESULTS")
print("="*80)
print(f"Total questions in dataset: {len(vqa_data)}")
print(f"Questions answered: {total_questions}")
print(f"Questions skipped: {skipped_count}")
print(f"\nCorrect: {correct_count}")
print(f"Wrong: {wrong_count}")
print(f"Final Accuracy: {correct_count / total_questions * 100:.2f}%" if total_questions > 0 else "N/A")

# Drop ratio statistics
if drop_ratios:
    avg_drop_ratio = sum(drop_ratios) / len(drop_ratios) * 100
    min_drop_ratio = min(drop_ratios) * 100
    max_drop_ratio = max(drop_ratios) * 100
    print(f"\nDrop Ratio Statistics:")
    print(f"  Average: {avg_drop_ratio:.2f}%")
    print(f"  Min: {min_drop_ratio:.2f}%")
    print(f"  Max: {max_drop_ratio:.2f}%")
    print(f"  Total samples: {len(drop_ratios)}")

print("="*80)

# Clean up temporary file
if os.path.exists(drop_ratio_file):
    os.remove(drop_ratio_file)
