#!/usr/bin/env python3
"""
Process video with LightGlue to match consecutive frames.
Each frame is matched with the previous frame and matched keypoints are visualized.
"""

import cv2
import torch
import numpy as np
from pathlib import Path
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd
from tqdm import tqdm


def load_frame_as_tensor(frame):
    """Convert OpenCV frame (BGR) to tensor format expected by LightGlue."""
    # Convert BGR to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Convert to float and normalize to [0, 1]
    frame_tensor = torch.from_numpy(frame_rgb).float() / 255.0
    # Change from HWC to CHW
    frame_tensor = frame_tensor.permute(2, 0, 1)
    return frame_tensor


def visualize_matches(frame, keypoints_curr, keypoints_prev, matches):
    """
    Visualize matched keypoints on the current frame.

    Args:
        frame: Current frame (numpy array, BGR)
        keypoints_curr: Keypoints in current frame (N x 2)
        keypoints_prev: Keypoints in previous frame (M x 2)
        matches: Match indices (K x 2)

    Returns:
        Frame with matched keypoints drawn
    """
    frame_vis = frame.copy()

    # Draw matched keypoints in current frame
    for match in matches:
        idx_curr = match[1]  # match[1] is the index in current frame (image1)
        kp_curr = keypoints_curr[idx_curr]

        # Draw circle at matched keypoint
        x, y = int(kp_curr[0]), int(kp_curr[1])
        cv2.circle(frame_vis, (x, y), 5, (0, 255, 0), 2)  # Green circle
        cv2.circle(frame_vis, (x, y), 2, (0, 0, 255), -1)  # Red center

    # Add text showing number of matches
    text = f"Matches: {len(matches)}"
    cv2.putText(frame_vis, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                1, (0, 255, 0), 2, cv2.LINE_AA)

    return frame_vis


def process_video(video_path, output_path, device='cuda'):
    """
    Process video with LightGlue frame-by-frame matching.

    Args:
        video_path: Path to input video
        output_path: Path to output video
        device: 'cuda' or 'cpu'
    """
    # Check if CUDA is available
    if device == 'cuda' and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = 'cpu'

    # Initialize LightGlue models
    print("Loading LightGlue models...")
    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features='superpoint', filter_threshold=0.8).eval().to(device)

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    # Get video properties
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"Video properties: {width}x{height} @ {fps} FPS, {total_frames} frames")

    # Initialize video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(str(output_path), fourcc, fps, (width, height))

    # Process frames
    frames_processed = []
    prev_frame_tensor = None
    prev_feats = None
    frame_idx = 0

    print("Processing frames...")
    with tqdm(total=total_frames) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # First frame: no matching, just add original frame
            if frame_idx == 0:
                frames_processed.append(frame)

                # Extract features for next iteration
                frame_tensor = load_frame_as_tensor(frame).to(device)
                with torch.no_grad():
                    prev_feats = extractor.extract(frame_tensor)
                prev_frame_tensor = frame_tensor

            else:
                # Match with previous frame
                curr_frame_tensor = load_frame_as_tensor(frame).to(device)

                with torch.no_grad():
                    # Extract features from current frame
                    curr_feats = extractor.extract(curr_frame_tensor)

                    # Match features
                    matches01 = matcher({'image0': prev_feats, 'image1': curr_feats})

                    # Remove batch dimension
                    prev_feats_cpu, curr_feats_cpu, matches01_cpu = [
                        rbd(x) for x in [prev_feats, curr_feats, matches01]
                    ]

                    # Get match indices and keypoints
                    matches = matches01_cpu['matches'].cpu().numpy()  # (K, 2)
                    keypoints_prev = prev_feats_cpu['keypoints'].cpu().numpy()
                    keypoints_curr = curr_feats_cpu['keypoints'].cpu().numpy()

                # Visualize matches on current frame
                frame_vis = visualize_matches(frame, keypoints_curr, keypoints_prev, matches)
                frames_processed.append(frame_vis)

                # Update previous frame for next iteration
                prev_feats = curr_feats
                prev_frame_tensor = curr_frame_tensor

            frame_idx += 1
            pbar.update(1)

    # Write all frames to output video
    print("Writing output video...")
    for frame in tqdm(frames_processed):
        out.write(frame)

    # Cleanup
    cap.release()
    out.release()

    print(f"Done! Output saved to: {output_path}")
    print(f"Processed {len(frames_processed)} frames")


if __name__ == "__main__":
    # Paths
    video_path = Path("/home/wang/LVUgaze/reconstructed_video_f40a38d3.mp4")
    output_path = Path("/home/wang/LVUgaze/reconstructed_video_with_lightglue_matches.mp4")

    # Process video
    process_video(video_path, output_path, device='cuda')
