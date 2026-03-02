# Copyright 2024 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
Video Event Segmentation Reward Function for EasyR1 training framework.

Only uses ground_truth (the answer field, i.e. <events>...</events>) to
parse GT segments. No metadata or extra fields needed.

Reward = (1 - format_weight) * segmentation_score + format_weight * format_score

segmentation_score = matched_reward * count_penalty
matched_reward     = sum(per_pair_rewards) / num_gt
per_pair_reward    = iou_weight * IoU + l1_weight * L1_score
count_penalty      = exp(-beta * |num_pred - num_gt| / num_gt)
"""

import math
import re
from typing import Any, List

import numpy as np
from scipy.optimize import linear_sum_assignment

# ──────────────── Metadata ────────────────
REWARD_NAME = "video_segmentation"
REWARD_TYPE = "batch"

# ──────────────── Regex patterns ────────────────
EVENTS_PATTERN = re.compile(r"<events>(.*?)</events>", re.DOTALL)
SEGMENT_PATTERN = re.compile(r"\[\s*([0-9]*\.?[0-9]+)\s*,\s*([0-9]*\.?[0-9]+)\s*\]")


# ──────────────────────────────────────────
# Parsing
# ──────────────────────────────────────────
def parse_segments(text: str, duration: float = None) -> List[List[float]]:
    """从 <events>...</events> 中提取合法的 [start, end] 列表。"""
    if not text:
        return []
    events_match = EVENTS_PATTERN.search(str(text))
    if events_match is None:
        return []

    segments: List[List[float]] = []
    for m in SEGMENT_PATTERN.finditer(events_match.group(1)):
        try:
            start, end = float(m.group(1)), float(m.group(2))
        except (ValueError, TypeError):
            continue
        if start >= end or start < 0:
            continue
        if duration is not None and end > duration + 1e-6:
            continue
        segments.append([start, end])
    return segments


# ──────────────────────────────────────────
# IoU / L1
# ──────────────────────────────────────────
def temporal_iou(pred: List[float], gt: List[float]) -> float:
    inter = max(0.0, min(pred[1], gt[1]) - max(pred[0], gt[0]))
    union = (pred[1] - pred[0]) + (gt[1] - gt[0]) - inter
    return inter / union if union > 0 else 0.0


def l1_score(pred: List[float], gt: List[float], duration: float, alpha: float) -> float:
    if duration <= 0:
        return 0.0
    return math.exp(-alpha * (abs(pred[0] - gt[0]) + abs(pred[1] - gt[1])) / duration)


# ──────────────────────────────────────────
# Core reward
# ──────────────────────────────────────────
def segmentation_reward(
    pred_segs: List[List[float]],
    gt_segs: List[List[float]],
    duration: float,
    alpha: float = 0.1,
    beta: float = 0.5,
    iou_weight: float = 1.0,
    l1_weight: float = 0.0,
) -> float:
    num_pred, num_gt = len(pred_segs), len(gt_segs)
    if num_pred == 0 or num_gt == 0:
        return 0.0

    cost = np.zeros((num_pred, num_gt), dtype=np.float64)
    for i in range(num_pred):
        for j in range(num_gt):
            cost[i, j] = 1.0 - temporal_iou(pred_segs[i], gt_segs[j])

    row_ind, col_ind = linear_sum_assignment(cost)

    pair_rewards = []
    for r, c in zip(row_ind, col_ind):
        iou = 1.0 - cost[r, c]
        l1 = l1_score(pred_segs[r], gt_segs[c], duration, alpha)
        pair_rewards.append(iou_weight * iou + l1_weight * l1)

    matched_reward = sum(pair_rewards) / num_gt
    count_penalty = math.exp(-beta * abs(num_pred - num_gt) / num_gt)
    return float(matched_reward * count_penalty)


def format_reward(response: str) -> float:
    """检查输出是否包含合法的 <events>...</events> 块。"""
    return 1.0 if EVENTS_PATTERN.search(response) else 0.0


# ──────────────────────────────────────────
# Main entry: compute_score
# ──────────────────────────────────────────
def compute_score(
    reward_inputs: list[dict[str, Any]],
    alpha: float = 0.1,
    beta: float = 0.5,
    iou_weight: float = 1.0,
    l1_weight: float = 0.0,
    format_weight: float = 0.1,
) -> list[dict[str, float]]:
    """
    Args:
        reward_inputs: each dict has "response" and "ground_truth".
                       ground_truth is the answer field (<events>...</events>).
    Returns:
        list[dict] with overall / format / segmentation scores.
    """
    scores = []
    for item in reward_inputs:
        response = item["response"]
        ground_truth = item["ground_truth"]

        # Parse GT segments from ground_truth (<events>...</events>)
        gt_segs = parse_segments(ground_truth)
        if not gt_segs:
            scores.append({"overall": 0.0, "format": 0.0, "segmentation": 0.0})
            continue

        # Estimate duration from GT max end
        duration = max(seg[1] for seg in gt_segs) * 1.1

        # Parse model predictions
        pred_segs = parse_segments(response, duration=duration)

        fmt = format_reward(response)
        seg = segmentation_reward(pred_segs, gt_segs, duration, alpha, beta, iou_weight, l1_weight) if pred_segs else 0.0
        overall = (1 - format_weight) * seg + format_weight * fmt

        scores.append({"overall": overall, "format": fmt, "segmentation": seg})

    return scores
