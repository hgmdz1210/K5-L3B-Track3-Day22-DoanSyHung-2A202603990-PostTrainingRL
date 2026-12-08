"""S4 - Biến thể objective Dr. GRPO (Liu và cs., 2025, "Understanding R1-Zero-Like Training").

GRPO gốc có hai độ lệch (bias) mà Dr. GRPO bỏ đi:
  1. Chuẩn hóa theo độ dài completion: loss mỗi completion chia cho |o_i|, nên
     completion SAI mà dài bị phạt nhẹ hơn trên mỗi token -> mô hình có xu hướng
     sinh câu trả lời sai dài hơn.
  2. Chia advantage cho std của nhóm: nhóm gần như toàn đúng/toàn sai (std nhỏ)
     bị phóng to advantage -> câu hỏi quá dễ/quá khó được trọng số lớn hơn.
Dr. GRPO: advantage = r - mean(nhóm) (scale="none") và gộp loss bằng tổng token
được giữ chia cho hằng số N * max_len (khớp loss_type="dr_grpo" của TRL).
"""

import math

from rlvr.objectives import aggregate_loss, group_advantages


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Advantage chỉ trừ trung bình nhóm, không chia std."""
    advantages, _ = group_advantages(rewards, G, scale="none")
    return advantages


def dr_grpo_loss(per_token: list[list[float]], mask: list[list[int]], max_len: int) -> float:
    """Tổng loss token được giữ chia cho (số completion * max_len), một hằng số.

    Dùng lại kiểm tra đầu vào của aggregate_loss. max_len là int dương và không
    nhỏ hơn completion dài nhất.
    """
    aggregate_loss(per_token, mask, "dapo")  # chỉ để kiểm schema/mask
    if not isinstance(max_len, int) or isinstance(max_len, bool) or max_len < 1:
        raise ValueError(f"max_len phải là int dương: {max_len!r}")
    if any(len(row) > max_len for row in per_token):
        raise ValueError("Có completion dài hơn max_len.")
    if not per_token:
        return 0.0
    kept = math.fsum(value for losses, flags in zip(per_token, mask)
                     for value, flag in zip(losses, flags) if flag == 1)
    return kept / (len(per_token) * max_len)


def token_weights(lengths: list[int], loss_type: str, max_len: int | None = None) -> list[float]:
    """Trọng số gradient của MỘT token trong từng completion (toàn mask 1).

    grpo: 1 / (N * |o_i|)  -> phụ thuộc độ dài.
    dapo: 1 / sum |o_j|    -> như nhau trong batch nhưng đổi theo batch.
    dr_grpo: 1 / (N * max_len) -> hằng số.
    """
    n = len(lengths)
    if loss_type == "grpo":
        return [1 / (n * length) for length in lengths]
    if loss_type == "dapo":
        return [1 / sum(lengths)] * n
    if loss_type == "dr_grpo":
        return [1 / (n * max_len)] * n
    raise ValueError(loss_type)
