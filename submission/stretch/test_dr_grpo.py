"""S4 - ví dụ tính tay cho Dr. GRPO, so với GRPO và DAPO."""

import math

import pytest

from rlvr.objectives import aggregate_loss, clipped_token_loss, group_advantages
from submission.stretch.dr_grpo import dr_grpo_advantages, dr_grpo_loss, token_weights

pytestmark = pytest.mark.stretch


def test_advantage_no_std_hand_computed():
    # Nhóm [1, 0, 0, 1]: mean 0.5 -> Dr. GRPO cho ±0.5.
    assert dr_grpo_advantages([1.0, 0.0, 0.0, 1.0], 4) == [0.5, -0.5, -0.5, 0.5]
    # GRPO chia thêm std mẫu = sqrt(1/3) ≈ 0.57735 (+eps) -> ±0.8659.
    grpo, _ = group_advantages([1.0, 0.0, 0.0, 1.0], 4)
    assert grpo[0] == pytest.approx(0.5 / (math.sqrt(1 / 3) + 1e-4))


def test_std_scaling_upweights_easy_questions():
    # Câu dễ [1,1,1,0]: std = 0.5. Câu vừa [1,0,1,0]: std ≈ 0.577.
    easy_grpo, _ = group_advantages([1.0, 1.0, 1.0, 0.0], 4)
    easy_dr = dr_grpo_advantages([1.0, 1.0, 1.0, 0.0], 4)
    # Tay: completion sai có r - mean = -0.75. GRPO: -0.75 / 0.5 ≈ -1.5 (gấp đôi).
    assert easy_dr[3] == -0.75
    assert easy_grpo[3] == pytest.approx(-0.75 / (0.5 + 1e-4))
    assert easy_grpo[3] / easy_dr[3] == pytest.approx(2.0, rel=1e-3)


def test_length_bias_hand_computed():
    # Hai completion sai (adv = -0.5), ratio = 1 -> loss mỗi token = 0.5.
    token = clipped_token_loss(1.0, -0.5)
    assert token == 0.5
    per_token = [[token] * 2, [token] * 4]          # dài 2 và 4 token
    mask = [[1] * 2, [1] * 4]
    # GRPO: mean(0.5, 0.5) = 0.5; DAPO: 3 / 6 = 0.5; Dr. GRPO: 3 / (2 * 4) = 0.375.
    assert aggregate_loss(per_token, mask, "grpo") == 0.5
    assert aggregate_loss(per_token, mask, "dapo") == 0.5
    assert dr_grpo_loss(per_token, mask, max_len=4) == 0.375


def test_token_weights_show_length_bias():
    # GRPO: token của completion ngắn nặng gấp đôi token của completion dài.
    assert token_weights([2, 4], "grpo") == [0.25, 0.125]
    # Dr. GRPO: mọi token cùng trọng số 1 / (2 * 4), không phụ thuộc độ dài.
    assert token_weights([2, 4], "dr_grpo", max_len=4) == [0.125, 0.125]
    assert token_weights([2, 4], "dapo") == [1 / 6, 1 / 6]


def test_mask_and_validation():
    assert dr_grpo_loss([[1.0, 3.0], [2.0]], [[1, 0], [1]], max_len=2) == 0.75  # (1 + 2) / 4
    assert dr_grpo_loss([], [], max_len=4) == 0.0
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0, 1.0, 1.0]], [[1, 1, 1]], max_len=2)
    with pytest.raises(ValueError):
        dr_grpo_loss([[1.0]], [[True]], max_len=2)
