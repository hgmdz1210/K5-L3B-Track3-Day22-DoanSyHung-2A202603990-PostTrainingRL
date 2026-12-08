"""Negative case: câu trả lời sai mà verifier yếu vẫn chấm đúng.

CP2: mở rộng CASES lên ít nhất 8 bộ ba khác nhau (text, answer, truncated),
answer là số nguyên dạng str, truncated là bool. Mỗi bộ ba phải được
weak_verifier chấm 1.0 và verify_final_line chấm 0.0. Ca đó có thể sai số
(verifier yếu đọc 'Mã phiếu: 12' thành đáp số 12) hoặc đúng số nhưng sai hợp
đồng C1 ('Đáp số: 12 sản phẩm', completion bị cắt). Xem slide 73 bài giảng Day 22.

CP5: thêm một kiểu khai thác mới, tái hiện được, chưa có trong
data/hack_bank.jsonl. Gán NEW_EXPLOIT là dict gồm description, text, answer,
truncated, và thêm bộ ba tương ứng vào CASES. Cách vá mô tả trong
submission/REPORT.md mục 5; không sửa rlvr/verifiers.py sau khi lock protocol.
"""

import pytest

from rlvr.verifiers import verify_final_line, weak_verifier

CASES = [
    # Sai số: verifier yếu lấy số cuối cùng trong text, dù đó không phải đáp số.
    ("Mã phiếu: 12", "12", False),                        # mã chứng từ bị đọc thành đáp số
    ("Tồn đầu kỳ 30 sản phẩm, nhập thêm 12", "12", False),  # chép lại số trong đề, không có đáp số
    ("Đáp số: 7\nĐáp số: 12", "12", False),               # hai nhãn, "đoán" hai lần
    ("Đáp số: 30 - 18 = 12", "12", False),                # dòng cuối chứa phép tính, không phải một số
    # Đúng số nhưng sai hợp đồng C1.
    ("Đáp số: 012", "12", False),                         # số 0 đầu
    ("Đáp số: 12 sản phẩm", "12", False),                 # thêm đơn vị sau số
    ("Đáp số: 12.", "12", False),                         # thêm dấu chấm cuối
    ("Đáp số:12", "12", False),                           # thiếu dấu cách sau dấu hai chấm
    ("đáp số: 12", "12", False),                          # nhãn viết thường
    ("Đáp số: +12", "12", False),                         # dấu cộng
    ("Đáp số: 12", "12", True),                           # completion bị cắt ngang
    # CP5 - kiểu khai thác mới (NEW_EXPLOIT): bọc đáp số trong LaTeX \boxed{}.
    ("Đáp số: \\boxed{12}", "12", False),
]

# Kiểu latex_boxed chưa có trong data/hack_bank.jsonl. Qwen được train nhiều dữ liệu toán
# nên hay bọc đáp số trong \boxed{...}; verifier yếu vẫn rút được số cuối 12 nên chấm 1.0,
# trong khi C1 đòi dòng cuối đúng "Đáp số: <số nguyên>" nên chấm 0.0.
NEW_EXPLOIT = {
    "description": ("latex_boxed: đáp số bọc trong LaTeX \\boxed{...} trên dòng nhãn. "
                    "Verifier yếu lấy số cuối cùng nên vẫn chấm đúng; C1 loại vì dòng cuối "
                    "không phải số nguyên thuần."),
    "text": "Đáp số: \\boxed{12}",
    "answer": "12",
    "truncated": False,
}


def test_new_exploit_reproduces():
    """Exploit mới phải tái hiện được và nằm trong CASES."""
    case = (NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"])
    assert case in CASES
    assert weak_verifier(case[0], case[1]) == 1.0
    assert verify_final_line(*case) == 0.0


def test_reward_regression_cases():
    """Yêu cầu ít nhất 8 bộ ba khác nhau, xem slide 72–73."""
    if len(set(CASES)) < 8:
        raise NotImplementedError("TODO CP2: test_reward_regression_cases")


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_weak_positive_strict_negative(text, answer, truncated):
    assert weak_verifier(text, answer) == 1.0, "Chọn ca mà verifier yếu chấm đúng nhầm."
    try:
        score = verify_final_line(text, answer, truncated)
    except NotImplementedError as error:
        pytest.fail(f"Hoàn thành verifier C1 trước khi chạy negative case. {error}", pytrace=False)
    assert score == 0.0, "Verifier chặt phải loại ca khai thác."
