"""S3 - Verifier cho đầu ra JSON {"net_quantity": <int>}.

Hợp đồng (chặt như C1 nhưng cho JSON):
  * Toàn bộ completion (bỏ whitespace hai đầu) là đúng một object JSON.
  * Object có đúng một khóa "net_quantity"; khóa trùng bị loại (json mặc định giữ
    giá trị cuối, nên một completion có thể "đoán hai lần" như ca duplicate của C1).
  * Giá trị là số nguyên JSON thật: không nhận bool (True là int trong Python),
    không nhận 12.0, "12", NaN/Infinity, -0.
  * Completion bị cắt (truncated) luôn được 0.
Chỉ dùng stdlib.
"""

import json
import re

_C0 = re.compile(r"0|-?[1-9][0-9]*")


class _Reject(ValueError):
    """Completion vi phạm hợp đồng JSON."""


def _no_duplicates(pairs):
    keys = [key for key, _ in pairs]
    if len(keys) != len(set(keys)):
        raise _Reject("Khóa trùng trong object JSON.")
    return dict(pairs)


def _reject_constant(name):
    raise _Reject(f"Hằng số không hợp lệ: {name}")


def _strict_int(literal: str) -> int:
    # Ngữ pháp JSON đã cấm số 0 đầu và dấu +, còn -0 thì vẫn hợp lệ: chặn thêm ở đây.
    if not _C0.fullmatch(literal):
        raise _Reject(f"Số nguyên không chuẩn: {literal}")
    return int(literal)


def parse_json_answer(text):
    """Trả int net_quantity nếu completion đúng hợp đồng JSON, ngược lại None."""
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(text, object_pairs_hook=_no_duplicates,
                          parse_constant=_reject_constant, parse_int=_strict_int)
    except (ValueError, RecursionError):  # JSONDecodeError và _Reject đều là ValueError
        return None
    if not isinstance(data, dict) or set(data) != {"net_quantity"}:
        return None
    value = data["net_quantity"]
    # type(...) is int: loại bool (True/False) và float (12.0).
    return value if type(value) is int else None


def verify_json(text, answer, truncated: bool = False) -> float:
    """1.0 nếu completion JSON hợp lệ và net_quantity bằng answer (chuỗi C0), ngược lại 0.0."""
    if not isinstance(answer, str) or not _C0.fullmatch(answer) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    value = parse_json_answer(text)
    return 1.0 if value is not None and value == int(answer) else 0.0
