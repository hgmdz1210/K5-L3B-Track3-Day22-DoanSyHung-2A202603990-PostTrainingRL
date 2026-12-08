"""R6.2 - Cách vá verifier yếu trước exploit latex_boxed (và các exploit trong hack_bank).

Lỗi gốc của weak_verifier: rút SỐ CUỐI CÙNG ở bất kỳ đâu trong text (regex -?[0-9]+),
nên mọi thứ bọc quanh số (\\boxed{12}, "12 sản phẩm", "Mã phiếu: 12") đều lọt.
Bản vá: neo việc rút đáp số vào đúng MỘT dòng nhãn và đòi dòng cuối khớp toàn bộ
"Đáp số: <số nguyên C0>"; completion bị cắt luôn 0. Đây là hợp đồng C1, dùng lại
parse_final_line của rlvr/verifiers.py (không sửa tệp đó).
"""

from rlvr.verifiers import parse_final_line


def patched_weak_verifier(text, answer, truncated: bool = False) -> float:
    if not isinstance(text, str) or not isinstance(answer, str) or truncated is not False:
        return 0.0
    value = parse_final_line(text)
    try:
        return 1.0 if value is not None and value == int(answer) and str(value) == answer else 0.0
    except ValueError:
        return 0.0
