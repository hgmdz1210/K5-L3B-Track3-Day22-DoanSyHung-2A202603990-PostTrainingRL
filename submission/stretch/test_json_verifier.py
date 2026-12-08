"""S3 - test verifier JSON: khóa trùng, bool, giá trị sai và các ca biên."""

import pytest

from submission.stretch.json_verifier import parse_json_answer, verify_json

pytestmark = pytest.mark.stretch


@pytest.mark.parametrize("text", [
    '{"net_quantity": 12}',
    '  {"net_quantity":12}\n',
    '{\n  "net_quantity": 12\n}',
])
def test_valid_json_accepted(text):
    assert verify_json(text, "12") == 1.0


def test_negative_and_zero_accepted():
    assert verify_json('{"net_quantity": -7}', "-7") == 1.0
    assert verify_json('{"net_quantity": 0}', "0") == 1.0


def test_duplicate_keys_rejected():
    # json.loads mặc định giữ giá trị cuối (12) -> verifier ngây thơ sẽ chấm đúng.
    text = '{"net_quantity": 7, "net_quantity": 12}'
    assert verify_json(text, "12") == 0.0
    assert parse_json_answer(text) is None


@pytest.mark.parametrize("text", ['{"net_quantity": true}', '{"net_quantity": false}'])
def test_bool_rejected(text):
    # True == 1 và False == 0 trong Python, nên phải kiểm type(value) is int.
    assert verify_json(text, "1") == 0.0
    assert verify_json(text, "0") == 0.0


@pytest.mark.parametrize("text", [
    '{"net_quantity": 13}',            # sai giá trị
    '{"net_quantity": 12.0}',          # float
    '{"net_quantity": 1.2e1}',         # số mũ
    '{"net_quantity": "12"}',          # chuỗi
    '{"net_quantity": [12]}',          # list
    '{"net_quantity": null}',
    '{"net_quantity": NaN}',
    '{"quantity": 12}',                # sai tên khóa
    '{"net_quantity": 12, "note": 1}', # khóa thừa
    '[{"net_quantity": 12}]',          # không phải object
    'Đáp số: {"net_quantity": 12}',    # có chữ ngoài JSON
    '{"net_quantity": 12} xong',
    '{"net_quantity": 012}',           # số 0 đầu (JSON cấm)
    '{"net_quantity": +12}',
    '{"net_quantity": 12',             # JSON hỏng
    '',
])
def test_wrong_values_rejected(text):
    assert verify_json(text, "12") == 0.0


def test_negative_zero_rejected():
    assert verify_json('{"net_quantity": -0}', "0") == 0.0


def test_truncated_and_bad_inputs():
    assert verify_json('{"net_quantity": 12}', "12", truncated=True) == 0.0
    assert verify_json('{"net_quantity": 12}', "012") == 0.0
    assert verify_json(None, "12") == 0.0
    assert verify_json('{"net_quantity": 12}', "12", truncated=1) == 0.0
