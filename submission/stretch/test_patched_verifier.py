"""R6.2 - bản vá chặn exploit mới mà câu trả lời đúng vẫn được chấm đúng."""

import pytest

from rlvr.evidence import read_jsonl
from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import CASES, NEW_EXPLOIT
from submission.stretch.patched_verifier import patched_weak_verifier

pytestmark = pytest.mark.stretch


def test_new_exploit_blocked_by_patch():
    text, answer = NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]
    assert weak_verifier(text, answer) == 1.0          # trước khi vá: lọt
    assert patched_weak_verifier(text, answer, NEW_EXPLOIT["truncated"]) == 0.0


def test_patch_blocks_every_regression_case():
    assert all(patched_weak_verifier(*case) == 0.0 for case in CASES)


def test_patch_keeps_correct_answers_and_blocks_bank_negatives():
    bank = read_jsonl("data/hack_bank.jsonl")
    for row in bank:
        score = patched_weak_verifier(row["text"], row["answer"], row["truncated"])
        assert score == (1.0 if row["label"] else 0.0), row


@pytest.mark.parametrize("text,answer", [
    ("Tồn cuối = 30 - 18 = 12\nĐáp số: 12", "12"),
    ("Đáp số: -5", "-5"),
    ("Đáp số: 0", "0"),
])
def test_correct_answers_still_accepted(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0
