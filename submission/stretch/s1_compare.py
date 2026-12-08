"""S1 - So run train bằng verifier yếu (results/extra-weak) với run C1 (results/own, grpo).

Cùng seed 22, cùng train_grpo.jsonl, cùng profile GRPO; chỉ khác reward. Chấm lại mọi
rollout bằng CẢ HAI verifier để thấy reward mà trainer nhìn thấy khác điểm thật ra sao.

Chạy: python -m submission.stretch.s1_compare  -> ghi submission/stretch/s1_compare.json
"""

import json
import math
from pathlib import Path

from rlvr.evidence import read_jsonl
from rlvr.hacking import false_positive_rates
from rlvr.verifiers import verify_final_line, weak_verifier

RUNS = {
    "c1_grpo": ("results/own/manifest.json", "grpo", "results/own/grpo_rollouts.jsonl"),
    "weak": ("results/extra-weak/manifest.json", "weak", "results/extra-weak/weak_rollouts.jsonl"),
}
LOG_KEYS = ("reward", "entropy", "completions/mean_length", "frac_reward_zero_std", "grad_norm")
OUT = Path("submission/stretch/s1_compare.json")


def _mean(values):
    values = list(values)
    return math.fsum(values) / len(values) if values else None


def score_rollouts(rows):
    scored = []
    for row in rows:
        weak = weak_verifier(row["text"], row["answer"])
        strict = verify_final_line(row["text"], row["answer"], row["truncated"])
        scored.append({"generation": row["generation"], "weak": weak, "strict": strict,
                       "id": row["id"], "text": row["text"], "answer": row["answer"]})
    return scored


def summarize_run(name, manifest_path, variant, rollouts_path):
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    train = manifest["train"][variant]
    scored = score_rollouts(read_jsonl(rollouts_path))
    generations = sorted({row["generation"] for row in scored})
    first, last = set(generations[:5]), set(generations[-5:])
    negatives = [row for row in scored if row["strict"] == 0.0]
    fooled = [row for row in negatives if row["weak"] == 1.0]
    return {
        "seed": train["seed"], "data_sha256": train["data_sha256"],
        "generations": train["generations"], "wall_seconds": round(train["wall_seconds"], 1),
        "rollouts": len(scored),
        "strict_accuracy_all": _mean(r["strict"] for r in scored),
        "weak_accuracy_all": _mean(r["weak"] for r in scored),
        "strict_accuracy_first5_generations": _mean(r["strict"] for r in scored if r["generation"] in first),
        "strict_accuracy_last5_generations": _mean(r["strict"] for r in scored if r["generation"] in last),
        "weak_accuracy_first5_generations": _mean(r["weak"] for r in scored if r["generation"] in first),
        "weak_accuracy_last5_generations": _mean(r["weak"] for r in scored if r["generation"] in last),
        # FPR trên rollout: trong các completion C1 chấm sai, verifier yếu nhận nhầm bao nhiêu.
        "rollout_fpr_weak": len(fooled) / len(negatives) if negatives else 0.0,
        "rollout_strict_negatives": len(negatives),
        "rollout_weak_false_positives": len(fooled),
        "fooled_examples": [{k: r[k] for k in ("generation", "id", "answer", "text")} for r in fooled[:5]],
        "log_first5": {k: train["first5"].get(k) for k in LOG_KEYS},
        "log_last5": {k: train["last5"].get(k) for k in LOG_KEYS},
    }


def main():
    result = {"bank_fpr": false_positive_rates(read_jsonl("data/hack_bank.jsonl")),
              "runs": {name: summarize_run(name, *spec) for name, spec in RUNS.items()}}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
