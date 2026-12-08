"""S2 - Ablation online Dynamic Sampling: GRPO + DS (results/abl_online_sampling) so với GRPO
(results/own, grpo), cùng seed 22 và cùng train_grpo.jsonl. Kèm DAPO đầy đủ để tham chiếu.

Đếm từ manifest train.<variant>.dynamic_sampling (một sự kiện cho mỗi lần sinh rollout):
  kept     nhóm có tín hiệu được giữ
  filled   nhóm zero-std được bù vào cho đủ batch
  dropped  nhóm đã sinh nhưng không dùng = groups_generated - kept - filled

Chạy: python -m submission.stretch.s2_ablation  -> ghi submission/stretch/s2_ablation.json
"""

import json
import math
from collections import Counter
from pathlib import Path

RUNS = {
    "grpo_baseline": ("results/own/manifest.json", "grpo"),
    "grpo_plus_online_sampling": ("results/abl_online_sampling/manifest.json", "grpo"),
    "dapo_full": ("results/own/manifest.json", "dapo"),
}
LOG_KEYS = ("reward", "correctness", "frac_reward_zero_std", "entropy", "completions/mean_length")
OUT = Path("submission/stretch/s2_ablation.json")


def ds_counts(events):
    if not events:
        return None
    kept = sum(len(e["kept"]) for e in events)
    filled = sum(len(e["filled"]) for e in events)
    generated = sum(e["groups_generated"] for e in events)
    return {
        "events": len(events),
        "groups_needed": sum(e["need"] for e in events),
        "groups_generated": generated,
        "kept": kept,
        "filled": filled,
        "dropped": generated - kept - filled,
        "events_with_fill": sum(1 for e in events if e["filled"]),
        "rounds_histogram": dict(sorted(Counter(e["rounds"] for e in events).items())),
        "mean_signal_rate": math.fsum(e["signal_rate"] for e in events) / len(events),
    }


def summarize(manifest_path, variant):
    train = json.loads(Path(manifest_path).read_text(encoding="utf-8"))["train"][variant]
    return {
        "seed": train["seed"], "data_sha256": train["data_sha256"],
        "generations": train["generations"], "wall_seconds": round(train["wall_seconds"], 1),
        "dynamic_sampling": ds_counts(train["dynamic_sampling"]),
        "log_first5": {k: train["first5"].get(k) for k in LOG_KEYS},
        "log_last5": {k: train["last5"].get(k) for k in LOG_KEYS},
    }


def main():
    result = {name: summarize(*spec) for name, spec in RUNS.items()}
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
