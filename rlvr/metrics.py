"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def _nonempty_str(value) -> bool:
    return isinstance(value, str) and bool(value)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k phải là int (không nhận bool).")
    if not 1 <= k <= n or not 0 <= c <= n:
        raise ValueError(f"Cần 1 <= k <= n và 0 <= c <= n: n={n}, c={c}, k={k}")
    if n - c < k:
        return 1.0  # không thể rút đủ k mẫu sai
    # Tỷ số hai tổ hợp là số nguyên lớn; chia trực tiếp cho kết quả float chính xác.
    return float(1 - math.comb(n - c, k) / math.comb(n, k))


def _nearest_rank(sorted_values: list[float], p: float) -> float:
    return sorted_values[math.ceil(p * len(sorted_values)) - 1]


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not all(isinstance(d, dict) for d in (a, b, families)):
        raise ValueError("a, b, families phải là dict.")
    ids = set(a)
    if not ids or set(b) != ids or set(families) != ids:
        raise ValueError("a, b, families phải có cùng tập ID và không rỗng.")
    if not all(_nonempty_str(i) for i in ids):
        raise ValueError("ID phải là str khác rỗng.")
    if not all(_is_real(a[i]) and _is_real(b[i]) for i in ids):
        raise ValueError("a và b chỉ chứa số hữu hạn (không nhận bool).")
    if not all(_nonempty_str(families[i]) for i in ids):
        raise ValueError("Tên họ phải là str khác rỗng.")
    if not _is_int(iters) or iters < 1:
        raise ValueError(f"iters phải là int dương: {iters!r}")
    if not _is_int(seed):
        raise ValueError(f"seed phải là int: {seed!r}")

    delta = {i: a[i] - b[i] for i in ids}
    # Gom delta theo họ; họ và ID đều sắp tăng để kết quả không phụ thuộc thứ tự dict.
    strata: dict[str, list[float]] = {}
    for i in sorted(ids):
        strata.setdefault(families[i], []).append(delta[i])
    groups = [strata[family] for family in sorted(strata)]
    total = len(ids)

    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        drawn = []
        for values in groups:
            m = len(values)
            drawn.extend(values[rng.randrange(m)] for _ in range(m))
        means.append(math.fsum(drawn) / total)
    means.sort()
    point = math.fsum(delta.values()) / total
    return point, _nearest_rank(means, 0.025), _nearest_rank(means, 0.975)


_ROW_FIELDS = {
    "checkpoint": _nonempty_str, "family": _nonempty_str, "id": _nonempty_str,
    "sample_idx": lambda v: _is_int(v) and v >= 0,
    "greedy": lambda v: isinstance(v, bool),
    "formatted": lambda v: isinstance(v, bool),
    "truncated": lambda v: isinstance(v, bool),
    "correct": lambda v: _is_int(v) and v in (0, 1),
    "length": lambda v: _is_int(v) and v >= 0,
}


def _mean(values) -> float:
    values = list(values)
    return math.fsum(values) / len(values)


def _block(rows: list[dict], k_list: tuple[int, ...]) -> dict:
    """Các chỉ số của một nhóm dòng (một checkpoint hoặc một họ trong checkpoint)."""
    by_id: dict[str, list[dict]] = {}
    for row in rows:
        by_id.setdefault(row["id"], []).append(row)
    out = {}
    for k in k_list:
        per_id = []
        for task_id in sorted(by_id):
            sampled = [r for r in by_id[task_id] if not r["greedy"]]
            per_id.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
        out[f"pass_at_{k}"] = _mean(per_id)
    out["greedy_accuracy"] = _mean(r["correct"] for r in rows if r["greedy"])
    out["format_rate"] = _mean(float(r["formatted"]) for r in rows)
    out["truncation_rate"] = _mean(float(r["truncated"]) for r in rows)
    out["mean_length"] = _mean(r["length"] for r in rows)
    return out


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows phải là list.")
    try:
        k_values = tuple(k_list)
    except TypeError:
        raise ValueError("k_list phải là dãy int dương.") from None
    if (not k_values or not all(_is_int(k) and k > 0 for k in k_values)
            or len(set(k_values)) != len(k_values)):
        raise ValueError(f"k_list phải là dãy int dương không trùng: {k_list!r}")
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Mỗi dòng phải là dict.")
        for field, ok in _ROW_FIELDS.items():
            if field not in row or not ok(row[field]):
                raise ValueError(f"Trường {field} thiếu hoặc sai kiểu: {row.get(field)!r}")
    if not rows:
        return {}

    # Kiểm tra từng cặp (checkpoint, id): một họ, đúng một greedy, đủ mẫu thường, không trùng idx.
    pairs: dict[tuple[str, str], list[dict]] = {}
    for row in rows:
        pairs.setdefault((row["checkpoint"], row["id"]), []).append(row)
    for (checkpoint, task_id), group in pairs.items():
        if len({r["family"] for r in group}) != 1:
            raise ValueError(f"{checkpoint}/{task_id} thuộc nhiều họ.")
        indices = [r["sample_idx"] for r in group]
        if len(set(indices)) != len(indices):
            raise ValueError(f"{checkpoint}/{task_id} trùng sample_idx.")
        greedy = sum(r["greedy"] for r in group)
        sampled = len(group) - greedy
        if greedy != 1:
            raise ValueError(f"{checkpoint}/{task_id} phải có đúng một mẫu greedy.")
        if sampled < 1 or max(k_values) > sampled:
            raise ValueError(f"{checkpoint}/{task_id} có {sampled} mẫu thường, không đủ cho k_list.")

    by_checkpoint: dict[str, list[dict]] = {}
    for row in rows:
        by_checkpoint.setdefault(row["checkpoint"], []).append(row)
    result = {}
    for checkpoint in sorted(by_checkpoint):
        group = by_checkpoint[checkpoint]
        summary = _block(group, k_values)
        families: dict[str, list[dict]] = {}
        for row in group:
            families.setdefault(row["family"], []).append(row)
        summary["by_family"] = {family: _block(families[family], k_values)
                                for family in sorted(families)}
        result[checkpoint] = summary
    return result
