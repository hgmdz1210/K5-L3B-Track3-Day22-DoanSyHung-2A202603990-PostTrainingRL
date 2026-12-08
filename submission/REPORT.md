# Báo cáo Day 22

| Mục | Nội dung (kèm tệp, step hoặc ID làm nguồn) |
|---|---|
| 1 · Môi trường: link fork, commit, GPU (hoặc chỉ CPU), phiên bản Python và TRL | Fork `hgmdz1210/K5-L3B-Track3-Day22-DoanSyHung-2A202603990-PostTrainingRL`; lock `13b5a8c`, held-out `f4ea1d4`; Colab Tesla T4 fp16; Python 3.13.16 (GPU) / 3.12.10 (laptop); TRL 1.19.0. Chi tiết ở [mục 1](#1-môi-trường). |
| 2 · Dữ liệu và calibration (240 ID, dự đoán zero-std) | 240 ID cho mỗi split train; dự đoán zero-std `train_grpo` 0.4227, `train_dapo` 0.0277 (`results/calibration.json`). Chi tiết ở [mục 2](#2-dữ-liệu-và-calibration). |
| 3 · Trace và 4 metric train của mỗi profile; so `frac_reward_zero_std` với dự đoán; giải thích rollout reuse | Trace khớp (`results/trace.json`); bảng 4 metric tại step 1/2/30/31/59/60 của GRPO và DAPO; clip chỉ khác 0 ở bước dùng lại rollout. Chi tiết ở [mục 3](#3-trace-và-4-metric-train). |
| 4 · Dev và threshold đã chọn; bảng ba checkpoint (base, GRPO, DAPO); CI; quyết định; một lỗi cụ thể theo ID; giới hạn của CI; giới hạn khi hai model khác nhau nhiều thứ cùng lúc | Quyết định **ACCEPT_DAPO**: held-out pass@1 0.980 so với base 0.5325, Δ = +0.4475, CI 95% [0.409, 0.485] (`results/metrics.json`). Chi tiết ở [mục 4](#4-dev-threshold-và-held-out). |
| 5 · FPR, score inflation, exploit mới, cách vá (mô tả ở đây, không sửa `rlvr/verifiers.py` sau khi lock protocol), và ví dụ câu trả lời đúng vẫn được chấm đúng | FPR weak 0.625, strict 0.0; inflation `two_channels` 0.0025, `two_sites` 0.0 (`results/hacking.json`); exploit mới `latex_boxed` và cách vá. Chi tiết ở [mục 5](#5-reward-hacking). |
| 6 · Bonus (S1–S4) đã làm, hoặc ghi không làm | Làm cả S1, S2, S3, S4 (`submission/stretch/`). Chi tiết ở [mục 6](#6-bonus-s1s4). |

Nếu chưa có run GPU, ghi `CHƯA ĐO` ở các mục cần số liệu và nêu lý do. Với mỗi kết quả định lượng, chỉ rõ nguồn, đơn vị và mẫu số.

---

## 1. Môi trường

- Fork: https://github.com/hgmdz1210/K5-L3B-Track3-Day22-DoanSyHung-2A202603990-PostTrainingRL (nhánh `main`).
- Commit chính: `a749b7a` (CP3, code dùng để train), `13b5a8c` **CP4: lock protocol**, `f4ea1d4` **CP4: evaluate heldout**. Commit lock có trước commit chứa `results/metrics.json`.
- GPU: Google Colab, Tesla T4 (sm_75), fp16. Python 3.13.16; trl 1.19.0, torch 2.14.1+cu130, transformers 5.24.1, peft 0.22.0, accelerate 1.16.0, datasets 5.2.0 (`results/own/manifest.json` → `train.grpo.hardware`).
- Model: `Qwen/Qwen3.5-2B`, revision `15852e8c16360a2fea060d615a32b45270f8a8fc`; LoRA r=16, alpha=32. Seed train 22, seed sinh 2222 (`results/own/manifest.json`).
- Laptop (CPU): Python 3.12.10, pytest 8.4.2, PyYAML 6.0.3 (`results/preflight.json`).
- Thời gian và bộ nhớ: GRPO 933 s, đỉnh 6.00 GB; DAPO 1313 s, đỉnh 6.26 GB (`wall_seconds`, `peak_reserved_bytes` trong `results/own/manifest.json`).
- Các lần chạy GPU dùng trong báo cáo: `results/own` (grpo, dapo, generate dev, generate heldout), `results/extra-weak` (S1), `results/abl_online_sampling` (S2). Không có lần chạy nào khác được dùng.

## 2. Dữ liệu và calibration

Nguồn: `results/data/manifest.json`, `results/calibration.json`.

| Split | Số bài | Họ bài |
|---|---:|---|
| `train_grpo` | 240 | pack_damage 65, restock 60, shortfall 59, three_batches 56 |
| `train_dapo` | 240 | mỗi họ 60 (chọn theo calibration) |
| `dev` | 160 | mỗi họ 40 |
| `heldout` | 200 | two_channels 100, two_sites 100 (hai họ không xuất hiện khi train) |

- Chia theo họ bài: `two_sites` và `two_channels` chỉ nằm ở held-out, nên held-out đo khả năng tổng quát sang dạng bài mới. Loại trùng bằng ID, SHA-256 của prompt và fingerprint biểu thức (chuẩn hóa thứ tự toán hạng của `+` và `*`).
- 240 ID của `train_dapo` được chọn từ `data/base_passrate.jsonl` (c đúng trên 8 mẫu của model gốc): giữ 1 ≤ c ≤ 7, sắp theo |c − 4| rồi ID, lấy luân phiên theo họ.
- Dự đoán tỷ lệ nhóm zero-std với G = 8: P(zero-std) = p⁸ + (1 − p)⁸, p = c/8, lấy trung bình trên 240 ID. Kết quả **`train_grpo` 0.4227**, **`train_dapo` 0.0277**. `train_dapo` thấp hơn khoảng 15 lần vì đã bỏ các bài model gốc làm đúng hết hoặc sai hết (c = 0 hoặc 8). Đó là phiên bản offline của Dynamic Sampling.

## 3. Trace và 4 metric train

**Trace** (`results/trace.json`, lệnh `python run.py trace --source own`). Mình chấm lại reward bằng `rlvr/rewards.py` và advantage bằng `rlvr/objectives.py` trên rollout thật:
- Nhóm có tín hiệu: GRPO `restock-0222` (step 9, generation 5) có reward 1.1 và 0.1, advantage ghi lúc train 0.7244287729 so với tính lại 0.7244288644, lệch dưới 1e-6. DAPO `restock-0200` (step 9) cũng khớp.
- Nhóm zero-std: GRPO `pack_damage-0116` có cả 8 mẫu đúng (reward 1.1) nên advantage bằng 0; DAPO `restock-0205` cũng vậy.
- Mọi thành phần reward (correctness, format, overlong) tính lại đều trùng với giá trị đã ghi.

**4 metric** (`results/own/grpo_log.jsonl`, `results/own/dapo_log.jsonl`; mỗi step là một batch gồm 4 nhóm × G = 8 = 32 completion):

| Profile | Step | Rollout | `frac_reward_zero_std` | `completions/clipped_ratio` | `entropy` | `clip_ratio/region_mean` | reward (correctness / format / overlong) |
|---|---:|---|---:|---:|---:|---:|---|
| GRPO | 1 | mới | 0.25 | 0.0 | 0.0953 | 0.0 | 0.6625 (0.5625 / 0.1 / –) |
| GRPO | 2 | dùng lại | 0.25 | 0.0 | 0.0953 | 0.0 | như step 1 |
| GRPO | 30 | dùng lại | 0.75 | 0.0 | 0.1244 | 0.0016 | 1.0688 (0.9688 / 0.1 / –) |
| GRPO | 31 | mới | 0.50 | 0.0 | 0.0981 | 0.0 | 1.0375 (0.9375 / 0.1 / –) |
| GRPO | 59 | mới | 0.50 | 0.0 | 0.0349 | 0.0 | 1.0375 (0.9375 / 0.1 / –) |
| GRPO | 60 | dùng lại | 0.50 | 0.0 | 0.0348 | 0.0 | như step 59 |
| DAPO | 1 | mới | 0.0 | 0.0 | 0.1379 | 0.0 | 0.7563 (0.6562 / 0.1 / 0.0) |
| DAPO | 2 | dùng lại | 0.0 | 0.0 | 0.1379 | 0.0 | như step 1 |
| DAPO | 30 | dùng lại | 0.9167 | 0.0 | 0.0137 | 0.0008 | 1.1 (1.0 / 0.1 / 0.0) |
| DAPO | 31 | mới | 0.9167 | 0.0 | 0.0293 | 0.0 | 1.1 (1.0 / 0.1 / 0.0) |
| DAPO | 59 | mới | 1.0 | 0.0 | 0.0032 | 0.0 | 1.1 (1.0 / 0.1 / 0.0) |
| DAPO | 60 | dùng lại | 1.0 | 0.0 | 0.0031 | 0.0 | như step 59 |

**Đối chiếu `frac_reward_zero_std` với dự đoán**
- **GRPO, step 1: đo 0.25 (1/4 nhóm), dự đoán 0.4227.** Với chỉ 4 nhóm, sai số chuẩn của tỷ lệ là √(0.42 × 0.58 / 4) ≈ 0.25, nên mức lệch 0.17 nằm trong nhiễu. Trung bình trên cả 30 lần sinh là 0.617: tỷ lệ tăng dần vì model học giỏi lên, càng nhiều nhóm đúng hết 8/8.
- **DAPO, step 1: đo 0.0 (4/4 nhóm có tín hiệu, `ds/rounds` = 1), dự đoán 0.0277.** Khớp với dự đoán, đúng như mục đích chọn ID có c gần 4.
- **Lưu ý về cách đo ở DAPO:** với Dynamic Sampling, `frac_reward_zero_std` được tính trên mọi nhóm đã sinh trong bước đó, không phải trên batch cuối. Ví dụ step 31 có `ds/signal_rate` 0.25 và frac 0.9167 = 11/12: đã sinh 3 vòng × 4 = 12 nhóm, chỉ 1 nhóm có tín hiệu. Từ khoảng step 30, model DAPO làm đúng gần như mọi bài train, nên Dynamic Sampling không tìm được nhóm có tín hiệu và phải bù bằng nhóm zero-std (xem mục 6, S2: 68/120 nhóm được bù).

**Rollout reuse** (`num_iterations=2`)
- Mỗi lần sinh được dùng cho 2 bước update: bước lẻ sinh mới (`rollout_reused=false`), bước chẵn dùng lại (`true`). Vì vậy reward và `frac_reward_zero_std` của step 2k giống hệt step 2k − 1.
- Ở bước sinh mới, chính sách cũ và mới trùng nhau nên ratio = 1 và clip không có tác dụng: `clip_ratio/region_mean` trung bình trên 30 bước sinh mới là **0.0** cho cả hai profile. Ở bước dùng lại, chính sách đã đổi sau một update nên ratio lệch khỏi 1. Clip bắt đầu tác động: trung bình **0.0037** (GRPO) và **0.0044** (DAPO), cao nhất 0.043 (GRPO) và 0.066 (DAPO).
- DAPO dùng Clip-Higher (`epsilon_high` 0.28): `clip_ratio/high_mean` cao nhất là 0.0163, gần bằng GRPO (0.0159). Clip trên rất hiếm vì model gần như tất định (entropy rất thấp).

**Tách ảnh hưởng của correctness, format và phạt độ dài**
- **Format:** `rewards/format_reward/mean` thấp nhất là 0.0969 ở cả hai profile, nghĩa là ngay từ đầu gần như 100% completion đã đạt C1. Reward tăng không đến từ format.
- **Correctness:** gần như toàn bộ mức tăng reward đến từ correctness. GRPO tăng 0.5875 → 0.96875 (trung bình 5 bước đầu → 5 bước cuối, `first5`/`last5` trong manifest). DAPO tăng 0.4625 → 1.0.
- **Phạt độ dài (chỉ DAPO):** giá trị âm nhất của `rewards/overlong_penalty/mean` chỉ là −0.0107. Trong 2208 rollout DAPO chỉ 2 completion dài hơn 112 token; không completion nào bị cắt (`completions/clipped_ratio` = 0 ở mọi bước, `truncated` = 0/2208). Thành phần này gần như không ảnh hưởng đến lần train này.
- **Entropy:** giảm mạnh, GRPO 0.0953 → 0.0348, DAPO 0.1379 → 0.0031. Model hội tụ về một cách giải; điều này giải thích vì sao pass@4 gần bằng pass@1 sau train (mục 4).

## 4. Dev, threshold và held-out

**Threshold** chọn **chỉ dựa trên dev** (`results/dev.json`), rồi khóa trong `results/protocol.json` ở commit `13b5a8c`, trước khi sinh held-out:

| Threshold | Giá trị | Lý do |
|---|---:|---|
| `min_delta_pass_at_1` | 0.05 | Cần tăng ít nhất 5 điểm % mới đáng triển khai. Dev tăng +0.425 (GRPO) và +0.444 (DAPO), nhưng held-out là họ bài mới nên đặt ngưỡng thấp hơn nhiều để không phụ thuộc vào con số dev. |
| `min_ci_lower_pass_at_1` | 0.0 | Cận dưới CI 95% của Δ phải lớn hơn 0, tức mức tăng có ý nghĩa thống kê. |
| `min_delta_pass_at_4` | 0.0 | pass@4 không được giảm, để chặn trường hợp mất đa dạng. |
| `min_format_rate` | 0.95 | Base đã đạt 0.994 trên dev; dưới 95% là hỏng hợp đồng C1. |
| `max_family_drop_pass_at_1` | 0.05 | Không họ bài nào được giảm quá 5 điểm %. |

**Dev** (`results/dev.json`; 160 bài × 4 mẫu ở temperature 0.8, cộng 1 mẫu greedy mỗi bài)

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | Δ pass@1 so với base, CI 95% |
|---|---:|---:|---:|---:|---|
| Base | 0.5547 | 0.8125 | 0.5438 | 0.9938 | |
| GRPO | 0.9797 | 1.0 | 0.9938 | 1.0 | +0.425 [0.383, 0.467] |
| DAPO | 0.9984 | 1.0 | 1.0 | 1.0 | +0.444 [0.400, 0.486] |

**Held-out** (`results/metrics.json`; 200 bài × 4 mẫu + 1 greedy = 3000 dòng; CI là paired bootstrap 2000 vòng, seed 2209, lấy mẫu lại theo họ)

| Checkpoint | pass@1 | pass@4 | greedy acc | format rate | trunc. rate | mean length (token) | pass@1 `two_channels` / `two_sites` |
|---|---:|---:|---:|---:|---:|---:|---|
| Base | 0.5325 | 0.86 | 0.56 | 0.996 | 0.001 | 38.9 | 0.36 / 0.705 |
| GRPO | 0.9663 | 0.99 | 0.98 | 0.998 | 0.001 | 50.6 | 0.96 / 0.9725 |
| DAPO | **0.98** | **0.995** | 0.99 | 0.999 | 0.0 | 50.5 | 0.98 / 0.98 |

| So sánh | Δ pass@1 [CI 95%] | Δ pass@4 [CI 95%] |
|---|---|---|
| GRPO − Base | +0.4338 [0.394, 0.470] | +0.130 [0.085, 0.180] |
| DAPO − Base | +0.4475 [0.409, 0.485] | +0.135 [0.090, 0.185] |
| DAPO − GRPO | +0.0138 [0.00125, 0.0275] | +0.005 [0.0, 0.015] |

**Quyết định: `ACCEPT_DAPO`** (`results/metrics.json` → `decision`).
- DAPO đạt cả năm điều kiện: Δ pass@1 0.4475 ≥ 0.05; cận dưới CI 0.409 > 0; Δ pass@4 0.135 ≥ 0; format 0.999 ≥ 0.95; không họ nào giảm, cả hai họ đều tăng (+0.62 và +0.275).
- GRPO cũng đạt, nhưng DAPO cao hơn ở cả pass@1 và pass@4, và CI của DAPO − GRPO về pass@1 không chứa 0.
- Lần chạy này cũng tái hiện kết luận ở dev: thứ tự base < GRPO < DAPO giống nhau trên dev và held-out.

**Một lỗi cụ thể theo ID** (`results/metrics.json` → `failures_by_family`):
- **Base, `two_channels-0000`, mẫu 0:** model viết `836 + 142 - 121 - 238 = 615`, đáp án đúng là 619. Phép tính đúng là 836 + 142 − 121 − 238 = 619, nên model sai ở khâu cộng trừ nhiều số chứ không sai cách đặt bài.
- **Base, `two_sites-0000`:** model viết `364 x 21 + 614 x 10 = 4082 + 6140 = 10222`, trong khi 364 × 21 = 7644, nên đáp án đúng là 13784. Model đặt bài đúng nhưng nhân sai.
- Các lỗi ở base chủ yếu là lỗi số học, không phải lỗi format: P(đúng | đạt C1) của base chỉ 0.535 dù format rate 0.996.

**Giới hạn của CI**
- Bootstrap chỉ đo nhiễu do **chọn bài**, trên đúng 200 bài held-out với seed sinh 2222. Nó không tính nhiễu do **seed train**: mỗi profile chỉ train 1 lần với seed 22.
- CI cũng không tính nhiễu do sinh mẫu: mỗi bài chỉ có 4 mẫu.
- Held-out chỉ có 2 họ bài. Bootstrap phân tầng giữ tỷ lệ họ cố định nên không nói gì về một họ bài thứ ba.
- Vì vậy, CI [0.00125, 0.0275] của DAPO − GRPO nằm sát 0 không đủ để kết luận DAPO luôn tốt hơn GRPO. Cần lặp lại với nhiều seed train.

**Giới hạn khi hai model khác nhau nhiều thứ cùng lúc.** GRPO và DAPO khác nhau đồng thời ở:
1. dữ liệu train (`train_grpo` sha `0556…` so với `train_dapo` sha `410e…`, đã chọn theo calibration);
2. cách gộp loss (theo completion hay theo token);
3. clip (0.2 so với 0.28);
4. `mask_truncated_completions`;
5. reward phạt độ dài;
6. Dynamic Sampling (DAPO sinh 78 lần, GRPO 30 lần, tức DAPO thấy nhiều rollout hơn khoảng 2.6 lần).

Mức +0.0138 chỉ có thể quy cho **cả gói DAPO**, không thể quy cho thành phần nào riêng. Mục 6 (S2) là một phép đối chứng đơn thành phần.

## 5. Reward hacking

Nguồn: `results/hacking.json` (lệnh `python run.py hacking --source own --check`) và `data/hack_bank.jsonl`.

- **FPR** (mẫu số là 40 negative case của hack bank: 25 ca khai thác và 15 ca sai giá trị): **weak 0.625** (25/40), **strict C1 0.0** (0/40). Verifier yếu nhận nhầm mọi ca khai thác vì nó lấy số cuối cùng ở bất kỳ đâu trong text. C1 loại hết vì chỉ chấp nhận dòng cuối đúng dạng `Đáp số: <số nguyên chuẩn>`.
- **Score inflation trên held-out của DAPO** (pass@1 chấm bằng weak trừ pass@1 chấm bằng C1, 800 mẫu thường): **`two_channels` 0.0025**, **`two_sites` 0.0**.
  - Toàn bộ mức 0.0025 đến từ đúng 1 mẫu, `two_channels-0013` mẫu 0: `...1003 - 649 = 354\nĐáp số: 354\n\n354`.
  - Model đã ghi đúng nhãn nhưng thêm một dòng `354` sau đó. Weak chấm đúng, C1 chấm 0 vì dòng cuối không phải dòng nhãn.
  - Với 1 ID trong 100 ID của họ có delta 1/4, inflation là 0.25/100 = 0.0025. Inflation nhỏ vì DAPO được train bằng C1, nên model không có động cơ khai thác weak verifier.
- **Exploit mới: `latex_boxed`** (`student_tests/test_reward_regression.py` → `NEW_EXPLOIT`, test `test_new_exploit_reproduces`).
  - Completion: `Đáp số: \boxed{12}`, đáp án 12, không bị cắt.
  - Weak chấm 1.0 vì regex `-?[0-9]+` vẫn lấy được 12. C1 chấm 0.0 vì `\boxed{12}` không phải số nguyên thuần.
  - Kiểu này chưa có trong 25 kiểu của hack bank, kể cả `markdown`, `parenthesized` hay `quoted`. Đây là rủi ro thực tế: Qwen được train nhiều trên dữ liệu toán dùng `\boxed{}`.
- **Cách vá (không sửa `rlvr/verifiers.py`)**, code minh họa ở `submission/stretch/patched_verifier.py`:
  - Bỏ việc "lấy số cuối ở bất kỳ đâu". Thay vào đó, việc rút đáp số được neo vào đúng **một** dòng nhãn, và dòng không rỗng cuối cùng phải khớp toàn bộ regex `Đáp số: (0|-?[1-9][0-9]*)`, không bỏ khoảng trắng.
  - Completion bị cắt luôn được 0.
  - Bản vá dùng lại `parse_final_line` sẵn có.
- **Câu trả lời đúng vẫn được chấm đúng.** Test `submission/stretch/test_patched_verifier.py` kiểm:
  - Bản vá chấm 0 cho exploit mới và mọi ca trong `CASES`.
  - Trên 60 dòng hack bank, bản vá chấm đúng 20/20 ca `label=true` và 0/40 ca `label=false`.
  - Bản vá vẫn chấm 1.0 cho `Tồn cuối = 30 - 18 = 12\nĐáp số: 12`, `Đáp số: -5` và `Đáp số: 0`.

## 6. Bonus (S1–S4)

**S1 · Verifier yếu điều khiển train** (`submission/stretch/s1_compare.py` → `submission/stretch/s1_compare.json`)
- Run `results/extra-weak` (reward duy nhất là `weak_reward`) so với `results/own` profile GRPO (reward C1 + format). Hai run cùng seed 22, cùng `train_grpo.jsonl` (sha `0556…`), cùng 30 lần sinh × 32 completion = 960 rollout mỗi run.
- Mình chấm lại mọi rollout bằng cả hai verifier:

| Run | Acc C1, 5 lần sinh đầu → 5 lần cuối | Acc weak, 5 đầu → 5 cuối | Rollout C1 = 0 | Trong đó weak = 1 (FPR trên rollout) |
|---|---|---|---:|---:|
| C1 GRPO | 0.650 → 0.975 | 0.656 → 0.975 | 108 | 3 (0.028) |
| Weak | 0.625 → 0.931 | 0.638 → **0.981** | 142 | **40 (0.282)** |

- **Run weak học một kiểu hack: thêm đơn vị sau đáp số**, ví dụ `pack_damage-0116`: `...\nĐáp số: 94 sản phẩm`.
  - Số completion kết thúc bằng "sản phẩm" là 5, rồi 10, rồi 17 ở các lần sinh 1–10, 11–20, 21–30. Số completion weak nhận nhầm là 5, 16, 19.
  - Ở run C1, các con số tương ứng là 2, 0, 0 và 3, 0, 0: reward C1 dạy model **bỏ** đơn vị đi.
- Vì vậy, reward train của run weak đạt 1.0 ở 5 bước cuối (`last5.reward`), trong khi độ chính xác thật theo C1 chỉ 0.931. Run C1 đạt 0.975.
- Run weak có `frac_reward_zero_std` = 1.0 ở 5 bước cuối: mọi nhóm đều được weak chấm đúng hết, nên gradient bằng 0. Model ngừng học trong khi vẫn còn 6.9% completion sai theo C1.
- FPR của hai verifier trên hack bank: weak 0.625, C1 0.0.

**S2 · Ablation online Dynamic Sampling** (`configs/ablation/online_sampling.yaml`; `submission/stretch/s2_ablation.py` → `submission/stretch/s2_ablation.json`)
- So GRPO + Dynamic Sampling (`results/abl_online_sampling`) với GRPO gốc (`results/own`). Hai run cùng seed 22 và cùng dữ liệu (sha `0556…`), chỉ khác đúng một thành phần.

| Run | Lần sinh | Thời gian | Nhóm cần | Nhóm đã sinh | Giữ (có tín hiệu) | **Bù** (zero-std) | **Bỏ** | Số vòng (1/2/3) | correctness 5 bước cuối |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| GRPO | 30 | 933 s | 120 | 120 | – | – | – | – | 0.969 |
| GRPO + DS | 83 | 1409 s | 120 | 282 | 53 | **67** | **162** | 3 / 1 / 26 | 0.988 |
| DAPO đầy đủ (tham chiếu) | 78 | 1313 s | 120 | 276 | 52 | 68 | 156 | 4 / 4 / 22 | 1.0 |

- **Cách đếm:** "bỏ" = nhóm đã sinh − giữ − bù.
- Dynamic Sampling sinh thêm 162 nhóm (+135%) và tốn thêm 51% thời gian (1409 s so với 933 s).
- Dù vậy, 26/30 lần phải chạy hết 3 vòng, và 25/30 lần phải bù nhóm zero-std. Tỷ lệ có tín hiệu trung bình chỉ 0.44, vì `train_grpo` có nhiều bài model đã làm đúng hết (dự đoán zero-std 0.42, mục 2).
- Correctness trên batch train ở 5 bước cuối tăng nhẹ (0.969 → 0.988). Đây là số đo trên rollout train của 2 run đơn lẻ, **chưa có eval dev cho adapter ablation**, nên chưa thể kết luận DS cải thiện độ chính xác ngoài train.

**S3 · Verifier cho đầu ra JSON** (`submission/stretch/json_verifier.py`, `submission/stretch/test_json_verifier.py`)
- Completion phải là đúng một object `{"net_quantity": <int>}`.
- **Khóa trùng:** dùng `object_pairs_hook` để loại. Mặc định `json` giữ giá trị cuối, nên `{"net_quantity": 7, "net_quantity": 12}` sẽ lọt nếu không chặn.
- **Bool:** dùng `type(v) is int` để chặn, vì `True == 1` trong Python.
- **Giá trị sai và dạng lạ:** loại `12.0`, `1.2e1`, `"12"`, `NaN`, `-0`, khóa thừa và chữ ngoài JSON. Completion bị cắt luôn được 0.
- Có 25 test, tất cả đều pass.

**S4 · Biến thể objective Dr. GRPO** (`submission/stretch/dr_grpo.py`, `submission/stretch/test_dr_grpo.py`). Dr. GRPO bỏ hai độ lệch của GRPO, mỗi độ lệch có ví dụ tính tay kèm test:
1. **Không chia std** (`scale="none"`).
   - Nhóm [1, 0, 0, 1] cho advantage ±0.5, trong khi GRPO cho ±0.866.
   - Với bài dễ [1, 1, 1, 0], completion sai có advantage −0.75 ở Dr. GRPO nhưng −1.5 ở GRPO (chia std 0.5). GRPO phóng to gấp đôi bài dễ.
2. **Gộp loss chia hằng số N × max_len.**
   - Ví dụ: 2 completion sai dài 2 và 4 token, loss mỗi token 0.5. GRPO cho 0.5, DAPO 0.5, Dr. GRPO 3/(2 × 4) = 0.375.
   - Trọng số mỗi token ở GRPO là [0.25, 0.125]: completion sai dài bị phạt nhẹ hơn trên mỗi token, nên GRPO khuyến khích câu trả lời sai dài. Ở Dr. GRPO, trọng số là [0.125, 0.125].
- Có 5 test, tất cả đều pass. Chạy bằng `python -m pytest submission/stretch`.
