# Phản tư (reflection) Day 22

| Câu hỏi | Trả lời |
|---|---|
| 1 · Với p̂ = 0,95 và G = 8, xác suất một nhóm là zero-std bằng bao nhiêu, và gradient của nhóm đó bằng bao nhiêu khi beta = 0 (không có KL penalty)? So với `frac_reward_zero_std` khi có log từ run GPU. | Xem [câu 1](#câu-1). |
| 2 · Điểm tăng chủ yếu nhờ đúng format hay nhờ tính đúng hơn? Tính accuracy chỉ trên các completion đạt format C1, tức P(đúng \| đạt C1), và trích kết quả nếu có run GPU. | Xem [câu 2](#câu-2). |
| 3 · Vì sao xếp hạng checkpoint theo pass@1 và theo pass@4 có thể khác nhau? Liên hệ entropy và bảng checkpoint khi có run GPU. | Xem [câu 3](#câu-3). |
| 4 · CI 95% DAPO − GRPO chứa 0 hay không khi có run? Xấp xỉ sai số chuẩn (standard error) với 200 bài và nêu giả định để ước lượng cỡ mẫu cho 3 điểm phần trăm. | Xem [câu 4](#câu-4). |
| 5 · Dữ liệu, loss, clip, mask và reward cùng đổi. Có thể kết luận đến đâu và phép đối chứng kế tiếp trên dev là gì? | Xem [câu 5](#câu-5). |
| 6 · Nếu dùng verifier yếu để chấm reward khi train, metric nào báo động? Vì sao reward train tăng chưa đủ để kết luận? | Xem [câu 6](#câu-6). |
| 7 · Với tác vụ thực tế nào nên chọn RLVR, SFT hoặc DPO? Nêu tín hiệu có thể thu, theo slide 92 bài giảng Day 22. | Xem [câu 7](#câu-7). |
| Khai báo AI · Công cụ, phần việc đã dùng, cách kiểm lại hoặc ghi không dùng | Có dùng Claude Code. Xem [khai báo AI](#khai-báo-ai). |

---

## Câu 1

**Lý thuyết**
- P(zero-std) = p⁸ + (1 − p)⁸ = 0.95⁸ + 0.05⁸ ≈ 0.6634 + 3.9·10⁻¹¹ ≈ **0.663**. Nghĩa là khoảng 2/3 số nhóm của một bài model đã làm đúng 95% sẽ không mang tín hiệu.
- Trong nhóm zero-std, mọi reward bằng nhau nên advantage A_i = r_i − mean = 0 với mọi i. Với beta = 0 thì không có số hạng KL, nên loss bằng 0 và **gradient của nhóm bằng 0**. Nhóm vẫn tốn thời gian sinh nhưng không dạy được gì.
- Ngoài ra, nếu gộp loss kiểu DAPO (theo token) thì nhóm này vẫn được đếm vào mẫu số, làm loãng gradient của các nhóm có tín hiệu.

**Đối chiếu với run** (`results/own/grpo_log.jsonl`)
- GRPO: `frac_reward_zero_std` ở step 1 là 0.25, so với dự đoán 0.4227 cho `train_grpo` trong `results/calibration.json`. Mức lệch nằm trong nhiễu vì một batch chỉ có 4 nhóm.
- Khi model giỏi lên (correctness ở 5 bước cuối là 0.969), tỷ lệ tăng lên 0.75 (trung bình 5 bước cuối) và trung bình 0.617 trên 30 lần sinh, gần với mức 0.663 của p = 0.95.
- DAPO: dự đoán 0.0277, đo được 0.0 ở step 1. Đến cuối train, DAPO lên 1.0 (step 59/60) vì model đúng gần như 100% bài train và Dynamic Sampling không còn nhóm có tín hiệu để giữ.

## Câu 2

Điểm tăng **gần như hoàn toàn nhờ tính đúng hơn, không nhờ format**. Nguồn là `results/own/heldout.jsonl` và `results/own/dev.jsonl`, chấm lại bằng `verify_final_line` trên các mẫu thường.

| Split | Checkpoint | Đạt C1 / tổng mẫu | Format rate | P(đúng \| đạt C1) |
|---|---|---:|---:|---:|
| held-out | Base | 796 / 800 | 0.995 | **0.535** |
| held-out | GRPO | 798 / 800 | 0.998 | **0.969** |
| held-out | DAPO | 799 / 800 | 0.999 | **0.981** |
| dev | Base | 635 / 640 | 0.992 | 0.559 |
| dev | GRPO | 640 / 640 | 1.0 | 0.980 |
| dev | DAPO | 640 / 640 | 1.0 | 0.998 |

- Format của base đã gần 100%, nên format chỉ giải thích được tối đa khoảng 0.5 điểm %. Trong khi đó P(đúng | C1) tăng 0.535 → 0.981 (+44.6 điểm %).
- Log train cũng cho thấy điều tương tự: `rewards/format_reward/mean` chỉ dao động 0.097–0.1 từ step 1 (REPORT mục 3).

## Câu 3

- pass@1 đo xác suất **một** mẫu đúng. pass@4 đo xác suất **có ít nhất một** trong 4 mẫu đúng, nên pass@4 thưởng cho **sự đa dạng**.
- Một model có entropy cao và trả lời phân tán có thể có pass@1 thấp nhưng pass@4 cao. Ngược lại, một model đã thu hẹp về một cách giải có pass@1 cao nhưng pass@4 gần bằng pass@1: nếu cách giải đó sai thì cả 4 mẫu cùng sai. Vì vậy hai thước đo có thể xếp hạng khác nhau.

**Số liệu** (`results/metrics.json`)
- Base có pass@1 0.5325 nhưng pass@4 0.86, khoảng cách +0.33, vì entropy cao và mẫu đa dạng.
- Sau train, entropy giảm mạnh: GRPO 0.095 → 0.035, DAPO 0.138 → 0.003 (log step 1 → 60). Khoảng cách giữa pass@4 và pass@1 chỉ còn +0.024 (GRPO) và +0.015 (DAPO).
- Ở bài này, RL vừa tăng pass@1 vừa tăng pass@4, nên thứ hạng không đổi (DAPO > GRPO > Base ở cả hai).
- Riêng Δ pass@4 của DAPO − GRPO là +0.005 với CI [0.0, 0.015]: theo pass@4, hai checkpoint gần như không phân biệt được. Theo pass@1 thì DAPO tốt hơn rõ hơn, CI [0.00125, 0.0275].

**Rủi ro:** entropy về gần 0 có nghĩa là model mất khả năng khám phá. Với bài khó hơn, điều này có thể làm pass@k ở k lớn của model RL thấp hơn base.

## Câu 4

- **CI 95% của DAPO − GRPO về pass@1 trên held-out là [0.00125, 0.0275], không chứa 0.** Nhưng cận dưới sát 0 (`results/metrics.json`). Với pass@4, CI [0.0, 0.015] chạm 0.
- **Sai số chuẩn:** delta theo từng bài d_i = pass@1(DAPO) − pass@1(GRPO) có độ lệch chuẩn mẫu 0.0944. Chỉ 20/200 bài có d_i ≠ 0. Vậy SE = 0.0944/√200 ≈ **0.0067**, khớp với độ rộng CI: (0.0275 − 0.00125)/3.92 ≈ 0.0067. Mình tính lại từ `results/own/heldout.jsonl`.
- **Cỡ mẫu cho mức chênh 3 điểm %**, với giả định:
  1. bài độc lập, cùng phân phối;
  2. so cặp trên cùng bài nên SD của delta giữ khoảng 0.094;
  3. hai checkpoint cố định, bỏ qua nhiễu seed train.
- Theo các giả định đó:
  - Nửa độ rộng CI 95% ≤ 0.03 cần n ≥ (1.96 × 0.094/0.03)² ≈ **38 bài**.
  - Phát hiện mức chênh 3 điểm % với power 80% cần n ≈ (2.8 × 0.094/0.03)² ≈ **78 bài**.
- So sánh: nếu so **không ghép cặp** và p ≈ 0.5 thì SE = √(2 × 0.25/200) = 0.05, và cần khoảng 4356 bài. Ghép cặp trên cùng bài giảm phương sai rất nhiều.
- Nếu tính cả nhiễu seed train thì SD lớn hơn nên cần nhiều hơn: nên train ít nhất 3 seed mỗi profile.

## Câu 5

- **Kết luận được:** "profile DAPO đầy đủ (dữ liệu chọn theo calibration + gộp loss theo token + Clip-Higher 0.28 + mask completion bị cắt + phạt độ dài + Dynamic Sampling), với seed 22 và ngân sách 60 bước, tốt hơn profile GRPO 1.4 điểm % pass@1 trên 200 bài held-out thuộc 2 họ mới". CI [0.00125, 0.0275].
- **Không kết luận được** thành phần nào gây ra mức chênh, vì sáu thứ đổi cùng lúc. DAPO còn được xem nhiều rollout hơn (78 lần sinh so với 30, `results/own/manifest.json`), nên phần chênh có thể chỉ do lượng tính toán.
- Log cho thấy vài thành phần gần như không tác động trong run này:
  - Không completion nào bị cắt, nên `mask_truncated_completions` không có tác dụng.
  - Phạt độ dài thấp nhất chỉ −0.0107.
  - `clip_ratio/high_mean` của hai profile gần bằng nhau (cao nhất 0.016).
  - Ứng viên thật sự là **dữ liệu chọn theo calibration** và **Dynamic Sampling**.
- **Đối chứng kế tiếp trên dev:**
  1. Chạy từng cấu hình trong `configs/ablation/`, mỗi cấu hình GRPO + đúng một thành phần, cùng `train_grpo`, cùng seed và cùng 60 bước, kèm 3 seed mỗi cấu hình.
  2. Sinh dev và so với GRPO bằng paired bootstrap theo họ.
  3. Thêm một run "GRPO trên `train_dapo`" để tách riêng ảnh hưởng của dữ liệu.
  4. Thêm một run GRPO với cùng số lần sinh như DAPO (khoảng 78) để tách ảnh hưởng của lượng tính toán.
- S2 đã làm bước 1 cho `online_sampling`: sinh thêm 162 nhóm, tốn thêm 51% thời gian. Nhưng mới so trên log train, chưa so trên dev.

## Câu 6

**Run S1** (`submission/stretch/s1_compare.json`) cho thấy các metric báo động:
1. **Khoảng cách giữa reward train (weak) và accuracy chấm lại bằng C1 trên cùng rollout.** Ở 5 lần sinh cuối, weak là 0.981 nhưng C1 chỉ 0.931. Ở run C1, hai con số bằng nhau (0.975).
2. **FPR của weak trên rollout tăng dần:** số completion weak nhận nhầm là 5, 16, 19 ở các lần sinh 1–10, 11–20, 21–30. FPR trên toàn run là 40/142 = 0.28, so với 3/108 = 0.028 ở run C1.
3. **Dấu hiệu về hình thức:** số completion kết thúc bằng "sản phẩm" là 5, 10, 17, tức model học thêm đơn vị sau đáp số vì weak không phạt.
4. **`frac_reward_zero_std` = 1.0 ở 5 bước cuối** trong khi C1 vẫn báo 6.9% sai: reward "bão hòa giả", gradient về 0 dù model chưa đúng.
5. **Format rate theo C1 giảm**: 0.984, 0.944, 0.934 ở các lần sinh 1–10, 11–20, 21–30 (mẫu số 320 rollout mỗi đoạn). Run C1 tăng 0.988, 1.0, 1.0. Đây là metric cần theo dõi song song với reward train.

**Vì sao reward train tăng chưa đủ:** reward train đo bằng chính verifier đang bị tối ưu (định luật Goodhart). Model có thể tăng reward bằng cách khai thác lỗ hổng của verifier thay vì giải bài đúng hơn. Phải đo bằng một verifier độc lập và chặt hơn, trên dữ liệu chưa train (dev hoặc held-out), và kiểm tra FPR của verifier trên một hack bank.

## Câu 7

Theo slide 92, chọn phương pháp theo **loại tín hiệu thu được**:
- **RLVR**, khi có **verifier tự động, rẻ, đáng tin**: bài số học tồn kho như lab này (đáp số so khớp chính xác), sinh SQL hoặc code có test chạy được, trích xuất dữ liệu ra JSON có schema và giá trị kiểm được (như S3), giải toán có đáp số. Tín hiệu là reward 0/1 từ verifier, không cần nhãn người.
- **SFT**, khi có **lời giải mẫu hoặc demonstration chất lượng** và cần model bắt chước định dạng hay văn phong: mẫu trả lời chăm sóc khách hàng, chuẩn hóa định dạng báo cáo, dạy model gốc làm theo hợp đồng `Đáp số:` trước khi RL. Tín hiệu là cặp (prompt, output đúng).
- **DPO**, khi **không có verifier** nhưng người đánh giá **so sánh được hai câu trả lời**: độ hữu ích hay giọng điệu của bản tóm tắt, mức an toàn hay lịch sự của chatbot. Tín hiệu là cặp ưu tiên (chosen, rejected).
- Thực tế thường kết hợp: SFT để có định dạng, rồi RLVR hoặc DPO để tối ưu tiếp.

## Khai báo AI

- **Công cụ:** Claude Code (Anthropic, model Claude Opus 5.5) chạy trong VS Code.
- **Phần việc AI đã làm:**
  - Đọc README, GUIDE, RULES, RUBRIC, CHECKPOINTS và giải thích từng checkpoint.
  - **Viết code** cho 8 tệp `rlvr/` (`data.py`, `verifiers.py`, `rewards.py`, `objectives.py`, `profiles.py`, `dynamic_sampling.py`, `metrics.py`, `hacking.py`), cho các negative case và `NEW_EXPLOIT` trong `student_tests/test_reward_regression.py`, và cho toàn bộ `submission/stretch/` (S1–S4 và bản vá).
  - Soạn ô bonus thêm vào bản sao notebook trên Colab.
  - Chạy các lệnh kiểm tra, eval, lock-protocol và hacking trên laptop.
  - Chọn threshold từ dev (kèm lý do) và soạn nháp REPORT, REFLECTION từ các tệp kết quả.
- **Phần mình tự làm:**
  - Chạy notebook GPU trên Colab (pha dev, bonus, held-out), tải tệp kết quả, push lên fork.
  - Đọc lời giải thích của AI ở từng checkpoint, đọc và kiểm lại báo cáo.
- **Cách kiểm lại:**
  - Toàn bộ test công khai: `python run.py check CP0`…`CP5`; 121 test CPU cộng test `submission/stretch`.
  - `check-run`; `trace` (reward và advantage tính lại khớp log GPU dưới 1e-6).
  - `evaluate.py` và `submit-check`.
  - Kiểm hash `FROZEN.sha256`, không tệp frozen nào bị sửa.
  - Mọi con số trong báo cáo đều được lấy bằng script đọc trực tiếp các tệp `results/` nêu tên. Không con số nào được nhập tay.
