# BÁO CÁO ĐỒ ÁN MÔN HỌC: SMART BUILDINGS 2026
## Đề tài: Điều khiển Hệ thống Điều hòa – Sưởi Tòa nhà Thông minh bằng Kết hợp Mô hình Vật lý và Học máy (NeurIPS 2026 Smart Buildings Competition)

- **Nhóm thực hiện:** **Mạnh** (`Manh Tran`) và **Phong** (`Pham Tuan Phong`)
- **Nền tảng cuộc thi:** Kaggle — NeurIPS 2026 Smart Buildings Competition (`https://www.kaggle.com/competitions/neurips-2026-smart-buildings`)
- **Trạng thái hiện tại:** Kỷ lục nhóm trên Kaggle Public Leaderboard đạt **`0.00981`** (**v5 Physics**, giảm **`-97.6%`** so với baseline khởi đầu `0.41179` và giảm **`-81.9%`** so với `pid_water = 0.05414`); phiên bản mới nhất **v6 Physics** giảm thêm **`-3.31%`** trên bộ kiểm thử 5 ngày và **`-5.53%`** trên 9 kịch bản Unseen ở local, đồng thời hoàn tất pipeline đồng huấn luyện Mạnh & Phong trên Kaggle (`OOD MAE = 0.00651`, nộp thử bản v6 ML đạt `0.00991`).

---

## PHẦN 1: TÓM TẮT BÀI TOÁN

### 1.1. Bài toán đang giải quyết cái gì? (Hiểu theo đời thường)

Bạn là **người quản lý hệ thống điều hòa – sưởi (HVAC)** cho cả một tòa nhà văn phòng nhiều tầng có từ **30 đến hơn 100 phòng** khác nhau. Cứ **mỗi 5 phút một lần** (liên tục suốt **30 ngày = 8.640 bước**), mô hình AI của nhóm phải đọc dữ liệu cảm biến rồi ra quyết định điều khiển thiết bị để cân bằng đồng thời **3 mục tiêu đối nghịch nhau**:

1. **Thoải mái & Năng suất (60% trọng số):** Trong giờ làm việc (ngày thường có người), nhiệt độ từng phòng cần nằm gọn trong vùng dễ chịu khoảng **20°C – 24°C** (`293 K – 297 K`). Quá nóng hoặc quá lạnh sẽ bị trừ điểm rất nặng vì giảm năng suất làm việc.
2. **Tiết kiệm tiền điện & tiền gas (20% trọng số):** Bật máy lạnh, quạt gió, lò đun nước nóng càng mạnh thì hóa đơn tiền điện và gas tăng càng nhanh.
3. **Giảm phát thải khí carbon CO₂ (20% trọng số):** Đốt gas sưởi (đặc biệt ở xứ lạnh mùa đông) thải ra lượng lớn khí CO₂ và bị phạt rất nặng trong hàm thưởng.

**Điểm mấu chốt:** Nếu chỉ bật điều hòa hết công suất để phòng luôn mát/ấm thì sẽ tốn điện và gas khổng lồ. Ngược lại, nếu tắt hết thiết bị để tiết kiệm điện thì nhân viên sẽ quá nóng hoặc rét cóng và bị phạt năng suất rất nặng. Nhiệm vụ của AI là tìm đúng điểm cân bằng tối ưu từng 5 phút một.

### 1.2. Trong tòa nhà có những thiết bị nào? (Đầu vào & Đầu ra của AI)

Để đọc hiểu thiết kế hệ thống mà không bị choáng bởi thuật ngữ kỹ thuật, bảng dưới đây tóm tắt 3 nhóm thiết bị chính xuất hiện trong mọi tòa nhà của cuộc thi:

| Thiết bị | Vai trò hiểu theo đời thường | AI được quyền điều chỉnh những gì? |
| --- | --- | --- |
| **AHU** (`K` máy) | "Cục điều hòa tổng" thổi gió đã làm mát qua hệ thống ống dẫn đến một cụm 8–10 phòng. | Bật/Tắt (`ON/OFF`), nhiệt độ gió thổi ra (`SAT`), áp suất quạt (`200–2000 Pa`), tỉ lệ tuần hoàn gió cũ (`Recirculation`). |
| **HWS** (`1` hệ thống) | "Bình đun nước nóng khổng lồ" trung tâm cung cấp nước nóng đi sưởi cho các phòng. | Bật/Tắt (`ON/OFF`), nhiệt độ nước nóng cấp đi (`HWS Temp`), áp suất bơm nước nóng (`0–20 bar`). |
| **VAV** (`V` phòng) | "Hộp chia gió" gắn ngay tại cửa gió của từng phòng riêng lẻ (tòa nhà có `V` phòng thì có `V` hộp). | 2 van riêng cho mỗi phòng: `Damper` (độ mở cửa gió lấy lạnh) và `Reheat valve` (van mở nước nóng sưởi lại). |

- **Dữ liệu đầu vào (Observation):** Ở mỗi bước 5 phút, AI đọc được nhiệt độ từng phòng, nhiệt độ ngoài trời, nhiệt độ nước nóng, số người trong tòa nhà, giờ/thứ và 2 cờ báo lịch quan trọng là `comfort_mode_now` (đang trong giờ làm việc) cùng `comfort_mode_soon` (sắp tới giờ làm việc trong 1 tiếng tới).
- **Quyết định đầu ra (Hybrid Action):** Gồm `K + 1` công tắc rời rạc `{0, 1}` cho `K` máy AHU + 1 lò HWS, và `3K + 2 + 2V` giá trị liên tục nằm trong `[-1, 1]` để điều chỉnh chính xác từng van, quạt và nhiệt độ.

### 1.3. Cách chấm điểm (Leaderboard Metric)

Ở mỗi bước 5 phút, hệ thống mô phỏng tính một điểm thưởng `r_t ≤ 0` (cả sự khó chịu, chi phí năng lượng và phát thải CO₂ đều là chi phí/điểm phạt; mức lý tưởng tuyệt đối bằng `0`). Điểm xếp hạng trên Kaggle là **MAE so với 0** — trung bình độ lớn điểm phạt trên toàn bộ các kịch bản thi. Vì vậy, **điểm càng gần 0 (càng nhỏ) thì mô hình càng giỏi.**

| Baseline chuẩn | Cách hoạt động đơn giản | 30-sc MAE ↓ |
| --- | --- | --- |
| `bang_bang` | Bật/tắt kiểu rơ-le thô khi chạm ngưỡng nhiệt độ | `0.22520` |
| `pid` | Bộ điều khiển PID tự động kinh điển theo sai số nhiệt | `0.06736` |
| `fixed_setpoint` | Giữ cứng một mức nhiệt độ mục tiêu cố định cả ngày | `0.06592` |
| `pid_water` | PID có chỉnh thêm van nước nóng (baseline mạnh nhất có sẵn) | **`0.05414`** |

Mức `0.05414` của `pid_water` là vạch xuất phát chính thức để nhóm đo hiệu quả thực tế của từng phiên bản cải tiến.

### 1.4. Tại sao bài toán này rất khó? (4 cái bẫy cốt lõi)

1. **Tòa nhà biến đổi kích thước liên tục (Zero-Shot Generalization):** Tòa nhà lúc thi khác hẳn lúc train về số phòng `V` (`30` đến `104+` phòng), số máy `K`, vật liệu cách nhiệt và khí hậu (`Fairbanks`, `Phoenix`, `Singapore`, `Denver`, `Atlanta`, thêm trạm ẩn `Minneapolis`). Các thuật toán RL cố định kích thước đầu vào/ra như PPO/SAC thuần không thể áp dụng trực tiếp.
2. **Sàn thông gió bắt buộc (Ventilation Floors):** Miễn là AHU bật `ON`, quạt phải chạy tối thiểu `200 Pa`, van phòng mở tối thiểu `10%`, và buộc phải hút ít nhất `30%` gió ngoài trời. Nếu tắt hẳn AHU (`OFF`) thì năng lượng cụm đó bằng `0`.
3. **Bẫy hành động 0 (`action = 0` KHÔNG phải là tắt):** Trong khoảng `[-1, 1]`, giá trị `0.0` là mức giữa (quạt `1000 Pa`, van mở `50%`), không phải tắt.
4. **Độ trễ cảm biến 1 bước & quán tính nhiệt của tường:** Cảm biến bước `k` phản ánh trạng thái bước `k-1`; tường và sàn nhà tích/tỏa nhiệt chậm hàng giờ.

---

## PHẦN 2: HÀNH TRÌNH CẢI THIỆN THEO TỪNG VERSION (`v0 → v6`)

Thay vì thử nghiệm cảm tính, nhóm **Mạnh & Phong** áp dụng quy trình khoa học lặp: **Chẩn đoán log lỗi từng giờ → Mô hình hóa lại vật lý → Học máy/Deep Learning phần dư (không rò rỉ dữ liệu) → Kiểm định chéo tòa nhà mới (`val_data` / `OOD`) → Nộp bài Kaggle**.

| Bản | Tên mô hình / Phương pháp chính | ML Offline | Check-2 (5 ngày) | Unseen / OOD | **Kaggle Public MAE ↓** |
| --- | --- | --- | --- | --- | --- |
| **v0** | Zero Action (Kiểm tra luồng nộp) | Không | — | — | **`0.41179`** |
| **v1** | `AdaptiveHVACPolicy` (Lịch + Khí hậu) | Không | `0.12506` | `0.02223` (48h) | **`0.06773`** (-83.6%) |
| **v2** | `PhysicsInversionPolicy` (`C_eff` online + Nghịch đảo) | Chỉ online | `0.02639` | `0.01471` (48h) | **`0.02046`** (-69.8%) |
| **v3** | `ResidualPhysicsRLSPolicy` (Kalman-3 + Smith + Ridge + Powell) | Có (CPU) | `0.01911` | `0.00614` (48h) | **`0.01006`** (-50.8%) |
| **v4** | `NeuralResidualPhysicsPolicy` (PyTorch SiLU GPU + Parallel ES) | Có (GPU T4) | `Val R² = +0.8298` | `0.00688` (5d OOD) | **`0.01003`** (-0.3%) |
| **v5 Physics** | `EconomicMPCNeuralPolicy` (Lịch lễ + Slab + KKT + HWS) | Không | `0.01826` | `0.00411` (9-sc) | **`0.00981`** (**Kỷ lục nhóm**) |
| **v5 ML** | Mạnh & Phong Co-Training (ES 19p + Neural Head) | Có (GPU T4) | — | Cổng OOD (v5) | **`0.00984`** (+0.00003 vs Phys) |
| **v6 Physics** | `EconomicMPCV6Policy` (Kalman-6 + Pontryagin + MPC 1D) | Không | **`0.01773`** (-2.9%) | **`0.00388`** (-5.5%) | *Chuẩn bị nộp tách biệt* |
| **v6 ML** | Co-Training v6 chống Overfit (`phong_solo_winner`) | Có (GPU T4) | — | **`0.00651`** (OOD) | **`0.00991`** (Domain Shift) |

*(Tham chiếu bảng xếp hạng: Top 10 khoảng `0.00959`, Top 1 khoảng `0.00880` — bản `v5_physics` `0.00981` chỉ còn cách Top 10 đúng `0.00022`.)*

*Biểu đồ 1: Hành trình cải thiện điểm Kaggle Public Leaderboard từ v0 đến v6 (toàn cảnh thang log và vùng điểm cao v3–v6).*

---

### Version 0 — Mốc khởi đầu (`Zero Baseline`) → Kaggle: `0.41179`

- **Cách hoạt động & lý do cần chạy trước:** Phiên bản đầu tiên trả về toàn bộ vector hành động bằng `0.0`, tương ứng mức bật quạt trung bình (`1000 Pa`) và mở van `50%` liên tục bất kể ban ngày hay ban đêm, trời nóng hay trời lạnh. Mục tiêu duy nhất ở v0 là **kiểm chứng luồng nộp bài offline trên Kaggle** (API `kaggle_evaluation`, `Internet = OFF`) trước khi phát triển thuật toán thật.

---

### Version 1 — `AdaptiveHVACPolicy` (Thích nghi lịch làm việc & khí hậu) → Kaggle: `0.06773`

- **Vấn đề phát hiện từ baseline `pid_water`:** Bộ `pid_water` phản ứng quá muộn vào sáng thứ Hai — khi nhân viên đến làm việc, phòng vẫn còn lạnh cóng hoặc nóng hầm hập suốt nhiều giờ, bị trừ nặng điểm thoải mái. Ở thành phố nóng (`Phoenix`, `Singapore`), tắt điều hòa hoàn toàn ban đêm làm tường tích nhiệt, sáng hôm sau quạt phải chạy hết công suất (`1500–2000 Pa`).
- **Giải pháp cải tiến ở v1:** Thiết kế `AdaptiveHVACPolicy` với 2 cơ chế: (1) **Lookahead Preconditioning** sưởi/làm mát sớm 1 giờ qua cờ `comfort_mode_soon` kèm khóa trần quạt `≤ 800 Pa`; và (2) **Chặn tích nhiệt ban đêm theo khí hậu** — giữ biên nhiệt đêm `comfort_hi + 0.2 K` ở vùng nóng, còn vùng lạnh giữ tiết kiệm sâu ban đêm.
- **Kết quả v1:** Ablation Study ở local giảm **64.5% MAE** trên `building_train_8` (`0.08049 → 0.02854`) và **24.5%** trên `building_train_1` (`0.03935 → 0.02971`). Trên Kaggle, điểm số rơi mạnh từ `0.41179` xuống **`0.06773` (`-83.6%`)**.

---

### Version 2 — `PhysicsInversionPolicy` (Ước lượng online & Nghịch đảo vật lý) → Kaggle: `0.02046`

- **Chẩn đoán 3 lỗi chí mạng của v1 (`0.06773`):** Công cụ phân tích 5 ngày (`diagnose_gap.py`) chỉ ra: (1) Áp suất quạt trung bình vẫn rất cao (`623–1500 Pa` thay vì sàn `200 Pa`); (2) Dùng chung hệ số PID cho cả phòng nhỏ lẫn phòng lớn gây dao động nóng–lạnh (limit-cycle); (3) Ở khí hậu rét đậm `fairbanks_1`, van gió mở quá lớn gây ngập tải cuộn sưởi (`coil flooding`), đốt lượng gas tương đương `$2,055` trong 5 ngày mà phòng vẫn lạnh (`exc_gt5_pct = 68%`).
- **Ý tưởng đột phá ở v2:** Thay vì chỉnh mò kiểu PID, v2 **giải ngược thẳng phương trình truyền nhiệt** để tính công suất nhiệt (Watt) cần thiết, kết hợp tự học trực tuyến điện dung nhiệt hiệu dụng `C_eff` [W/K] và độ trôi nhiệt riêng của từng phòng. Cụm không có nhu cầu → **tắt hẳn AHU (`OFF`)**; làm mát → bám sàn quạt **`200 Pa`** + **Economizer** lấy gió mát ngoài trời miễn phí; sưởi → tính giới hạn công suất cuộn nước nóng và khóa trần gió thổi `308.15 K`.
- **Xây bộ Validation độc lập & Kết quả:** Nhóm tạo bộ `val_data/val_set.json` gồm 3 tòa nhà chưa từng thấy (có tòa 104 phòng `building_0501` và trạm `minneapolis`). Check-2 local (5 ngày) giảm từ `0.12506` xuống **`0.02639` (`-78.9%`)**, Check-3 unseen giảm từ `0.02223` xuống **`0.01471`**, và điểm Kaggle giảm tiếp xuống **`0.02046` (`-69.8%`)**.

*Biểu đồ 2: Hiệu năng chuẩn Check-2 (5 ngày = 1.440 bước) qua 3 vùng khí hậu từ pid_water và v1 đến v6.*

---

### Version 3 — `ResidualPhysicsRLSPolicy` (Kalman-RLS + Smith Predictor + Học máy 2 giai đoạn) → Kaggle: `0.01006`

- **Chẩn đoán 3 điểm nghẽn ẩn của v2 (`0.02046`):** Log chi tiết cho thấy tòa 104 phòng `building_0501/singapore_2` bị lỗi `0.03660` và `fairbanks_1` mất điểm năng suất (`prod`) cao do: (1) Lệch pha 1 bước giữa lệnh điều khiển và cảm biến nhiệt độ làm `C_eff` dao động; (2) Mô hình 1 nút nhiệt bỏ quên nhiệt lượng tích trong tường/sàn; (3) Thiếu dự báo ML cho độ trôi nhiệt.
- **Lớp 1 — Vật lý chuẩn pha (Kalman-RLS + Smith Predictor):** Bộ lọc Bayesian 3 trạng thái `θ_z = [b_z, a_z, d_z]` căn đúng pha trễ 1 bước học đồng thời độ nhạy nhiệt, trao đổi nhiệt tường–khí và độ trôi nền của từng phòng, kết hợp **Implicit Smith Predictor** (`T̂_k`), Anti-windup Integrator, Just-In-Time Preconditioning và End-of-day Coasting.
- **Lớp 2 — Học máy Offline 2 giai đoạn (CPU):** Stage A (`train_v3_forecaster.py`) trên `168.072` mẫu (4 tòa train / 2 tòa unseen val) chọn `Ridge(alpha=100)` với `Val R² = +0.3085` (`RMSE = 0.0313` vs zero `0.0377`); Stage B Bounded Powell RL tinh chỉnh tham số (`0.00777 → 0.00768`).
- **Kết quả đột phá v3:** Check-2 giảm còn **`0.01911`**, Check-3 unseen giảm **-58.3%** xuống **`0.00614`** (riêng tòa 104 phòng giảm **-82.2%** từ `0.03660 → 0.00651`), chạy trong `0.7–7.3 ms/bước`. Trên Kaggle Public LB, v3 đạt **`0.01006` (`-50.8%` vs v2, `-97.6%` tổng cộng)**.

*Biểu đồ 3: Kiểm định tổng quát hóa Zero-Shot trên bộ Unseen val_data/ (48h) từ v1 đến v6 và bước đột phá ngày lễ/104 phòng.*

---

### Version 4 — `NeuralResidualPhysicsPolicy` (PyTorch GPU + Parallel ES + Neural Head) → Kaggle: `0.01003`

- **Hai điểm nghẽn cần vượt qua sau v3:** Thứ nhất, v3 lãng phí năng lượng vào cuối tuần/ngày lễ ở xứ nóng (`phoenix_7 = 0.00905`, `atlanta_4 = 0.00793`) do ngưỡng chống nóng trống phòng khóa ở `+8.0 K`. Thứ hai, laptop cá nhân mới đủ chạy Ridge tuyến tính trên 168k mẫu.
- **Nâng cấp lên Kaggle Cloud GPU Tesla T4 (`mode=full`, `20.154,5s` ≈ 5.6 giờ):** Khóa chặt 3 tập tách biệt hoàn toàn theo tòa nhà: **Train (`24` kịch bản / `8` tòa)**, **Val (`5` kịch bản / `building_train_7`)**, và **OOD Test (`7` kịch bản / `3` tòa mới gồm `minneapolis` & tòa 74 phòng)**. Mở rộng 15 tham số (`unocc_cool_guard` tới `28 K`, Deficit-Gated Preconditioning) và 2 mô-đun nơ-ron thuần NumPy khi inference (`< 6 ms/bước`):
  - **ML Module A:** `16` đặc trưng dự báo đồng thời 2 chân trời `30m` & `120m` trên **`2.067.060` mẫu train** (`253.800` mẫu Unseen Val).
  - **ML Module B & Parallel Antithetic ES:** Đầu điều khiển nơ-ron chia sẻ theo từng phòng (`8 → 8 tanh → 3 tanh`, 99 trọng số khởi tạo lớp cuối bằng `0`) kết hợp ES song song 4 nhân CPU và cổng kiểm duyệt Stage-4 OOD.

| Stage A: Mô hình dự báo (`253.800` mẫu Unseen Val) | Val R² ↑ | Val RMSE ↓ | Ghi chú thực nghiệm |
| --- | --- | --- | --- |
| Huber Regressor (`alpha=10`) | `+0.4214` | `0.0597` | Baseline tuyến tính kháng nhiễu |
| Sklearn MLP (`32-16`) | `+0.4657` | `0.0603` | Train giới hạn trên CPU |
| Ridge (`alpha=100`) | `+0.5227` | `0.0555` | Tuyến tính chuẩn hóa L2 |
| **PyTorch MLP (`32-16, Tanh`) [Kaggle GPU T4]** | **`+0.8248`** | `0.0382` | Nhảy vọt nhờ >2 triệu mẫu |
| **PyTorch MLP (`64-32, SiLU`) [GPU — WINNER]** | **`+0.8298`** | **`0.0371`** | **`30m +0.8327` / `120m +0.8244` (`-58.3%` RMSE)** |

*Biểu đồ 5: Kết quả huấn luyện sâu phiên bản v4 trên Kaggle GPU Tesla T4 (2.067.060 mẫu train).*

| Stage 4: Đánh giá trên 7 kịch bản OOD 5 ngày (v4) | OOD MAE ↓ | Tốc độ TB | Nhận xét kiểm duyệt OOD |
| --- | --- | --- | --- |
| `v4_physics_baseline` (chỉ khung vật lý v4) | `0.00706` | `3.15 ms/bước` | Nhanh nhất, nhưng thiếu dự báo ML |
| `v4_forecaster_es_params` (`+ PyTorch SiLU + ES 15p`) | `0.00690` | `5.49 ms/bước` | Giảm rõ rệt sai số OOD |
| **`v4_full_neural_ml` (`+ 99-wt Residual Head`)** | **`0.00688`** | **`5.04 ms/bước`** | **Thắng tuyệt đối trên OOD (max `15.67 ms`)** |

- **Kết quả Kaggle Public LB của v4:** Đạt **`0.01003`** (cải thiện `-0.00003` so với `v3 = 0.01006`), nhưng mức giảm trên Public Test nhỏ hơn kỳ vọng vì vẫn chưa xử lý triệt để ngày lễ, trễ 19:00 và cân bằng chi phí quạt–bình nóng lạnh.

---

### Version 5 — `EconomicMPCNeuralPolicy` & Đồng huấn luyện Mạnh–Phong → Kỷ lục Kaggle: `0.00981`

- **7 nâng cấp vật lý & kinh tế cốt lõi ở v5 (`EconomicMPCNeuralPolicy`):**
  1. **Cổng chiếm dụng chuẩn xác (`_detect_occupancy_v5`):** Khử sai số `dow` khởi tạo, tắt ngay bước ma `19:00`, tự phát hiện **ngày lễ liên bang Mỹ** (tắt hẳn AHU sau 15 phút không có người thay vì giữ nguyên công suất cả ngày) và tắt sớm buổi chiều nếu người về hết sau `12:00`. Nhờ đó giảm **`75%–85%`** lãng phí cuối tuần & ngày lễ!
  2. **Tách thang thời gian Tường + Sàn 4 giờ:** Bổ sung `t_slab_prev` (`EMA 4h`) giúp dự báo trôi nhiệt mượt suốt cuối tuần.
  3. **Feedforward tải nội 06:00 sáng:** Đón đầu bước nhảy sinh nhiệt của nhân viên + máy tính vào đầu giờ làm việc.
  4. **Pure Economizer 100% & Fan Floor:** Dùng tối đa gió ngoài trời miễn phí (`r = 0.0`) thay vì hòa trộn máy lạnh gây tốn kém.
  5. **KKT Terminal Coasting hiệu chỉnh đúng hàm thưởng:** So sánh trực tiếp chi phí điện/gas với `prod_penalty` trong 45 phút cuối ngày (`18:15–19:00`).
  6. **Phối hợp bình nước nóng HWS & áp suất bơm động (`dP ~ v_max²`):** Giữ bể tại `310 K` để giảm thất thoát nhiệt đứng khi tải nhẹ và chỉ tăng áp khi cần.
  7. **Đồng huấn luyện Team Co-Training (Mạnh & Phong) + Forecaster 3 chân trời (`15m / 60m / 180m`, 19 đặc trưng) + Head 154 trọng số:** Mạnh chuyên mạng `64-32 / 96-48 SiLU` trên nhóm tòa nhà nhỏ gọn; Phong chuyên mạng `80-40 Tanh / 128-64 SiLU` trên nhóm tòa nhà quán tính lớn + `minneapolis`, sau đó hợp nhất qua `merge_v5_ensemble.py`.

- **Kết quả kiểm thử & Kaggle Public LB của v5:**
  - **Local Check-2 (5 ngày):** `v4_base (0.01931) → v5_physics (0.01826)` (**`-5.5%`**).
  - **Local Check-3 (9 kịch bản Unseen `val_data/`):** Giảm **`-55.1%`** từ `0.00914 → 0.00411` (`0504/phoenix_7`: `0.00898 → 0.00145`, `0504/atlanta_4`: `0.00787 → 0.00110`, `0501/denver_1`: `0.01484 → 0.00341`, `0501/minneapolis_2`: `0.02434 → 0.00604`).
  - **Kaggle Public Leaderboard:** **`v5_physics` (Mạnh nộp) lập kỷ lục `0.00981`** (rút ngắn khoảng cách tới Top 10 còn `0.00022`). Bản **`v5_ML` (Phong nộp) đạt `0.00984`** — chậm hơn bản vật lý `+0.00003` do ES tối ưu cả 19 tham số trên cửa sổ train 2 ngày hơi overfit nhẹ.

---

### Version 6 — `EconomicMPCV6Policy` & Pipeline ML chống Overfit (Kalman-6 + MPC 1D) → Local `-5.53%`, Kaggle ML `0.00991`

#### A. 5 đột phá Vật lý & Điều khiển Tối ưu của `v6_physics`
Từ kinh nghiệm thực chiến v5, nhóm viết lại bộ điều khiển cốt lõi `EconomicMPCV6Policy` (`v6_physics_champion`) giải quyết tận gốc 5 sai số vật lý còn sót:
1. **Khử tròn số thời gian & bước ma `18:55`:** Sửa lỗi `floor` thành `round()` trên tín hiệu `float32` ngày trong tuần; ngắt công suất lúc `18:55` (vì bước này được chấm lúc `19:00` khi 0 người làm việc) nhưng vẫn giữ `comfort_mode_raw = 1.0` cho bộ ước lượng không bị sụt giả; rút gọn cổng nhận diện ngày lễ xuống `2` bước (10 phút) cho tòa lớn `>= 20` phòng.
2. **Kalman-RLS 6 trạng thái (`θ6 = [b_z, a_wall, a_slab, c_out, d_0, d_ig]`):** Thay vì gộp chung mọi tác động vào `d_z`, Kalman-6 tách rạch ròi độ nhạy công suất `b_z`, trao đổi tường `a_wall`, trao đổi sàn `a_slab`, truyền nhiệt qua vỏ công trình theo chênh lệch nhiệt độ ngoài trời `c_out*(T_out - T_obs)`, tải nội `10 vs 2 W/m²` (`d_ig`) và trôi nền `d_0`; đồng thời theo dõi trần lưu lượng `20 m³/s` của AHU lớn và chỉ cập nhật `innov_ema` trong giờ làm việc.
3. **Pontryagin Preconditioning theo năng lực từng phòng:** Tính tốc độ làm nóng/mát tối đa thực tế `r_heat_z, r_cool_z` từ `b_z` và `v_max` vừa nhận diện được, tự điều chỉnh thời gian chạy sớm (`1.0h – 2.5h`) và giữ vùng đệm `05:50–05:55` để vào `06:00` đạt chuẩn mà không đốt dư năng lượng.
4. **Tối ưu hóa kinh tế AHU 1 chiều chính xác (`_plan_ahu_airside`):** Đánh giá trực tiếp hàm chi phí điện–gas–thoải mái (`w_elec*(Q_chill/3.5 + P_fan) + w_gas*Q_gas + penalty`) theo từng ứng viên `(T_sa, r_cmd, P_k)` dùng lưu lượng dòng hồi theo trọng số nhu cầu từng phòng.
5. **Khai thác nhiệt bình nước nóng HWS (`BOILER_TANK_CAP_JK = 6.27 MJ/K`, `UA = 7.3 W/K`):** So sánh trực tiếp lợi ích giảm điện bơm `dP_pump/dT_w` với tổn thất đứng của bình để xả hết nhiệt thừa trước `18:55`.

#### B. Kết quả kiểm thử cục bộ của `v6_physics` vs `v5_physics`
- **Check 0 (AST Purity & Bit-for-bit Parity):** Thuần 100% NumPy/stdlib (`forbidden=[]`), sai lệch tối đa giữa bản nghiên cứu và loader Kaggle bằng **`0.0`** trên 200 bước.
- **Check 1 (An toàn đa tòa nhà):** Đạt `4/4` tòa; riêng tòa khổng lồ 104 phòng `0501/singapore_2` chạy chỉ **`2.19 ms/bước`** (max `3.55 ms`, nhanh hơn cả giới hạn `15 ms` hơn 6 lần).
- **Check 2 (5 ngày = 1.440 bước qua 4 khí hậu):** Giảm lỗi đồng loạt **100% kịch bản**, giảm trung bình chính thức `-2.87%` (`0.01826 → 0.01773`) và 4 khí hậu `-3.31%` (`0.01402 → 0.01356`):

| Kịch bản Check-2 (5 ngày) | v5 Physics MAE ↓ | v6 Physics MAE ↓ | Mức giảm | Ghi nhận thành phần (`Prod`, Điện, Gas) |
| --- | --- | --- | --- | --- |
| `building_train_1/fairbanks_1` | `0.03883` | **`0.03766`** | **`-3.02%`** | `prod 0.00052→0.00023`, Điện `$53→$45`, Gas `$498→$489` |
| `building_train_8/phoenix_4` | `0.01011` | **`0.00980`** | **`-3.04%`** | `prod 0.00037→0.00012` (giảm mạnh lỗi thoải mái) |
| `building_train_5/singapore_4` | `0.00583` | **`0.00574`** | **`-1.57%`** | `prod 0.00023→0.00015` |
| `building_train_1/denver_7` | `0.00131` | **`0.00102`** | **`-21.64%`** | `prod 0.00010→0.00002`, Điện `$31→$26`, Gas `$4.5→$3.7` |
| **Trung bình 3 khí hậu chuẩn / 4 khí hậu** | `0.01826` / `0.01402` | **`0.01773` / `0.01356`** | **`-2.87%` / `-3.31%`** | Thắng tuyệt đối 4/4 khí hậu |

*Biểu đồ 4: Phân rã 3 thành phần điểm phạt (Thoải mái 60% / Năng lượng 20% / Carbon 20%) từ v3 đến v6 trên 3 vùng khí hậu.*

- **Check 3 (9 kịch bản Unseen `val_data/`, 48 giờ):** Trung bình giảm **`-5.53%`** từ `0.00411 → 0.00388`. Đặc biệt tòa 104 phòng giảm sâu: `0501/denver_1` giảm **`-23.46%`** (`0.00341 → 0.00261`), `0501/minneapolis_2` giảm **`-17.42%`** (`0.00604 → 0.00499`), `0501/singapore_2` giảm **`-2.67%`** (`0.00636 → 0.00619`), `0504/fairbanks_6` giảm **`-5.41%`**. *(Hai kịch bản ngắn 48h `phoenix_7` và `atlanta_4` có tổng 48h hơi nhích ở `05:00` sáng thứ Ba ngay trước mốc cắt 48h khi v6 khởi động làm mát sớm chuẩn bị vào `06:00`, trong khi trên ngày lễ thứ Hai v6 thắng cả tiền điện lẫn `prod = 0.00000`.)*

#### C. Pipeline Co-Training v6 trên Kaggle & Phân tích Domain Shift (`0.00991`)
Để khắc phục lỗi overfit ở v5 ML, nhóm thiết kế bộ 3 notebook đồng huấn luyện v6 (`SmartBuildings_v6_Train_Manh.ipynb`, `SmartBuildings_v6_Train_Phong.ipynb`, `SmartBuildings_v6_Ensemble_Merge.ipynb`):
- Học biến thiên trôi dư thuần túy `d_0` từ Kalman-6;
- Chia Stage B thành **Phase B0** (khóa 22 tham số vật lý, chỉ grid-search trọng số ML), **Phase B1** (chỉ tối ưu 12 tham số an toàn với L2-prior trên cửa sổ dài 3 ngày), và **Phase B2** (154-wt Head phạt L2) kèm cổng OOD safety margin `1e-5`.
- **Kết quả chạy thật trên Kaggle:** Trong giải đấu 7 kịch bản OOD (5 ngày), nhánh Phong (`phong_solo_winner`) chiến thắng cả `v5_reference_baseline`, `v6_physics_baseline`, `manh_solo_winner` lẫn `ensemble_full_dual_neural` trên OOD nội bộ với **`OOD MAE = 0.006506`**.

*Biểu đồ 6: Giải đấu OOD 7 kịch bản (5 ngày) của đội Mạnh & Phong trong phiên bản v6 trên Kaggle (nhánh Phong giành chiến thắng tuyệt đối).*

- **Kết quả nộp thực tế & Phát hiện Domain Shift:** Khi nộp bản `phong_solo_winner` lên **Kaggle Public Leaderboard**, điểm thực tế đạt **`0.00991`** (cao hơn `v5_physics = 0.00981`). Kiểm tra log xác nhận bản vừa nộp là bản ML (`source=kaggle_input:.../trained_artifacts_v6_ensemble.json | variant=phong_solo_winner`), còn **`v6_physics_champion` thuần vật lý chưa được nộp tách riêng**.

*Biểu đồ 7: Lịch sử điểm nộp thực tế trên Kaggle Public Leaderboard của đội Mạnh & Phong (v5 = 0.00981/0.00984 và v6 ML = 0.00991).*

**Phân tích khoa học (Bài học đắt giá cho báo cáo):** Vì sao ML thắng trên OOD nội bộ (`0.00651`) nhưng khi lên Public Test ẩn lại nhích nhẹ (`v5 ML = 0.00984 > 0.00981`; `v6 ML = 0.00991`)?
1. **Cấu trúc tập OOD nội bộ bị lệch về 1 tòa nhà:** 5/7 kịch bản OOD dùng để chọn ứng viên đều nằm trên cùng tòa `building_train_8`, khiến cổng OOD vô tình thiên vị bộ tham số ES/NN hợp với đặc trưng riêng của `building_train_8` hơn là tổng quát hóa sang tập Public Test ẩn (**Domain Shift**).
2. **Sức mạnh của Nhận diện trực tuyến (`Online Kalman-6`) trước bài toán Zero-Shot:** Bộ điều khiển vật lý thuần v5/v6 học tham số tòa nhà **trực tiếp từng 5 phút ngay lúc thi** (`Kalman-6` + `Economic MPC`), nên không mang thiên kiến từ tập train/OOD cũ sang tòa nhà lạ.
3. **Bước tiếp theo ngay lập tức:** Gỡ tệp Input `trained_artifacts_v6_ensemble.json` và nộp bản `v6_physics_champion` thuần túy (`source=embedded_fallback`) để kiểm chứng xem riêng phần vật lý v6 (`-3.3%` đến `-5.5%` ở local) có kéo kỷ lục Kaggle xuống dưới mốc `0.0095x` hay không.

---

## PHỤ LỤC: CẨM NANG VẤN ĐÁP & PHÂN CÔNG (NHÓM MẠNH & PHONG)

### A. 4 câu hỏi phản biện cốt lõi (Tự tin trả lời trước hội đồng)

1. **Tại sao không dùng RL thuần (PPO/DQN) mà phải kết hợp Vật lý + ML Residual?**
   Vì mỗi tòa nhà thi có số phòng `V` và số AHU `K` thay đổi liên tục (`30 → 104+` phòng), khiến mạng RL truyền thống không dùng chung kích thước đầu vào/ra được; đồng thời tập dài `8.640` bước với trễ nhiệt lớn làm RL thuần rất khó hội tụ an toàn. Khung Kalman-RLS + Economic MPC đảm bảo ổn định tức thời trên mọi tòa nhà mới, còn ML học phần sai số phi tuyến độc lập kích thước (size-invariant).
2. **Cross-Building Validation và OOD Gate nghĩa là gì?**
   Là tách rạch ròi tập tòa nhà Train, tập Val (`building_train_7`) và tập OOD (không dùng chung tòa nhà giữa train và test) để kiểm duyệt khả năng tổng quát hóa trước khi xuất xưởng.
3. **Tại sao mạng PyTorch huấn luyện trên GPU lại chạy được khi chấm offline (`Internet = OFF`, `Accelerator = None`)?**
   Sau khi huấn luyện xong, nhóm trích xuất toàn bộ ma trận trọng số `W, b` sang JSON và viết lại suy luận forward 100% bằng NumPy thuần (`~2.2–5.9 ms/bước`).
4. **Tại sao cả ở v5 và v6, bản Vật lý thuần (`0.00981`) lại ổn định trên Kaggle Public Test hơn bản ML (`0.00984`, `0.00991`) dù bản ML thắng trên tập OOD nội bộ?**
   Đây là hiện tượng **Domain Shift / Selection Overfitting trên tập OOD nhỏ**: tập OOD có 5/7 kịch bản trên cùng `building_train_8`, khiến ES và Neural Head khớp chặt vào phân phối hẹp đó; trong khi bộ điều khiển Physics + Kalman-RLS ước lượng tham số trực tiếp online trên chính tòa nhà đang chấm nên miễn nhiễm với sai lệch phân phối tòa nhà ẩn.

### B. Phân công trình bày báo cáo & bảo vệ (2 thành viên)

| Thành viên | Nội dung phụ trách chính | Trọng tâm nhấn mạnh khi bảo vệ |
| --- | --- | --- |
| **Mạnh** | Phần 1 (Tổng quan bài toán, AHU/HWS/VAV, 4 cái bẫy) + Kiến trúc Vật lý (`v0 → v1 → v2` & nền tảng `Economic MPC v5/v6`). | Bước nhảy `0.41179 → 0.06773 → 0.02046`, kỷ lục `0.00981` của `v5_physics` (cổng ngày lễ `-85%`, `18:55`, HWS + bơm động) và `Kalman-6` + `Pontryagin` ở `v6`. |
| **Phong** | Kiến trúc Kalman-RLS + Học máy & Đồng huấn luyện Kaggle GPU (`v3 → v4 → v5/v6 Co-Training & Ensemble`). | Thiết kế pipeline song song 2 thành viên trên Kaggle GPU (`>2 triệu` mẫu, `Val R² = +0.8298`), chống overfit `B0/B1/B2`, giải đấu OOD 7 kịch bản (`0.00651`) và phân tích Domain Shift (`0.00984 / 0.00991`). |

---

*Báo cáo đồ án môn học — Nhóm Mạnh & Phong • NeurIPS 2026 Smart Buildings Competition*
