# Kiến trúc hệ thống & Giải thích chi tiết từng Module (`v7_clean`)

Tài liệu này giải thích rõ **tư duy thiết kế tách module** của phiên bản `v7_clean`, luồng dữ liệu ở mỗi bước 5 phút, và cách `v7_clean` khắc phục 4 nguyên nhân khiến `v6` (`0.00991`) kém hơn `v5` (`0.00981`) trên tập test ẩn của Kaggle.

---

## 1. Luồng điều khiển 5 phút / bước (`Control Loop`)

```mermaid
flowchart TD
    OBS["Observation obs(k)<br/>Nhiệt độ vùng, OAT, số người, giờ/thứ, HWS"] --> SCHED["1. schedule.py<br/>Giải mã (hour, dow) & Holiday Gate<br/>Chọn regime: occupied / precond / unoccupied"]
    OBS --> KALMAN["2. thermal_id.py (Kalman-6 + Smith)<br/>Học [b_z, a_wall, a_slab, c_out, d_0, d_ig]<br/>Dự đoán t_hat (bù trễ 1 bước) & sigma_z"]
    SCHED --> TARGETS["Tính biên mục tiêu [t_lo_z, t_hi_z]<br/>và tải nhiệt cần thiết Q_req (W) mỗi vùng"]
    KALMAN --> TARGETS
    TARGETS --> AHU["3. ahu_mpc.py<br/>Tối ưu 1D Economizer / Chiller / Quạt (T_set, r_cmd, P_k)<br/>+ KKT Terminal Coasting cuối giờ (kkt_term_mult=0.90)"]
    AHU --> VAV["4. hws_opt.py<br/>Giải lệnh từng VAV (damper, reheat valve)<br/>Tối ưu nước nóng T_w & áp suất bơm động dP"]
    VAV --> ACT["Action trả về Simulator / Kaggle<br/>continuous_action [-1,1], discrete_action {0,1}"]
    VAV -.->|"Lưu (ca_act, T_sa, Q_reheat) làm u_prev1"| KALMAN
```

---

## 2. Trách nhiệm cụ thể của từng Module trong `smart_buildings/policies/v7_clean/`

| File | Lớp / Hàm chính | Đầu vào | Đầu ra & Trách nhiệm |
| :--- | :--- | :--- | :--- |
| **`constants.py`** | `DEFAULT_V7_PARAMS`, `fuel_weights`, `find_bounds`, `normalize_to_action` | Metadata chuẩn hóa của tòa nhà, giờ `hour` | Chứa hằng số vật lý của bộ mô phỏng (`AIR_CP_VOL = 1207.2`, `CHILLER_COP = 3.5`, `FAN_EFF = 0.9`), bảng giá điện TOU + carbon theo giờ, và hàm ánh xạ vật lý <-> chuẩn hóa `[-1, 1]`. |
| **`schedule.py`** | `decode_time`, `ScheduleTracker` | Vector `obs`, `n_total_zones`, `all_t_hat` | Giải mã chính xác giờ & thứ (`round()` cho `dow`), phát hiện **ngày lễ Mỹ** (`hol_steps` = 3 hoặc 4), người về sớm sau 13:00, cắt bước ảo **18:55**, và bật **Preconditioning** gia nhiệt/làm mát sớm có bù trễ `0.17h`. |
| **`thermal_id.py`** | `ZoneThermalModel` | `t_obs`, `t_out`, `cm_f`, lệnh cũ `u_prev2` | Duy trì bộ lọc **Kalman-RLS 6 trạng thái** riêng cho mỗi VAV zone để học `theta = [b_z, a_wall, a_slab, c_out, d_0, d_ig]`; chạy **Smith Predictor 1 bước** để khử trễ đo đạc và xuất độ bất định `sigma_z` từ ma trận hiệp phương sai `P`. |
| **`ahu_mpc.py`** | `plan_ahu_airside`, `should_kkt_coast_terminal` | `q_reqs`, `t_hats`, `t_free_nexts`, `t_out`, `w_elec`, `w_gas` | Với mỗi AHU: (1) tìm tổ hợp `(T_set, r_cmd, P_k)` tối thiểu hóa chi phí điện + gas + comfort penalty (ưu tiên 100% gió tươi khi trời mát); (2) trong 45 phút cuối ngày, quyết định có **tắt sớm AHU (KKT coasting)** hay không. |
| **`hws_opt.py`** | `solve_vav_commands`, `optimize_hws_and_pump`, `estimate_zone_reheat_watts` | Phương án AHU, `t_w_sensor`, tải sưởi toàn tòa nhà | Tính độ mở từng van VAV (`damper` và `reheat`), tính `t_w_set` an toàn cho cả **Boiler lẫn ASHP** (`310 K` mặc định, chỉ tăng mượt khi tải lớn > 0.65), hạ áp suất bơm `dP ~ v_max^2` và tính lại `q_reheat` thực tế đưa về Kalman. |
| **`policy.py`** | `CleanEconomicMPCV7Policy` | `building_meta_data`, `obs` | Nhạc trưởng kết nối 5 bước trên thành một vòng `get_action(obs)` sạch sẽ, bất biến kích thước tòa nhà (chạy từ 12 vùng đến 104+ vùng không cần chỉnh tay). |

---

## 3. Phân tích 4 nguyên nhân khiến `v6` (`0.00991`) tụt hạng so với `v5` (`0.00981`) và cách `v7_clean` sửa dứt điểm

Sau khi phân tích mã nguồn simulator (`randomized_arrival_departure_occupancy.py`, `air_source_heat_pump.py`, `hot_water_system.py`, `scenario_generator.py`) và bóc tách log trên `atlanta_2` (10 ngày) + `fairbanks_7`:

1. **Holiday Gate quá gắt (`hol_steps = 2` ở `v6`)**
   - *Vấn đề:* Trong simulator, xác suất mỗi người đến văn phòng mỗi bước 5 phút từ `06:00–12:00` chỉ là $1/36$. Với các tòa nhà ít người ở tập test ẩn (ví dụ 20–30 vùng, ~1 người/vùng), xác suất 0 người ở lúc `06:05` (`step = 2`) lên tới ~18%–32%, khiến `v6` tắt nhầm cả ngày thường và chịu phạt comfort cực nặng.
   - *Cách `v7_clean` sửa:* Mở ngưỡng an toàn `hol_steps = 3` (nếu `>= 25` vùng) và `hol_steps = 4` (nếu `< 25` vùng).

2. **Preconditioning buổi sáng thứ Hai quá hung hãn (`precond_heat_max = 50 K/h`, `lag = 0.12h`, `lead = 2.5h`)**
   - *Vấn đề:* Trên `atlanta_2` ngày 7 (buổi sáng thứ Hai khi bình nước nóng đã nguội qua cuối tuần), `v6` trì hoãn sưởi tới sát giờ mở cửa do tin vào tốc độ `50 K/h`, khiến khi người vào phòng nhiệt độ chưa kịp lên và `w_prod_loss` tăng vọt **44 lần** (`0.00044` vs `0.00001` của `v5`).
   - *Cách `v7_clean` sửa:* Khôi phục thang dốc an toàn của `v5` (`precond_heat_rate = 20.0`, `precond_lag_hr = 0.17`, `precond_max_lead_hr = 1.25`).

3. **Tối ưu bình Boiler giả định cứng áp dụng nhầm cho tòa dùng bơm nhiệt điện (ASHP)**
   - *Vấn đề:* `v6` giả định HWS luôn có bình chứa Boiler dung tích `6.27 MJ/K` và đẩy `T_w` lên `350 K` khi `max_v_20 > 0.35`. Nhưng simulator có loại hệ thống **ASHP** (`air_source_heat_pump.py`) không có bình chứa nhiệt và có tổn thất vỏ ngoài gấp ~3 lần Boiler (`22.4 W/K` vs `7.3 W/K`), khiến `v6` lãng phí điện nặng trên các tòa ASHP ở tập ẩn.
   - *Cách `v7_clean` sửa:* Trở lại chiến lược an toàn chung cho cả Boiler lẫn ASHP (`310 K` nền, chỉ tăng mượt khi `max_v_20 > 0.65` hoặc thiếu nhiệt > `0.8 K`), kết hợp giảm áp suất bơm `dP ~ v_max^2`.

4. **Tắt KKT Terminal Coasting (`kkt_term_mult = 0.0`) và gán cứng `MAX_AHU_FLOW_M3S = 20.0`**
   - *Vấn đề:* `v6` vô hiệu hóa tắt sớm cuối ngày (`kkt_term_mult = 0.0`), bỏ phí tiết kiệm năng lượng 15–30 phút cuối chiều (`18:15–18:55`). Đồng thời `scenario_generator.py` tính lưu lượng AHU theo `2.0 * n_zones_per_ahu` chứ không cố định `20 m³/s`.
   - *Cách `v7_clean` sửa:* Khôi phục `kkt_term_mult = 0.90` (sử dụng quỹ đạo thả trôi từ **Kalman-6**) và bỏ hằng số gán cứng `20.0`.

---

## 4. Nâng cấp từ Literature trong `v8_paper_mpc` (kế thừa `v7_clean = 0.00969`)

Từ bộ tài liệu học thuật đã tra cứu (`/paper-lookup`), `smart_buildings/policies/v8_paper_mpc/` giữ nguyên cấu trúc 6 module sạch của `v7_clean` và bổ sung 4 cơ chế có chứng minh toán học & thực nghiệm ablation rõ ràng:

1. **Online System ID phân biệt Boiler vs ASHP (`PlantIdentifier`, Drgoňa et al. 2020):**
   - Theo dõi đáp ứng bậc giữa `hws_supply_water_temperature_sensor` và `hws_supply_water_temperature_setpoint` / lệnh vừa phát: nếu có trễ nhiệt dung bình chứa (`> 1.2 K`) mới kết luận là `Boiler Tank`; nếu bám tức thời (`< 0.25 K`) kết luận là `ASHP`.
   - **Bài học từ ablation trên `denver_7`:** Chỉ bật thu hoạch nhiệt bình Boiler khi thời tiết thực sự lạnh (`mean_oat < 282.0 K`) và giới hạn thời gian giữ nhiệt `precond` (`0.5–2.0h`) để không trữ nhiệt thừa vào những buổi sáng ôn hòa trước buổi trưa nắng.
2. **Tích lạnh gió tươi miễn phí buổi sáng (Drgoňa et al. 2020):**
   - Trước `11:45`, ở chế độ chỉ làm mát và `t_ret - t_out > 3.5 K`, thử dịch nhẹ ngưỡng trên tối đa `0.60 K` cho các vùng đang ấm lên — **chỉ chấp nhận khi `t_sa_actual >= t_mix - 0.05` (Chiller tắt 100%)** và hầu như không tăng áp suất quạt.
3. **KKT Terminal Value từng vùng cuối ngày (Arroyo et al. 2022):**
   - Trong `<= 40 phút` cuối trước `18:55`, kiểm tra riêng từng vùng bằng quỹ đạo thả trôi Kalman-6 trước khi kiểm tra cả AHU: vùng nào đủ ổn định sẽ nhả tải về `0` ngay mà không chờ vùng khác.
4. **Huber Innovation Clipping cho Kalman-6 + Lưu lượng AHU thực tế (Bünning et al. 2022):**
   - Chặn sai số cập nhật Kalman ở `±1.20 K` để tránh cú sốc cửa mở/người vào bất ngờ làm hỏng `P`, đồng thời đo tỷ lệ nghẽn lưu lượng thực từ `ahs_ahu_i_supply_air_flowrate_sensor`.
   - **Bài học từ ablation trên `building_0502/minneapolis_1`:** Thử nghiệm hạ tốc độ gia nhiệt sớm theo công thức lý thuyết làm bật precond quá sớm (+2.0% MAE); sau khi giữ nguyên thang `precond` an toàn của `v7_clean`, `v8_paper_mpc` vượt `v7_clean` trên tất cả các tập Check 2, `atlanta_2` 10 ngày, `fairbanks_7`, và tập OOD chưa từng thấy `val_data/`.

## 5. Nhánh ML/DL dựa trên Paper (`smart_buildings/policies/v9_pcnn_dpc/`)

Được xây dựng phía trên `v8_paper_mpc` (LB `0.00965`, Top 120) mà không chạm vào mã nguồn `v7_clean`/`v8_paper_mpc`, bổ sung 2 mô-đun học máy bất biến kích thước vùng (size-invariant per-zone) và chạy hoàn toàn bằng NumPy khi nộp offline trên Kaggle:

1. **`PCNNThermalResidual` (`pcnn_model.py` — Di Natale et al., 2022, Applied Energy):**
   - Dự đoán phần dư nhiệt động học phi tuyến theo từng vùng (`d -> 16 -> 1`), sử dụng trọng số ràng buộc không âm `softplus` cho các đặc trưng tác động vật lý (`dT_sa`, `dT_out`, `dQ_load`) nhằm đảm bảo đạo hàm riêng nhiệt luôn đơn điệu (`0/1000` vi phạm trong kiểm tra OOD).
   - **Phát hiện thực nghiệm ở Stage 1 (`train_v9_pcnn_dpc.py`):** Khi tách nghiêm ngặt không cho rò rỉ `val_data/`, `va_rmse` trên `denver_7 + fairbanks_7` giữ nguyên ở `0.06113` so với `0.06070` của Kalman-6 thuần; cổng kiểm định tự động đặt `w_pcnn = 0.0`, xác nhận nhận định của Bünning et al. (2022) rằng mạng nơ-ron nhiệt khó tổng quát hóa sang vỏ bọc tòa nhà chưa từng thấy chỉ sau vài ngày dữ liệu.

2. **`DPCControlHead` (`dpc_controller.py` — Differentiable Predictive Control: Drgoňa et al., 2021 & Chen et al., 2020 Gnu-RL):**
   - Mạng điều khiển gọn `10 -> 12 (tanh) -> 3 (tanh)` khởi tạo lớp cuối bằng 0, tinh chỉnh ngưỡng lưu lượng (`d_m_lo`, `d_m_hi`) và hệ số bù thoải mái (`d_gam`) trực tiếp qua lan truyền ngược giải tích chính xác qua mô hình nhiệt khả vi `H = 6` bước (`max_rel_err = 4.01e-05` so với sai phân hữu hạn).
   - **Bài học sửa lỗi suy biến L2 (L2 collapse):** Trọng số chính quy hóa ban đầu `l2 = 5e-3` lấn át gradient rollout bậc `O(1e-5)` làm `W1, W2 -> 0` (đầu ra hằng số). Sau khi chuẩn hóa thang loss `LOSS_SCALE = 1000.0`, giảm `l2 = 1e-6` và thêm nhiễu ngẫu nhiên không chệch `N(0, 0.035^2)` kèm ReLU từng đoạn trong mô hình rollout, mạng học được hành vi phụ thuộc trạng thái thực (`std = 0.0053 - 0.0100` trên holdout), hạ rollout loss holdout từ `0.157702 -> 0.143256`, và quét vòng kín trên `denver_7 + fairbanks_7` cải thiện đơn điệu từ `w=0.0: 0.002170` xuống `w=1.0: 0.002151` (`w_dpc = 1.0`).
   - **Kết quả kiểm thử toàn diện (`benchmark_v9.py`):** Vượt `v8_paper_mpc` trên Check 2 (`0.013660` vs `0.013684`), `fairbanks_7` (`0.005146` vs `0.005160`), và cả 2 kịch bản Unseen OOD `val_data/` (`0.008612` vs `0.008622`), đồng thời giảm khoảng một nửa `prod` và tỷ lệ vi phạm thoải mái `exc>0%` (`49.81% -> 24.74%` trên Check 2, `15.76% -> 10.56%` trên OOD `val_data/`). Trên Kaggle Public LB, `v9_pcnn_dpc` đạt **`0.00966`**, xác nhận nhận định rằng việc siết biên tiện nghi (chỉ chiếm ~0.7%–1.5% tổng loss) gây tăng nhẹ điện/carbon đa vùng ở AHU.

---

## 6. Nhánh tối ưu 99% Energy + Carbon (`smart_buildings/policies/v10_energy_mpc/`)

### 6.1. Động lực từ phân rã thành phần Reward
Ở mức `v8_paper_mpc` (`0.00965`) và `v9_pcnn_dpc` (`0.00966`), `w_prod_loss` chỉ còn chiếm `~0.7%–1.5%` tổng điểm; **`98.5%–99.3%` tổng loss đến từ chi phí năng lượng (`w_eng_loss`) và phát thải carbon (`w_carb_loss`)**. Do đó `v10_energy_mpc` được thiết kế với 4 cơ chế giả thuyết đánh trực tiếp vào tiêu thụ điện, gas và phát thải, tách riêng từng công tắc để kiểm chứng nhân quả bằng ablation chỉ trên `train_data/` (`experiments/ablate_v10.py`, **không dùng `val_data/`**).

### 6.2. Kết quả Ablation tách từng cơ chế trên `train_data/` (Zero `val_data/` leakage)

| Biến thể | Giả thuyết vật lý | Check 2 Mean vs `v8` (`0.013684`) | Quyết định |
| :--- | :--- | :---: | :--- |
| **`A_only`** | **Boiler khớp tải (`hws_boiler_v_target=0.86`) & xả bình cuối ngày (`1.0h` trước `18:55`)** | **`0.013659` (`-0.182%`)** (`fairbanks_1: -0.260%`) | **GIỮ LẠI** — cắt trực tiếp `e+c` từ `0.03815 -> 0.03803` trên `fairbanks_1` |
| `B1_only` | Mở rộng tích lạnh gió tươi sáng (`1.50 K`, gap `2.5 K`) | `0.013684` (`+0.000%`, `denver_7 +0.021%`) | **LOẠI BỎ** — trả về tham số an toàn `v8` (`0.60 K`, `3.5 K`) |
| `B2_only` | Pre-cool cơ học trước giờ cao điểm `12:00` TOU (`18->20¢/kWh`) | `0.013693` (`+0.065%`) | **LOẠI BỎ** — tổn thất dẫn nhiệt qua vỏ tường + điện quạt vượt phần chênh giá |
| `C_only` | Điều biến xung AHU khi tỷ lệ gió rảnh cao (`f_idle >= 0.30`) | `0.013691` (`+0.051%`, `denver_7 +2.653%`) | **LOẠI BỎ** — nạp sâu vào dải chết làm tăng tổn thất vỏ + quạt ở khí hậu ôn hòa |
| **`D_only`** | Mở rộng KKT terminal `16` bước + **giá điện cuối tuần `WEEKEND_PRICE_CENTS_KWH` (`dow >= 5`)** | `0.013684` (`denver_7 -0.024%`) | **CHỌN LỌC** — giữ sửa giá điện cuối tuần; hoàn nguyên `kkt_max_steps = 8` vì `16` bước làm `atlanta_2` tăng `+0.028%` |

Tinh chỉnh thêm ngưỡng của Cơ chế A (`AD_cand1`: `v_target=0.90, horizon=1.5h, harv=0.55` → `-0.144%`; `AD_cand2`: `0.92, 2.0h, 0.45` → `-0.045%`) xác nhận bộ gốc (`0.86, 1.0h, 0.75, 1.10`) cân bằng tốt nhất. Ngoài ra, phân tích phân bố loss theo khung giờ cho thấy `precond` chiếm **`9.63%` (`fairbanks_1`) – `12.09%` (`denver_7`)** tổng loss do `precond_lag_hr = 0.17` (10 phút) khiến tòa đạt ngưỡng từ `05:50` khi chưa có người:
- Thử `F2_kkt_fix` (bỏ `+1` ở `steps_left` KKT): `0.000%` (không tạo khác biệt) → bỏ.
- Thử `precond_lag_hr`: `0.00` tăng `+0.675%` (vào `06:05` chưa kịp nhiệt), `0.04 + rate=28` hòa `-0.008%` nhưng hại 3 khí hậu ấm; còn **`precond_lag_hr = 0.08` (5 phút)** cắt sạch bước chạy thừa `05:50–05:55` và đưa Check 2 Mean xuống **`0.013563` (`-0.886%`)**.

### 6.3. Kiểm chứng cuối cùng (`experiments/benchmark_v10.py`)
- **Check 0 & Check 1:** `forbidden=[]`, `nb_sync=True`, Bit Parity `diff=0.0/0` (200 bước); tốc độ 104 vùng `mean=3.735ms`, `p99=4.677ms`; `PlantIdentifier` nhận đúng `fairbanks_1(Boiler)=True`, `ASHP=False`.
- **Check 2 & Regression:** Thắng `v8_paper_mpc` trên `fairbanks_1` (`0.037830` vs `0.038251`, `-1.10%`), `phoenix_4` (`0.009735` vs `0.009758`, `-0.24%`), `denver_7` (`0.001001` vs `0.001046`, `-4.27%`), Check 2 Mean (`0.013563` vs `0.013684`, **`-0.886%`**), `atlanta_2` 10d (`0.002509` vs `0.002546`, **`-1.45%`**) và `fairbanks_7` 5d (`0.005056` vs `0.005160`, **`-2.02%`**).
- **Check 3 (Unseen OOD `val_data/`):** Thắng rõ trên cả hai tòa chưa từng thấy — `fairbanks_3` (`0.011078` vs `0.011126`) và `minneapolis_1` (`0.006075` vs `0.006119`), đưa **OOD Mean xuống `0.008577` vs `0.008622` (`-0.52%`)**.

---

## 7. Nhánh tinh chỉnh vật lý Boiler & Precond (`smart_buildings/policies/v12_physics_opt/`)

### 7.1. Phân tích nguyên nhân gốc trên `v10_energy_mpc`
Kiểm tra trực tiếp simulator trên `v10_energy_mpc` (`0.00964` Kaggle LB) cho thấy 2 điểm lãng phí năng lượng/carbon có thể xử lý an toàn không cần mô hình GPU nặng:
1. **Nạp bình Boiler quá mức vào ngày nghỉ & thời tiết ôn hòa (`fairbanks_1`, `denver_7`):** Trước khi nhận dạng được ngày nghỉ (`seen_occ_today == False`), Boiler vẫn tích nhiệt bình chứa lên sát `350 K` (`fairbanks_1`: `tw@18:55=[346.25, 310.05]`), đồng thời bỏ qua tối ưu `has_boiler_tank` trong dải `282 <= mean_oat < 285` và dùng `hrem` tối đa (~12.9h) khiến nước nóng dư cuối ngày ở `denver_7`.
2. **Dư biên gia nhiệt ngược chiều ở pha `precond` lạnh:** Khi `t_out < 285 K`, `v10` cộng thêm `ig_heat_margin = 0.15 K` trong pha `precond` ngay trước `06:00` khi nội nhiệt `+10 W/m²` và người dùng chuẩn bị vào.

### 7.2. Ablation trên `train_data/` (`experiments/ablate_v12.py`, Zero `val_data/` leakage)
- **Giữ lại 2 cơ chế thắng vật lý:**
  - `optimize_hws_v12` (`opt_modules.py`, `m_c_boiler_fix_enable=1.0`): Giới hạn `hrem = min(hrem, 0.25)` khi `not seen_occ_today`, mở rộng điều kiện chạy sang `mean_oat < 285.0 K`, và giới hạn `hrem = min(hrem, max(0.35, (284.0 - mean_oat) / 11.0 * 4.0))` khi `mean_oat > 273.0 K`.
  - `PhysicsOptMPCV12Policy` (`policy.py`, `m_c_fix_precond_heat=1.0`): Bỏ `ig_heat_margin = 0.15 K` khi `t_out < 285.0 K` trong `precond`.
- **Loại bỏ 4 thử nghiệm làm tệ hoặc hòa:** `A_idle_kkt` (`m_a_idle_kkt_mult=0.85`: Check 2 Mean `0.013563`, `denver_7 +0.025%`), `B_free_batch` (`m_b_free_batch_k=1.00`: `fairbanks_7 +6.024%`), `D_kkt_margins` (`margin_lo/hi=0.0, k_unc=0.015`: Check 2 Mean `+1.150%`), và `m_c_hol_steps_large=2` (`fairbanks_7 +5.977%` do nhận nhầm ngày nghỉ khi người vào lúc `06:10`, giữ nguyên `hol_steps=3`).

### 7.3. Kết quả kiểm chứng (`experiments/benchmark_v12.py`, so với `v10_energy_mpc`)
- **Check 0 & Check 1:** `forbidden=[]`, `nb_sync=True`, Bit Parity `diff=0.0/0` (200 bước trên `fairbanks_1` & `phoenix_4`); tốc độ 104 vùng `singapore_4`: `mean=7.794ms`, `p99=12.450ms`; `PlantIdentifier`: `fairbanks_1(Boiler)=True`, `ASHP=False`.
- **Check 2 & Regression:** Check 2 Mean cải thiện `0.013563 -> 0.013551` (`fairbanks_1: 0.037830 -> 0.037790`, `denver_7: 0.001001 -> 0.000994`, giữ nguyên `phoenix_4: 0.009735` và `singapore_4: 0.005685`); `atlanta_2` 10d `0.002509 -> 0.002504`; `fairbanks_7` 5d `0.005056 -> 0.005048`.
- **Check 3 (Unseen OOD `val_data/`, 5d):** Thắng trên cả 2 kịch bản chưa từng thấy — `fairbanks_3` (`0.011078 -> 0.011076`) và `minneapolis_1` (`0.006075 -> 0.006074`), đưa **OOD Mean xuống `0.008575` vs `0.008577`**.


---

## 8. Nhánh ML/RL dựa trên 4 bài báo (`smart_buildings/policies/v13_gnn_rl_mpc/`)

### 8.1. Nền tảng 4 bài báo khoa học (2020–2025)
1. **Yang, Gaidhane, Drgoňa et al. (*Energy and AI*, 2024)** — *Physics-constrained graph modeling for building thermal dynamics*: Khai thác trực tiếp bản đồ phòng `floor_plan`/`zone_map` (trước đây bỏ trống hoàn toàn trong `v7..v12`) để trích xuất đồ thị kề không gian 4-connected (`graph_builder.py`), tỉ lệ tường ngoại vi `ext_wall_ratio`, diện tích `area_m2` và ghép **Physics-Constrained Graph Kalman-7** (`a_nbr >= 0`, `thermal_gnn.py`).
2. **Garmendia et al. (CHESCA, *NeurIPS 2023 CityLearn 1st Place*) & Wang & Dong (2023/2024)**: Dự báo nhiệt độ ngoài trời theo chu kỳ ngày đêm `DiurnalOATForecaster` (Ridge 11 chiều đa chân trời `[+1h, +2h, +4h, +6h]`) và bộ lọc tồn tại hiện diện `OccupancySurvivalFilter` (`forecaster.py`).
3. **Berkes, Vakalis, Rolnick, Bengio (*ICML CO-BUILD*, 2025)** — *HVAC-GRACE*: Mạng Heterogeneous GNN bất biến kích thước tòa nhà (`models.py`: `ZoneEncoder 12->8`, truyền tin lân cận 1-hop `m_nbr_i`, tổng hợp hoán vị AHU `20` chiều và 3 đầu khởi tạo 0 là `eco_head`, `zone_head`, `plant_head`).
4. **Gros & Zanon (*IEEE TAC*, 2020)** — *Data-driven Economic NMPC using Reinforcement Learning*: Huấn luyện vòng kín trực tiếp trên simulator thật bằng **Antithetic OpenAI-ES** (`train_v13_gnn_rl_mpc.py`) kết hợp Common Random Numbers (tạo mới môi trường từng rollout + `del env; gc.collect()` để triệt tiêu nhiễu RNG `±4%` của occupancy/convection).

### 8.2. Kết quả từng giai đoạn huấn luyện & lọc cổng Holdout (`models/v13_gnn_rl_mpc_weights.json`, zero `val_data/` leakage)
- **Stage 1A (`DiurnalOATForecaster`, `69,835` train / `17,460` val trên 5 trạm train, cấm `minneapolis.csv`):** Val RMSE `[1.116, 1.728, 2.540, 3.099]` K so với Flat Persistence `[1.373, 2.322, 3.875, 5.071]` (`-38.9%` tại `+6h`).
- **Stage 1B (`FloorPlanGraphExtractor` + `Graph-Kalman-7`):** Khớp chính xác 39/39 vùng `denver_7` (`12.8 ms`, `max_area_rel_diff = 0.000000`) và 79/79 vùng `singapore_4` (`15.4 ms`, `max_area_rel_diff = 0.000000`). Trên holdout CRN `building_train_7`, `Graph-Kalman-7` (`0.003433`) kém hơn `Kalman-6` (`0.003428`, `+0.122%`), nên đặt `use_graph_kalman = False` nhưng giữ nguyên đặc trưng đồ thị kề làm đầu vào cho `HeteroGNNEcoPolicy`.
- **Stage 2 & Cổng lọc tách kênh (`building_train_7` + rào chắn Energy+Carbon + rào chắn 5 ngày Boiler `fairbanks_1`):**
  - Antithetic OpenAI-ES (`mode="local"`, `dim=70`, 3 thế hệ trên `building_train_8/{atlanta_1, phoenix_4}`) đạt `best_train_rel = -0.562%`.
  - Cổng lọc tách 5 kênh trên `building_train_7` (3 kịch bản, 576 bước, CRN `0%` nhiễu):
    - `alpha_eco`: `-0.010%` → tắt (`0.0`).
    - **`alpha_zone_cool = 0.5`**: **`b7_rel = -0.455%`** (`0.003428 -> 0.003413`) → **giữ `0.5`**.
    - `alpha_zone_heat`: làm tăng `eng+carb` trên `fairbanks_7` (`+0.179%` / `+0.321%`) → bị chặn (`0.0`).
    - `alpha_plant_precond = 0.5`: đạt `b7_rel = -1.185%`, `fb7_ec = -0.228%` trên 2 ngày, nhưng bị **rào chắn 5 ngày mùa đông Boiler (`building_train_1/fairbanks_1`)** chặn do `0.037830 > 0.037790` → đặt `0.0` (chờ train `--mode kaggle` có `fairbanks_8` để tái kiểm định).
    - `alpha_plant_hrem`: tắt (`0.0`).

### 8.3. Kiểm chứng đối đầu (`experiments/benchmark_v13.py`, so với `v12_physics_opt` & `v10_energy_mpc`)
- **Check 0 & Check 1:** `forbidden=[]`, `nb_sync=True`, Bit Parity `max_cont_diff=0.0`, `max_disc_diff=0` (200 bước trên `fairbanks_1` & `phoenix_4`); tòa 104 vùng `singapore_4`: `init_graph=32.7ms`, `step mean=9.145ms`, `p99=13.446ms`, `max=13.457ms`; `PlantID` `fairbanks_1(Boiler)=True`, `ASHP=False`.
- **Check 2 (4 khí hậu, 5d):** Check 2 Mean giảm xuống **`0.013541`** — vượt cả `v12_physics_opt` (`0.013551`, `-0.074%`) và `v10_energy_mpc` (`0.013563`, `-0.162%`), giảm `exc>0%` từ `50.53% -> 42.69%`; thắng nổi bật ở `phoenix_4` (`0.009735 -> 0.009718`, `-0.175%`) và `singapore_4` (`0.005685 -> 0.005649`, `-0.633%`). Trên các kịch bản sưởi Regression A/B: `atlanta_2` 10d `0.002510` vs `0.002504` (`+0.000006`), `fairbanks_7` 5d `0.005051` vs `0.005048` (`+0.000003`, vẫn vượt `v10` `0.005056`).
- **Check 3 (Unseen OOD `val_data/`, 5d):** Thắng trên **cả 2 kịch bản chưa từng thấy** — `building_0502/fairbanks_3` (`0.011076 -> 0.011074`) và `building_0502/minneapolis_1` (`0.006074 -> 0.006069`), đưa **OOD Mean xuống `0.008571` vs `0.008575` (`v12`) và `0.008577` (`v10`)**.
