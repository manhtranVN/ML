# NeurIPS 2026 Smart Buildings Competition — Nhóm UET (Mạnh & Phong)

Kho mã nguồn phát triển bộ điều khiển HVAC bất biến kích thước tòa nhà (**Zero-Shot Size-Invariant Economic MPC**) cho cuộc thi **NeurIPS 2026 Smart Buildings Foundation Model Competition** ([Kaggle](https://www.kaggle.com/competitions/neurips-2026-smart-buildings/)).

- **Thành viên nhóm:** Trần Đức Mạnh (`Manh Tran`), Phạm Tuấn Phong (`Pham Tuan Phong`) — UET.
- **Tài liệu gốc của BTC:** [docs/STARTER_KIT_README.md](docs/STARTER_KIT_README.md).
- **Giải thích kiến trúc chi tiết & nguyên nhân cải tiến:** [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 1. Cấu trúc kho mã nguồn & Trách nhiệm từng thành phần

Dự án được tổ chức tách bạch hoàn toàn **3 phần** rõ ràng:

```text
smart-buildings-2026/
├── smart_buildings/
│   ├── smart_control/              # Simulator & môi trường chuẩn của BTC (giữ nguyên)
│   ├── baselines/                  # Các policy mẫu của BTC (PID, BangBang, Fixed...)
│   └── policies/
│       ├── v7_clean/               # [1A] Bản nền module hóa (Kaggle LB: 0.00969, Rank #123)
│       ├── v8_paper_mpc/           # [1B] Bản MPC nâng cấp từ paper (Kaggle LB: 0.00965, Top 120)
│       │   ├── __init__.py         #     Export PaperEconomicMPCV8Policy
│       │   ├── constants.py        #     Hằng số vật lý + Boiler tank + tham số v8
│       │   ├── schedule.py         #     Giải mã giờ/thứ, Holiday Gate, Preconditioning an toàn
│       │   ├── thermal_id.py       #     Huber Kalman-6 ràng buộc dấu (Bünning 2022) + Smith Predictor
│       │   ├── ahu_mpc.py          #     1D AHU MPC + Tích lạnh sáng (Drgoňa 2020) + KKT từng vùng (Arroyo 2022)
│       │   ├── hws_opt.py          #     PlantIdentifier (Boiler vs ASHP, Drgoňa 2020) & tối ưu bơm dP
│       │   └── policy.py           #     Bộ điều phối chính PaperEconomicMPCV8Policy
│       ├── v9_pcnn_dpc/            # [1C] NHÁNH ML/DL TỪ PAPER (PCNN + Differentiable MPC)
│       │   ├── __init__.py         #     Export PCNNDPCPolicy
│       │   ├── pcnn_model.py       #     PCNNThermalResidual (Di Natale 2022, trọng số softplus đơn điệu)
│       │   ├── dpc_controller.py   #     DPCControlHead (Drgoňa 2021 / Chen 2020 Gnu-RL, 10->12->3)
│       │   └── policy.py           #     Bộ điều phối PCNNDPCPolicy (kế thừa backbone v8_paper_mpc)
│       ├── v10_energy_mpc/         # [1D] NHÁNH TỐI ƯU 99% ENERGY + CARBON (Boiler Drain + TOU Cuối tuần)
│       │   ├── __init__.py         #     Export EnergyOptimalMPCV10Policy
│       │   ├── constants.py        #     Bảng giá điện TOU ngày thường/cuối tuần (`dow >= 5`) + tham số v10
│       │   ├── schedule.py         #     Giải mã giờ/thứ, Holiday Gate, Preconditioning an toàn
│       │   ├── thermal_id.py       #     Huber Kalman-6 ràng buộc dấu + Smith Predictor
│       │   ├── ahu_mpc.py          #     Tối ưu 1D AHU + KKT từng vùng & toàn AHU
│       │   ├── hws_opt.py          #     PlantIdentifier + Boiler Demand-Matched Setpoint & Xả bình cuối ngày
│       │   └── policy.py           #     Bộ điều phối chính EnergyOptimalMPCV10Policy
│       ├── v11_world_model/        # [1E] NHÁNH WORLD MODEL + DIFFERENTIABLE POLICY (GPU KAGGLE)
│       │   ├── __init__.py         #     Export WorldModelResidualV11Policy & 3 residual heads
│       │   ├── models.py           #     DeepSets AHU/Precond/Boiler MLP (pure NumPy inference)
│       │   └── policy.py           #     WorldModelResidualV11Policy (kế thừa v10, fallback 0.0)
│       ├── v12_physics_opt/        # [1F] NHÁNH HOLIDAY-SAFE BOILER & PRECOND PHYSICS
│       │   ├── __init__.py         #     Export PhysicsOptMPCV12Policy
│       │   ├── opt_modules.py      #     optimize_hws_v12 (cổng holiday Boiler + mild-weather cap)
│       │   └── policy.py           #     PhysicsOptMPCV12Policy (bỏ +0.15K ig_heat_margin lúc precond)
│       ├── v13_gnn_rl_mpc/         # [1G] NHÁNH HETEROGENEOUS GNN + RL-MPC TỪ 4 PAPER (MỚI NHẤT)
│       │   ├── __init__.py         #     Export GNNRLMPCV13Policy
│       │   ├── graph_builder.py    #     Trích xuất đồ thị không gian 4-connected từ floor_plan/zone_map
│       │   ├── forecaster.py       #     DiurnalOATForecaster Ridge [+1h..+6h] + OccupancySurvivalFilter
│       │   ├── thermal_gnn.py      #     GeomThermalPriorMLP + Physics-Constrained Graph Kalman-7
│       │   ├── models.py           #     HeteroGNNEcoPolicy (1-hop Zone Message Passing + AHU Pooling)
│       │   └── policy.py           #     Bộ điều phối GNNRLMPCV13Policy (kế thừa backbone v12_physics_opt)
│       └── ...                     # Lịch sử phát triển v1 -> v6 (economic_mpc_v5.py, v6.py)
│
├── models/                         # Trọng số ML/DL nhẹ đã train (JSON, nạp pure-NumPy khi nộp offline)
│   ├── v9_pcnn_dpc_weights.json    #     Trọng số v9_pcnn_dpc (9,724 bytes, Zero leakage từ val_data/)
│   └── v13_gnn_rl_mpc_weights.json #     Trọng số Stage 1-2 & gate v13_gnn_rl_mpc (Zero val_data/ leakage)
│
├── kaggle/                         # Notebook train trên GPU Kaggle
│   ├── build_kaggle_v9_notebook.py #     Script sinh notebook PyTorch GPU (v9)
│   ├── train_v11_world_model.py    #     Pipeline PyTorch GPU: 3 World Model + H=12 Differentiable Policy
│   ├── build_kaggle_v11_notebook.py#     Đóng gói plug-and-play cho Kaggle GPU
│   ├── build_kaggle_v13_notebook.py#     Đóng gói huấn luyện mở rộng v13 (4 khí hậu, Kaggle CPU/GPU)
│   ├── SmartBuildings_v9_PCNN_DPC_PyTorch_Train.ipynb  # Train PyTorch v9
│   ├── SmartBuildings_v11_WorldModel_GPU_Train.ipynb   # Upload lên Kaggle GPU T4 x2 / P100
│   └── SmartBuildings_v13_RL_GNN_Train.ipynb           # Notebook train mở rộng v13 trên Kaggle
│
├── submissions/                    # [2] NOTEBOOK & SCRIPT NỘP BÀI KAGGLE (TÁCH RIÊNG)
│   ├── build_v7_submit.py          #     Đóng gói `v7_clean/` -> SmartBuildings_v7_Submit.ipynb
│   ├── build_v8_submit.py          #     Đóng gói `v8_paper_mpc/` -> SmartBuildings_v8_Submit.ipynb
│   ├── build_v9_submit.py          #     Đóng gói `v9_pcnn_dpc/` + JSON weights -> SmartBuildings_v9_Submit.ipynb
│   ├── build_v10_submit.py         #     Đóng gói `v10_energy_mpc/` -> SmartBuildings_v10_Submit.ipynb
│   ├── build_v11_submit.py         #     Đóng gói `v11_world_model/` + JSON weights GPU -> SmartBuildings_v11_Submit.ipynb
│   ├── build_v12_submit.py         #     Đóng gói `v12_physics_opt/` -> SmartBuildings_v12_Submit.ipynb
│   ├── build_v13_submit.py         #     Đóng gói `v13_gnn_rl_mpc/` + JSON -> SmartBuildings_v13_Submit.ipynb
│   ├── kaggle_submit_v7_loader.py  #     Script offline `v7_clean`
│   ├── kaggle_submit_v8_loader.py  #     Script offline `v8_paper_mpc` khớp bit-for-bit
│   ├── kaggle_submit_v9_loader.py  #     Script offline `v9_pcnn_dpc` khớp bit-for-bit
│   ├── kaggle_submit_v10_loader.py #     Script offline `v10_energy_mpc` khớp bit-for-bit
│   ├── kaggle_submit_v12_loader.py #     Script offline `v12_physics_opt` khớp bit-for-bit
│   ├── kaggle_submit_v13_loader.py #     Script offline `v13_gnn_rl_mpc` khớp bit-for-bit
│   ├── SmartBuildings_v7_Submit.ipynb  # Notebook nộp Kaggle bản `v7_clean` (0.00969)
│   ├── SmartBuildings_v8_Submit.ipynb  # Notebook nộp Kaggle bản `v8_paper_mpc` (0.00965, Top 120)
│   ├── SmartBuildings_v9_Submit.ipynb  # Notebook nộp Kaggle bản `v9_pcnn_dpc` (0.00966)
│   ├── SmartBuildings_v10_Submit.ipynb # Notebook nộp Kaggle bản `v10_energy_mpc` (0.00964)
│   ├── SmartBuildings_v12_Submit.ipynb # Notebook nộp Kaggle bản `v12_physics_opt`
│   └── SmartBuildings_v13_Submit.ipynb # Notebook nộp Kaggle bản mới nhất `v13_gnn_rl_mpc`
│
├── experiments/                    # [3] KỊCH BẢN KIỂM THỬ & SO SÁNH HIỆU NĂNG
│   ├── benchmark_v7.py             #     Kiểm thử `v7_clean` vs `v5`/`v6`
│   ├── benchmark_v8.py             #     Kiểm thử `v8_paper_mpc` vs `v7_clean` (+ PlantID + Unseen OOD)
│   ├── train_v9_pcnn_dpc.py        #     Huấn luyện PCNN + DPC thuần NumPy (không leakage `val_data/`)
│   ├── benchmark_v9.py             #     Kiểm thử `v9_pcnn_dpc` vs `v8_paper_mpc` (+ đơn điệu OOD)
│   ├── ablate_v10.py               #     Kiểm thử tách cơ chế `v10_energy_mpc` CHỈ trên `train_data/`
│   ├── benchmark_v10.py            #     Kiểm thử đối đầu `v10_energy_mpc` vs `v8_paper_mpc` (+ Unseen OOD)
│   ├── ablate_v12.py               #     Kiểm thử tách cơ chế `v12_physics_opt` CHỈ trên `train_data/`
│   ├── benchmark_v12.py            #     Kiểm thử đối đầu `v12_physics_opt` vs `v10_energy_mpc` (+ Unseen OOD)
│   ├── train_v13_gnn_rl_mpc.py     #     Huấn luyện Stage 1-2 & cổng lọc holdout `v13_gnn_rl_mpc`
│   └── benchmark_v13.py            #     Kiểm thử đối đầu `v13_gnn_rl_mpc` vs `v12` & `v10` (+ Unseen OOD)
├── kaggle/                         #     Pipeline huấn luyện co-training ML trên Kaggle (v3–v6)
├── report/                         #     Báo cáo học phần (`bao_cao_smart_buildings.md`) & biểu đồ
└── docs/                           #     Tài liệu kiến trúc & README gốc của BTC
```

### Bảng phân công trách nhiệm trong mã nguồn lõi (`smart_buildings/policies/v7_clean/`)

| File | Trách nhiệm chính |
| :--- | :--- |
| **`constants.py`** | Định nghĩa hằng số vật lý của VAV/AHU/HWS, bảng giá điện TOU + phát thải carbon theo giờ, bộ tham số an toàn `DEFAULT_V7_PARAMS`, và hàm ánh xạ giá trị vật lý sang không gian `[-1, 1]`. |
| **`schedule.py`** | Giải mã thời gian `(hour, dow)` sửa lỗi làm tròn float32 (`round()`), phát hiện ngày lễ Mỹ (`hol_steps` = 3 hoặc 4 theo số vùng), loại bỏ bước ảo `18:55`, tắt sớm khi nhân viên đã về hết sau `13:00`, và bật gia nhiệt trước (`precond`). |
| **`thermal_id.py`** | Chạy bộ lọc **Kalman-RLS 6 trạng thái** riêng cho từng VAV zone (`[b_z, a_wall, a_slab, c_out, d_0, d_ig]`), bù trễ 1 bước bằng **Smith Predictor**, và ước lượng độ bất định `sigma_z` từ hiệp phương sai `P`. |
| **`ahu_mpc.py`** | Quét tối ưu 1D tổ hợp `(T_set, r_cmd, P_k)` cho từng AHU theo hàm chi phí thực (điện + gas + comfort penalty, tự tận dụng 100% gió tươi khi trời mát), và kiểm tra **KKT Terminal Coasting** cuối ngày (`kkt_term_mult = 0.90`). |
| **`hws_opt.py`** | Tính độ mở từng van VAV (`damper`, `reheat`), tối ưu nhiệt độ nước nóng cấp `T_w` an toàn cho cả **Boiler** và **ASHP** (`310 K` nền, nâng mượt khi tải > 0.65), và giảm áp suất bơm biến tần theo quy luật `dP ~ v_max^2`. |
| **`policy.py`** | Nhạc trưởng kết nối 4 module trên thành vòng lặp 5 phút `CleanEconomicMPCV7Policy.get_action(obs)`, tự động thích nghi với bất kỳ tòa nhà nào từ metadata. |

---

## 2. Kết quả thực nghiệm & Tiến hóa qua các phiên bản

### A. Lịch sử điểm Kaggle Public Leaderboard (`v0` → `v8`, càng nhỏ càng tốt)

| Phiên bản | Kiến trúc | Kaggle Public Score | Ghi chú |
| :--- | :--- | :---: | :--- |
| `v0` | Starter Zero Policy | `0.41179` | Hành động 0 mặc định |
| `v1` | Adaptive Physics Heuristic | `0.06773` | Đóng/mở theo lịch & tải đơn giản |
| `v2` | Physics Inversion | `0.02046` | Nghịch đảo nhiệt 1 vùng |
| `v3` | Smith Predictor + Economizer + Kalman-3 | `0.01006` | Bù trễ 1 bước & gió tươi 100% |
| `v4` | Residual Physics + Multi-Horizon ML | `0.01003` | ML ngoại suy trên Kaggle GPU |
| `v5_physics` | Economic MPC + KKT + HWS Pump | `0.00981` | Kỷ lục cũ trước khi tái cấu trúc |
| `v5_ML` | Co-trained `v5` + Neural Head | `0.00984` | Ensemble Mạnh & Phong |
| `v6_ML` / `v6_physics` | Kalman-6 + Tank Harvest + `hol_steps=2` | `0.00991` | Tụt nhẹ trên hidden test do 4 lỗi ngoại suy (xem `docs/ARCHITECTURE.md`) |
| **`v7_clean`** | **Modular `v5` + Kalman-6 + 1D AHU + Fix 4 lỗi `v6`** | **`0.00969`** | Đạt Rank #123 — INT3405E2_HTK |
| **`v8_paper_mpc`** | **Nâng cấp `v7_clean` từ paper (Drgoňa 2020, Bünning 2022, Arroyo 2022)** | **`0.00965`** | Top 120 — INT3405E2_HTK |
| **`v9_pcnn_dpc`** | **Nhánh ML/DL (PCNN Di Natale 2022 + DPC Drgoňa 2021 / Chen 2020)** | **`0.00966`** | Giảm ~50% lỗi tiện nghi (`exc>0%`), nhưng tăng nhẹ điện/carbon đa vùng (+0.00001 vs v8) — chứng minh nút thắt nằm ở 99% energy+carbon |
| **`v10_energy_mpc`** | **Boiler Drain + TOU cuối tuần + `precond_lag_hr=0.08`** | **`0.00964`** | Giảm `-0.886%` Check 2 Mean, `-1.45%` `atlanta_2`, `-2.02%` `fairbanks_7`, **`-0.52%` OOD `val_data/` (`0.008577`)** |
| **`v12_physics_opt`** | **Cổng Boiler ngày nghỉ (`not seen_occ_today`) + Mở rộng/chặn horizon ôn hòa (`< 285 K`) + Bỏ `+0.15 K` `ig_heat_margin` lúc `precond`** | **`0.00963`** | **Đồng Best Kaggle Public LB (`-0.00001` vs `v10`)** — Check 2 Mean `0.013551`, `atlanta_2` `0.002504`, `fairbanks_7` `0.005048`, OOD `val_data/` `0.008575` |
| **`v13_gnn_rl_mpc`** | **Đồ thị không gian `floor_plan` + Ridge OAT `[+1h..+6h]` + `HeteroGNNEcoPolicy` RL-MPC Antithetic ES (4 paper 2020–2025) trên nền `v12`** | **`0.00963`** | **Đồng Best Kaggle Public LB** — Vượt `v12` trên cả Check 2 Mean (`0.013541`) lẫn Check 3 Unseen OOD `val_data/` (`0.008571`), thắng mạnh `singapore_4` (`-0.633%`) & `phoenix_4` (`-0.175%`) |

### 2F. Kiểm thử đối đầu & Học RL-MPC đa vùng `v13_gnn_rl_mpc` (`experiments/benchmark_v13.py`)

- **Kiến trúc ML & kiểm chứng tách cổng không rò rỉ `val_data/` (`experiments/train_v13_gnn_rl_mpc.py`):**
  1. **Stage 1A (`DiurnalOATForecaster`, CHESCA NeurIPS 2023 + Wang & Dong 2024):** Huấn luyện trên `69,835` mẫu và kiểm định trên `17,460` mẫu từ 5 trạm thời tiết huấn luyện (cấm tuyệt đối `minneapolis.csv`), đạt Val RMSE `(1h/2h/4h/6h) = [1.116, 1.728, 2.540, 3.099]` K so với Persistence `[1.373, 2.322, 3.875, 5.071]` (`-38.9%` tại `+6h`).
  2. **Stage 1B (`FloorPlanGraphExtractor` + `GeomThermalPriorMLP` + Graph Kalman-7, Yang & Drgoňa 2024):** Khôi phục chính xác đồ thị liền kề 4-connected từ `floor_plan`/`zone_map` (`0.000000` sai số diện tích trên 39 vùng `denver_7` và 79 vùng `singapore_4`). Kiểm chứng Common Random Numbers (CRN) trên `building_train_7` cho thấy `Graph-Kalman-7` (`0.003433`) tăng `+0.122%` so với `Kalman-6` (`0.003428`) nên tự động giữ `use_graph_kalman=False`, vẫn giữ đặc trưng đồ thị làm đầu vào cho GNN.
  3. **Stage 2 (`HeteroGNNEcoPolicy` Closed-Loop RL-MPC, HVAC-GRACE ICML 2025 + Gros & Zanon 2020):** Tối ưu vòng kín trực tiếp trên simulator thật bằng Antithetic OpenAI-ES (`best_train_rel = -0.562%` trên `building_train_8/{atlanta_1, phoenix_4}`), sau đó lọc tách kênh trên `building_train_7` kèm rào chắn Energy+Carbon & 5 ngày mùa đông Boiler (`building_train_1/fairbanks_1`): chỉ mở **`alpha_zone_cool = 0.5`** (`alpha_eco=0.0, alpha_zone_heat=0.0, alpha_plant_precond=0.0, alpha_plant_hrem=0.0`).

| Nhóm kiểm thử | `v10_energy_mpc` | `v12_physics_opt` | **`v13_gnn_rl_mpc`** | Ghi chú chính |
| :--- | :---: | :---: | :---: | :--- |
| Check 0 (AST / Sync / Parity) | — | Đạt 100% | **Đạt 100%** | `forbidden=[]`, `nb_sync=True`, `max_cont_diff=0.0`, `max_disc_diff=0` |
| Check 1 (`singapore_4` 104 zones) | — | `mean=7.794ms` | **`init=32.7ms, mean=9.145ms`** | `p99=13.446ms`, `fairbanks_1(Boiler)=True`, `ASHP=False` |
| Check 2 (`phoenix_4` / `singapore_4`, 5d) | `0.009735` / `0.005685` | `0.009735` / `0.005685` | **`0.009718` / `0.005649`** | **`-0.175%`** / **`-0.633%`** (`exc>0%` giảm `47.52%->30.40%` và `52.64%->41.60%`) |
| Check 2 (`fairbanks_1` / `denver_7`, 5d) | `0.037830` / `0.001001` | **`0.037790` / `0.000994`** | `0.037796` / `0.001002` | `eng+carb` giữ nguyên trên `fairbanks_1` (`0.01059 + 0.02707`) |
| **Check 2 Mean (4 khí hậu, 5d)** | `0.013563` | `0.013551` | **`0.013541`** | **Vượt `v12` (`-0.074%`) và `v10` (`-0.162%`)**; `exc>0%` `50.53%->42.69%` |
| Regression A (`atlanta_2`, 10d) | `0.002509` | **`0.002504`** | `0.002510` | `exc>0%` giảm `24.63%->21.06%`, `eng+carb` nhích nhẹ (`+0.000006` MAE) |
| Regression B (`fairbanks_7`, 5d) | `0.005056` | **`0.005048`** | `0.005051` | Vẫn vượt `v10`, `exc>0%` giảm `28.30%->25.24%` |
| Check 3 (`building_0502/fairbanks_3`, OOD) | `0.011078` | `0.011076` | **`0.011074`** | **Mức tốt nhất trên tòa OOD** |
| Check 3 (`building_0502/minneapolis_1`, OOD) | `0.006075` | `0.006074` | **`0.006069`** | **Mức tốt nhất trên trạm thời tiết chưa từng thấy** |
| **Unseen OOD Mean (`val_data/`, 5d)** | `0.008577` | `0.008575` | **`0.008571`** | **Thắng cả 2 kịch bản OOD (`-0.047%` vs `v12`), `exc>0%` `14.16%->13.12%`** |

### 2E. Kiểm thử đối đầu & Ablation `v12_physics_opt` vs `v10_energy_mpc` (`experiments/benchmark_v12.py`)

- **Kết quả ablation tách từng cơ chế trên `train_data/` (`experiments/ablate_v12.py`, zero `val_data/` leakage):**
  - **Giữ lại (2 cơ chế thắng vật lý):**
    1. **`optimize_hws_v12` (`m_c_boiler_fix_enable=1.0`):** Khống chế nạp bình Boiler vào ngày nghỉ khi `not seen_occ_today` (`hrem = min(hrem, 0.25)`), mở rộng điều kiện kích hoạt sang `mean_oat < 285.0 K`, và giới hạn horizon thời tiết ôn hòa `mean_oat > 273.0 K` theo `max(0.35, (284.0 - mean_oat) / 11.0 * 4.0)`.
    2. **Sửa `precond` lạnh (`m_c_fix_precond_heat=1.0`):** Gỡ bỏ `+0.15 K` `ig_heat_margin` ngược chiều khi `t_out < 285.0 K` trong pha gia nhiệt sớm trước `06:00`.
  - **Loại bỏ (ablation thực nghiệm gây hại/vô ích):** `A_idle_kkt` (`m_a_idle_kkt_mult=0.85`: Check 2 Mean `0.013563`, `denver_7 +0.025%`), `B_free_batch` (`m_b_free_batch_k=1.00`: làm quá lạnh `fairbanks_7 +6.024%`), `D_kkt_margins` (`margin_lo/hi=0.0, k_unc=0.015`: Check 2 Mean `+1.150%`), và `m_c_hol_steps_large=2` (nhận nhầm ngày nghỉ do người đến muộn `06:10` làm `fairbanks_7 +5.977%`, giữ nguyên ngưỡng an toàn `hol_steps=3`).

| Nhóm kiểm thử | `v10_energy_mpc` (MAE) | `v12_physics_opt` (MAE) | Kết quả chính |
| :--- | :---: | :---: | :--- |
| Check 0 (AST / Sync / Parity) | — | **Đạt 100%** | `forbidden=[]`, `nb_sync=True`, `max_cont_diff=0.0`, `max_disc_diff=0` |
| Check 1 (`singapore_4` 104 zones + PlantID) | — | **`mean=7.794ms`, `p99=12.450ms`** | `fairbanks_1(Boiler)=True`, `ASHP=False` |
| Check 2 (`fairbanks_1` / `denver_7`, 5d) | `0.037830` / `0.001001` | **`0.037790` / `0.000994`** | **`-0.104%`** / **`-0.716%`** (`phoenix_4`: `0.009735`, `singapore_4`: `0.005685`) |
| **Check 2 Mean (4 khí hậu, 5d)** | `0.013563` | **`0.013551`** | **`-0.086%`** (`e+c` giảm trên cả 2 vùng có tiết kiệm) |
| Regression A (`atlanta_2`, 10 ngày) | `0.002509` | **`0.002504`** | **`-0.190%`** (`eng=0.000866`, `carb=0.001607`) |
| Regression B (`fairbanks_7`, 5 ngày) | `0.005056` | **`0.005048`** | **`-0.161%`** (`eng=0.001337`, `carb=0.003609`, `prod=0.000101`) |
| **Unseen OOD Mean (`val_data/`, 5 ngày)** | `0.008577` | **`0.008575`** | **Thắng cả `fairbanks_3` (`0.011076` vs `0.011078`) và `minneapolis_1` (`0.006074` vs `0.006075`)** |

### 2D. Kiểm thử đối đầu & Ablation `v10_energy_mpc` vs `v8_paper_mpc` (`experiments/benchmark_v10.py`)

- **Kết quả ablation tách từng cơ chế trên `train_data/` (`experiments/ablate_v10.py`, zero `val_data/` leakage):**
  - **Giữ lại:** **Cơ chế A** (Boiler khớp tải `hws_boiler_v_target=0.86` + xả nhiệt tồn dư bình chứa `1.0h` cuối ngày → `-0.182%`), **giá điện cuối tuần** (`WEEKEND_PRICE_CENTS_KWH`), và **sửa `precond_lag_hr = 0.08` (lùi `precond` 5 phút, tránh chạy thừa lúc tòa trống `05:50–06:00`)** → tổng hợp kéo giảm **`-0.886%` Check 2 Mean** và **`-0.52%` Unseen OOD `val_data/`**.
  - **Loại bỏ (vật lý simulator chứng minh không có lợi):** **B1** mở rộng tích lạnh sáng (`0.000%`), **B2** pre-cool cơ học trước 12:00 TOU (`+0.065%`), **C** xung AHU (`+0.051%`), **D** nới KKT `16` bước (`+0.028%` `atlanta_2`), **KKT off-by-one** (`0.000%`), và `precond_lag_hr = 0.00` (`+0.675%` quá trễ).

| Nhóm kiểm thử | `v8_paper_mpc` (MAE) | `v10_energy_mpc` (MAE) | Kết quả chính |
| :--- | :---: | :---: | :--- |
| Check 0 (AST / Sync / Parity) | — | **Đạt 100%** | `forbidden=[]`, `nb_sync=True`, `max_cont_diff=0.0`, `max_disc_diff=0` |
| Check 1 (`singapore_4` 104 zones + PlantID) | — | **`mean=3.735ms`, `p99=4.677ms`** | `fairbanks_1(Boiler)=True`, `ASHP=False` |
| Check 2 (`fairbanks_1`, 5d) | `0.038251` (`e+c=0.038146`) | **`0.037830`** (`e+c=0.037690`) | **`-1.102%`** (giảm mạnh gas + carbon) |
| Check 2 (`phoenix_4` / `denver_7`, 5d) | `0.009758` / `0.001046` | **`0.009735` / `0.001001`** | **`-0.239%`** / **`-4.268%`** (`singapore_4`: `+0.074%`) |
| **Check 2 Mean (4 khí hậu, 5d)** | `0.013684` (`e+c=0.013621`) | **`0.013563`** (`e+c=0.013489`) | **`-0.886%`** |
| Regression A (`atlanta_2`, 10 ngày) | `0.002546` | **`0.002509`** | **`-1.45%`** (`eng` & `carb` đều giảm) |
| Regression B (`fairbanks_7`, 5 ngày) | `0.005160` | **`0.005056`** | **`-2.02%`** (`prod` giữ nguyên `0.00010`, `e+c` giảm mạnh) |
| **Unseen OOD Mean (`val_data/`, 5 ngày)** | `0.008622` | **`0.008577`** | **`-0.52%` — Thắng cả `fairbanks_3` (`0.011078`) và `minneapolis_1` (`0.006075`)** |

### 2C. Kiểm thử đối đầu `v9_pcnn_dpc` vs `v8_paper_mpc` (`experiments/benchmark_v9.py`)

| Nhóm kiểm thử | `v8_paper_mpc` (MAE) | `v9_pcnn_dpc` (MAE) | Kết quả chính |
| :--- | :---: | :---: | :--- |
| Check 0 (Đơn điệu / AST / Bit-parity) | — | **Đạt 100%** | `0/1000` vi phạm OOD, `forbidden=[]`, `diff=0.0/0` |
| Check 1 (`singapore_4` 104 zones, 100 steps) | — | **`mean=2.661ms`, `p99=3.443ms`** | Đáp ứng thời gian thực |
| Check 2 Mean (4 khí hậu, 5 ngày) | `0.013684` (`exc>0=49.81%`) | **`0.013660`** (`exc>0=24.74%`) | **v9 thắng** (`fairbanks_1`, `phoenix_4`, `singapore_4`; giảm 1/2 `prod` & `exc>0%`) |
| Regression A (`atlanta_2`, 10 ngày) | **`0.002546`** (`exc>0=23.72%`) | `0.002550` (`exc>0=12.64%`) | Tương đương (~0.15%), giảm gần 1/2 vi phạm nhiệt |
| Regression B (`fairbanks_7`, 5 ngày) | `0.005160` (`exc>0=27.49%`) | **`0.005146`** (`exc>0=13.02%`) | **v9 thắng** |
| **Unseen OOD Mean (`val_data/`, 5 ngày)** | `0.008622` (`exc>0=15.76%`) | **`0.008612`** (`exc>0=10.56%`) | **v9 thắng cả `fairbanks_3` (`0.011114`) và `minneapolis_1` (`0.006109`)** |

### B. Kiểm chứng đối đầu `v8_paper_mpc` vs `v7_clean` (`experiments/benchmark_v8.py`, 28/11/2026)

1. **Kiểm tra kỹ thuật & System ID (Check 0 & Check 1):**
   - **AST Purity & Sync:** chỉ import `['__future__', 'kaggle_evaluation', 'math', 'numpy', 're', 'typing']` (`forbidden = []`, `nb_sync = True`).
   - **Bit-for-Bit Parity (200 bước):** `max_cont_diff = 0.0`, `max_disc_diff = 0` trên `fairbanks_1` và `phoenix_4`.
   - **Tốc độ trên tòa 104 vùng (`singapore_4`):** `mean = 6.643 ms`, `p99 = 10.584 ms/bước` (`< 15 ms`).
   - **PlantIdentifier (`Drgoňa 2020`):** nhận dạng đúng `fairbanks_1 (Boiler) = True` và bài kiểm tra `ASHP tức thời = False`.

2. **Kết quả đối đầu trực tiếp (5 ngày = 1440 bước, riêng `atlanta_2` 10 ngày = 2880 bước):**

| Bộ kiểm thử | Kịch bản | `v7_clean` (`0.00969`) | **`v8_paper_mpc`** | Cải thiện |
| :--- | :--- | :---: | :---: | :---: |
| **Check 2** *(4 khí hậu)* | `building_train_1/fairbanks_1` | `0.038406` | **`0.038251`** | `-0.40%` |
| | `building_train_8/phoenix_4` | **`0.009755`** | `0.009758` | `~0.0%` *(giảm exc>0%)* |
| | `building_train_5/singapore_4` | `0.005681` | **`0.005681`** | `0.0%` *(giảm exc>0%)* |
| | `building_train_1/denver_7` | **`0.001027`** | `0.001046` | `+0.000019` |
| | **Trung bình Check 2** | `0.013717` | **`0.013684`** | **`-0.24%` (Thắng)** |
| **Regression A** *(10 ngày)* | `building_train_1/atlanta_2` (`d7=0.00000`) | `0.002561` | **`0.002546`** | **`-0.59%` (Thắng)** |
| **Regression B** *(5 ngày)* | `building_train_7/fairbanks_7` | `0.005185` | **`0.005160`** | **`-0.48%` (Thắng)** |
| **Check 3** *(Unseen `val_data/`)* | `building_0502/fairbanks_3` | `0.011204` | **`0.011126`** | **`-0.70%` (Thắng)** |
| | `building_0502/minneapolis_1` *(unseen station)* | `0.006140` | **`0.006119`** | **`-0.34%` (Thắng)** |
| | **Trung bình Unseen OOD** | `0.008672` | **`0.008622`** | **`-0.58%` (Thắng)** |

---

## 3. Hướng dẫn chạy nhanh (Quickstart)

### Cài đặt môi trường
```bash
uv venv .venv
.venv\Scripts\activate   # hoặc source .venv/bin/activate trên Linux/macOS
pip install -e .
```

### Đóng gói lại Notebook & Script nộp Kaggle từ code `v8_paper_mpc/`
Mỗi khi chỉnh sửa bất kỳ file nào trong `smart_buildings/policies/v8_paper_mpc/`, chạy:
```bash
python submissions/build_v8_submit.py
```
Lệnh này tự động cập nhật đồng bộ cả:
- `submissions/kaggle_submit_v8_loader.py`
- `submissions/SmartBuildings_v8_Submit.ipynb` (nộp trực tiếp lên Kaggle với `Internet = OFF`, `Accelerator = None`).

### Chạy lại toàn bộ kiểm thử & benchmark `v8_paper_mpc`
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe experiments\benchmark_v8.py
```

### Huấn luyện, đóng gói & benchmark nhánh ML/DL `v9_pcnn_dpc`
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe experiments\train_v9_pcnn_dpc.py
.venv\Scripts\python.exe submissions\build_v9_submit.py
.venv\Scripts\python.exe experiments\benchmark_v9.py --reuse-v8 results\benchmark_v8\summary.json
```

### Đóng gói, ablation & benchmark nhánh `v10_energy_mpc`
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe submissions\build_v10_submit.py
.venv\Scripts\python.exe experiments\benchmark_v10.py --reuse-v8 results\benchmark_v8\summary.json
```

### Huấn luyện `v11_world_model` trên Kaggle GPU (`T4 x2` / `P100`)
1. Upload notebook `kaggle/SmartBuildings_v11_WorldModel_GPU_Train.ipynb` lên Kaggle, bật **Internet = ON** và **Accelerator = GPU T4 x2** (hoặc `P100`), chạy **Save & Run All (Commit)**.
2. Tải output `/kaggle/working/SmartBuildings_v11_Submit.ipynb` (đã nhúng sẵn trọng số `trained_artifacts_v11_world_model.json`, kiểm chứng trên `building_train_7` và tắt `alpha=0` nếu không vượt `v10`) để nộp offline với **Internet = OFF**.
3. Nếu tải JSON về máy để tự đóng gói lại:
```powershell
.venv\Scripts\python.exe submissions\build_v11_submit.py --weights models\trained_artifacts_v11_world_model.json
```

### Đóng gói, ablation & benchmark nhánh `v12_physics_opt`
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe submissions\build_v12_submit.py
.venv\Scripts\python.exe experiments\ablate_v12.py
.venv\Scripts\python.exe experiments\benchmark_v12.py
```
Notebook nộp Kaggle bản `v12`: `submissions/SmartBuildings_v12_Submit.ipynb` (**Internet = OFF**, **Accelerator = None**).

### Huấn luyện, đóng gói & benchmark nhánh `v13_gnn_rl_mpc` (Mới nhất)
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe experiments\train_v13_gnn_rl_mpc.py --mode local --max-workers 2
.venv\Scripts\python.exe submissions\build_v13_submit.py
.venv\Scripts\python.exe experiments\benchmark_v13.py --reuse-v12 results\benchmark_v12\summary.json
```
- **Notebook nộp Kaggle trực tiếp (pure-NumPy, offline):** `submissions/SmartBuildings_v13_Submit.ipynb` (**Internet = OFF**, **Accelerator = None**).
- **Notebook train mở rộng trên Kaggle (`--mode kaggle`, 4 khí hậu, 10 thế hệ ES):** upload `kaggle/SmartBuildings_v13_RL_GNN_Train.ipynb` (**Internet = ON**, 4 vCPU).
