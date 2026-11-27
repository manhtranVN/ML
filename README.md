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
│       ├── v7_clean/               # [1] MÃ NGUỒN ĐIỀU KHIỂN LÕI (MODULAR v7_clean)
│       │   ├── __init__.py         #     Export CleanEconomicMPCV7Policy
│       │   ├── constants.py        #     Hằng số vật lý, bảng giá TOU/carbon, hàm chuẩn hóa
│       │   ├── schedule.py         #     Giải mã giờ/thứ, cổng Holiday/Về sớm, Preconditioning
│       │   ├── thermal_id.py       #     Bộ lọc Kalman-RLS 6 trạng thái + Smith Predictor
│       │   ├── ahu_mpc.py          #     Tối ưu kinh tế 1D AHU (Economizer/Chiller/Quạt) & KKT
│       │   ├── hws_opt.py          #     Điều phối van VAV, nước nóng HWS (Boiler/ASHP) & bơm dP
│       │   └── policy.py           #     Bộ điều phối chính CleanEconomicMPCV7Policy
│       └── ...                     # Lịch sử phát triển v1 -> v6 (economic_mpc_v5.py, v6.py)
│
├── submissions/                    # [2] NOTEBOOK & SCRIPT NỘP BÀI KAGGLE (TÁCH RIÊNG)
│   ├── build_v7_submit.py          #     Script tự động gom `v7_clean/` -> file nộp Kaggle
│   ├── kaggle_submit_v7_loader.py  #     Script offline thuần NumPy khớp bit-for-bit với `v7_clean/`
│   └── SmartBuildings_v7_Submit.ipynb  # Notebook Kaggle hoàn chỉnh (Internet OFF, Accelerator None)
│
├── experiments/                    # [3] KỊCH BẢN KIỂM THỬ & SO SÁNH HIỆU NĂNG
│   └── benchmark_v7.py             #     Kiểm tra AST purity, Bit parity, 104z latency & benchmark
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

### A. Lịch sử điểm Kaggle Public Leaderboard (`v0` → `v6`, càng nhỏ càng tốt)

| Phiên bản | Kiến trúc | Kaggle Public Score | Ghi chú |
| :--- | :--- | :---: | :--- |
| `v0` | Starter Zero Policy | `0.41179` | Hành động 0 mặc định |
| `v1` | Adaptive Physics Heuristic | `0.06773` | Đóng/mở theo lịch & tải đơn giản |
| `v2` | Physics Inversion | `0.02046` | Nghịch đảo nhiệt 1 vùng |
| `v3` | Smith Predictor + Economizer + Kalman-3 | `0.01006` | Bù trễ 1 bước & gió tươi 100% |
| `v4` | Residual Physics + Multi-Horizon ML | `0.01003` | ML ngoại suy trên Kaggle GPU |
| **`v5_physics`** | **Economic MPC + KKT + HWS Pump** | **`0.00981`** | **Best Kaggle Public LB hiện tại** |
| `v5_ML` | Co-trained `v5` + Neural Head | `0.00984` | Ensemble Mạnh & Phong |
| `v6_ML` / `v6_physics` | Kalman-6 + Tank Harvest + `hol_steps=2` | `0.00991` | Tụt nhẹ trên hidden test do 4 lỗi ngoại suy (xem `docs/ARCHITECTURE.md`) |
| **`v7_clean`** | **Modular `v5` + Kalman-6 + 1D AHU + Fix 4 lỗi `v6`** | *Chờ nộp Kaggle* | Code sạch 6 module, khớp bit-for-bit với notebook nộp bài |

### B. Kiểm chứng đối đầu nội bộ (`experiments/benchmark_v7.py`, chạy ngày 27/11/2026)

1. **Kiểm tra kỹ thuật (Check 0 & Check 1):**
   - **AST Purity:** chỉ dùng stdlib (`math`, `re`, `typing`) + `numpy` + `kaggle_evaluation` (`forbidden = []`, đồng bộ 100% giữa `.py` và `.ipynb`).
   - **Bit-for-Bit Parity (200 bước):** `max_cont_diff = 0.0`, `max_disc_diff = 0` trên `fairbanks_1` và `phoenix_4`.
   - **Tốc độ trên tòa 104 vùng (`singapore_4`, 79 vùng có sensor):** `mean = 3.869 ms/bước`, `p99 = 4.624 ms/bước` (`< 15 ms`).

2. **Check 2 — Trung bình 4 kịch bản khí hậu đa dạng (5 ngày = 1440 bước/kịch bản):**

| Policy | Mean `MAE_zero` | `w_prod_loss` | `w_eng_loss` | `w_carb_loss` | `exc>0%` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `v5_physics` | `0.014019` | `0.00031` | `0.00601` | `0.00770` | `44.80%` |
| `v6_physics` | `0.013555` | `0.00013` | `0.00588` | `0.00754` | `68.49%` |
| **`v7_clean`** | **`0.013717`** | **`0.00006`** | `0.00598` | `0.00767` | `49.88%` |

- Trong đó **`v7_clean`** đứng đầu cả `v5` lẫn `v6` trên `building_train_8/phoenix_4` (`0.009755` vs `0.010108`/`0.009800`) và `building_train_5/singapore_4` (`0.005681` vs `0.005830`/`0.005738`).

3. **Kiểm tra sửa 2 lỗi hồi quy nặng của `v6`:**
   - **`building_train_1/atlanta_2` (10 ngày = 2880 bước):** `v7_clean` đạt `MAE = 0.002561` (**-6.8%** so với `v5` `0.002749`), `w_prod_loss = 0.00002` (giảm 7 lần so với `v5` `0.00014`), `exc>0 = 25.46%`, và **ngày 7 (`d7 = 0.00000`)** đã triệt tiêu hoàn toàn spike buổi sáng thứ Hai của `v6` (`0.00008`).
   - **`building_train_7/fairbanks_7` (5 ngày = 1440 bước):** `v7_clean` đạt `MAE = 0.005185` (vượt **cả `v5` `0.005378` lẫn `v6` `0.005415`**), giảm `w_prod_loss` xuống `0.00010` (thấp hơn **5.5 lần** so với `v6` `0.00055` và **2.9 lần** so với `v5` `0.00029`).

---

## 3. Hướng dẫn chạy nhanh (Quickstart)

### Cài đặt môi trường
```bash
uv venv .venv
.venv\Scripts\activate   # hoặc source .venv/bin/activate trên Linux/macOS
pip install -e .
```

### Đóng gói lại Notebook & Script nộp Kaggle từ code `v7_clean/`
Mỗi khi chỉnh sửa bất kỳ file nào trong `smart_buildings/policies/v7_clean/`, chạy:
```bash
python submissions/build_v7_submit.py
```
Lệnh này tự động cập nhật đồng bộ cả:
- `submissions/kaggle_submit_v7_loader.py`
- `submissions/SmartBuildings_v7_Submit.ipynb` (đây là notebook dùng để upload/nộp trực tiếp lên Kaggle với `Internet = OFF`, `Accelerator = None`).

### Chạy lại toàn bộ kiểm thử & benchmark `v7_clean`
```powershell
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; $env:NUMEXPR_NUM_THREADS='1'; $env:NUMBA_NUM_THREADS='1'
.venv\Scripts\python.exe experiments\benchmark_v7.py
```
