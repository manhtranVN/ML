"""Chính sách Multi-Building Graph Residual World-Model + Multi-Step MPC + GNN-RL (`v15_world_mpc`).

Kế thừa `GNNRLMPCV13Policy` (với nền `v12_physics_opt`, đồ thị `floor_plan`, Ridge OAT
`[+1h..+6h]`, `OccupancySurvivalFilter`, và `HeteroGNNEcoPolicy`), bổ sung:
- `GraphResidualWorldModel` (thuần NumPy 3 lớp `18 -> 32 -> 16 -> 2`): dự đoán sai số
  tích lũy `[1-bước, 6-bước]` của bộ lọc Kalman-6 để bù trực tiếp vào quỹ đạo thả trôi.
- `GNNWorldMPCPolicy` (4 đầu điều khiển GNN + World-Model khởi tạo lớp cuối = 0):
  `zone_margin_head`, `precond_head`, `ahu_eco_head`, `plant_head`.
- `plan_multistep_precond` & `should_multistep_coast`: tối ưu đa bước online kết hợp
  Kalman-6 LCB, dung tích bồn nước, lưu lượng thực tế và phần dư World Model.
"""

from .multi_step_mpc import plan_multistep_precond, should_multistep_coast
from .policy import V15_ALPHA_KEYS, WorldModelMPCV15Policy
from .world_model import (
    GNN_ECO_HID,
    GNN_ECO_IN,
    GNN_PLANT_HID,
    GNN_PLANT_IN,
    GNN_PRE_HID,
    GNN_ZONE_HID,
    GNN_ZONE_IN,
    WM_HID1,
    WM_HID2,
    WM_IN_DIM,
    WM_OUT_DIM,
    WM_SCALES,
    GNNWorldMPCPolicy,
    GraphResidualWorldModel,
    build_ahu_eco_features,
    build_plant_features,
    build_wm_ctx_features,
    build_wm_zone_features,
)

__all__ = [
    "WM_IN_DIM",
    "WM_HID1",
    "WM_HID2",
    "WM_OUT_DIM",
    "WM_SCALES",
    "GNN_ZONE_IN",
    "GNN_ZONE_HID",
    "GNN_PRE_HID",
    "GNN_ECO_IN",
    "GNN_ECO_HID",
    "GNN_PLANT_IN",
    "GNN_PLANT_HID",
    "V15_ALPHA_KEYS",
    "GraphResidualWorldModel",
    "GNNWorldMPCPolicy",
    "WorldModelMPCV15Policy",
    "build_wm_zone_features",
    "build_wm_ctx_features",
    "build_ahu_eco_features",
    "build_plant_features",
    "plan_multistep_precond",
    "should_multistep_coast",
]
