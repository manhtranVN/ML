"""Gói chính sách Heterogeneous GNN + RL-MPC (`v13_gnn_rl_mpc`)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .policy import GNNRLMPCV13Policy


def load_v13_artifacts(path: Path | str) -> dict[str, Any]:
    """Đọc file JSON trọng số đã huấn luyện cho `GNNRLMPCV13Policy`."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


__all__ = ["GNNRLMPCV13Policy", "load_v13_artifacts"]
