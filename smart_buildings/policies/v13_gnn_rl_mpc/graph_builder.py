"""Trích xuất đồ thị không gian & vật lý tòa nhà thuần NumPy từ `floor_plan` / `zone_map` (`v13_gnn_rl_mpc`).

Cơ sở khoa học:
- Yang, Gaidhane, Drgoňa et al. (*Energy and AI*, 2024): mô hình hóa tòa nhà thành đồ thị
  có hướng/vô hướng giữa các vùng kề vách ngăn để tính truyền nhiệt xuyên tường.
- Berkes, Vakalis, Rolnick, Bengio (*ICML CO-BUILD*, 2025, HVAC-GRACE): trích xuất đặc trưng
  hình học bất biến kích thước tòa nhà (diện tích vùng, tỷ lệ tường ngoài, bậc lân cận).

Chạy hoàn toàn bằng NumPy (không cần OpenCV/SciPy khi nộp Kaggle offline) và khớp thứ tự
thành phần liên thông 4 hướng (`room_1..room_N`) theo đúng `building_utils.py`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np


def _find(parent: list[int], x: int) -> int:
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x


def _union(parent: list[int], a: int, b: int) -> None:
    ra, rb = _find(parent, a), _find(parent, b)
    if ra == rb:
        return
    if ra < rb:
        parent[rb] = ra
    else:
        parent[ra] = rb


def _label_interior_components_numpy(interior_mask: np.ndarray) -> tuple[np.ndarray, int]:
    """Gán nhãn thành phần liên thông 4 hướng bằng Run-Length Union-Find (khớp row-major `cv2`)."""
    h, w = interior_mask.shape
    m_u8 = np.ascontiguousarray(interior_mask, dtype=np.uint8)
    padded = np.zeros((h, w + 2), dtype=np.uint8)
    padded[:, 1:-1] = m_u8
    diffs = np.diff(padded, axis=1)

    runs_per_row: list[list[tuple[int, int, int]]] = [[] for _ in range(h)]
    parent: list[int] = []

    rs_all, cs_all = np.nonzero(diffs == 1)
    _, ce_all = np.nonzero(diffs == 255)  # uint8 wrap-around: 0 - 1 == 255

    prev_runs: list[tuple[int, int, int]] = []
    n_runs = int(len(rs_all))
    idx = 0
    for r in range(h):
        cur_runs: list[tuple[int, int, int]] = []
        while idx < n_runs and int(rs_all[idx]) == r:
            rid = len(parent)
            parent.append(rid)
            cur_runs.append((int(cs_all[idx]), int(ce_all[idx]), rid))
            idx += 1

        if cur_runs and prev_runs:
            i, j = 0, 0
            na, nb = len(prev_runs), len(cur_runs)
            while i < na and j < nb:
                s1, e1, id1 = prev_runs[i]
                s2, e2, id2 = cur_runs[j]
                if s1 < e2 and s2 < e1:
                    _union(parent, id1, id2)
                if e1 <= e2:
                    i += 1
                else:
                    j += 1

        runs_per_row[r] = cur_runs
        prev_runs = cur_runs

    root_to_label: dict[int, int] = {}
    next_label = 1
    labels = np.zeros((h, w), dtype=np.int32)
    for r in range(h):
        for c_s, c_e, rid in runs_per_row[r]:
            rt = _find(parent, rid)
            lbl = root_to_label.get(rt)
            if lbl is None:
                lbl = next_label
                root_to_label[rt] = lbl
                next_label += 1
            labels[r, c_s:c_e] = lbl

    return labels, next_label - 1


def extract_building_graph(
    floor_plan: np.ndarray | None,
    zone_map: np.ndarray | None,
    ahu_zone_assignments: Mapping[str, Sequence[str]],
) -> dict[str, Any]:
    """Trích xuất đồ thị không gian `Zone<->Zone` + hình học cho tất cả `VAV_k`."""
    ordered_vavs: list[str] = []
    room_to_vav: dict[str, str] = {}
    for ahu_id in sorted(ahu_zone_assignments.keys()):
        for room_name in ahu_zone_assignments[ahu_id]:
            vav_id = room_name.replace("room_", "VAV_")
            ordered_vavs.append(vav_id)
            room_to_vav[room_name] = vav_id

    if zone_map is None and floor_plan is not None:
        zone_map = floor_plan

    if zone_map is None or not isinstance(zone_map, np.ndarray) or zone_map.ndim != 2:
        return _fallback_graph(ahu_zone_assignments)

    zmap = np.asarray(zone_map)
    # Tái lập guarantee_air_padding_in_frame nhẹ nếu biên chưa phải không khí ngoài trời (=2)
    need_pad_top = not bool(np.all(zmap[0, :] == 2))
    need_pad_bot = not bool(np.all(zmap[-1, :] == 2))
    need_pad_left = not bool(np.all(zmap[:, 0] == 2))
    need_pad_right = not bool(np.all(zmap[:, -1] == 2))
    if need_pad_top or need_pad_bot or need_pad_left or need_pad_right:
        zmap = np.pad(
            zmap,
            ((1 if need_pad_top else 0, 1 if need_pad_bot else 0), (1 if need_pad_left else 0, 1 if need_pad_right else 0)),
            mode="constant",
            constant_values=2,
        )

    interior_mask = zmap == 0
    labels, n_comp = _label_interior_components_numpy(interior_mask)
    if n_comp <= 0:
        return _fallback_graph(ahu_zone_assignments)

    counts = np.bincount(labels.ravel(), minlength=n_comp + 1)
    ext_mask = zmap == 2

    # Vách ngăn tường ngoài dày ~2 CV hoặc tường trong dày ~1-2 CV; kiểm tra lân cận trong dải 1..3 bước
    ext_near = np.zeros_like(interior_mask, dtype=bool)
    wall_zone = np.zeros_like(interior_mask, dtype=bool)
    for shift in (1, 2):
        ext_near[shift:, :] |= ext_mask[:-shift, :]
        ext_near[:-shift, :] |= ext_mask[shift:, :]
        ext_near[:, shift:] |= ext_mask[:, :-shift]
        ext_near[:, :-shift] |= ext_mask[:, shift:]

    wall_mask = zmap == 1
    for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        sr = slice(max(0, dr), labels.shape[0] + min(0, dr))
        sc = slice(max(0, dc), labels.shape[1] + min(0, dc))
        tr = slice(max(0, -dr), labels.shape[0] - max(0, dr))
        tc = slice(max(0, -dc), labels.shape[1] - max(0, dc))
        wall_zone[tr, tc] |= interior_mask[tr, tc] & (wall_mask[sr, sc] | ext_mask[sr, sc])

    ext_boundary_pix = interior_mask & ext_near
    ext_counts = np.bincount(labels[ext_boundary_pix], minlength=n_comp + 1)
    wall_counts = np.bincount(labels[wall_zone], minlength=n_comp + 1)

    # Tìm cặp phòng lân cận qua vách ngăn (bước 2 hoặc 3 ô dọc/ngang, qua các ô != 0)
    adj_counts: dict[tuple[int, int], int] = {}
    base_scale = int(n_comp + 1)
    for gap in (2, 3):
        # Dọc
        a = labels[:-gap, :]
        b = labels[gap:, :]
        mid_ok = labels[1 : labels.shape[0] - gap + 1, :] == 0
        if gap == 3:
            mid_ok &= labels[2 : labels.shape[0] - 1, :] == 0
        valid = (a > 0) & (b > 0) & (a != b) & mid_ok
        if np.any(valid):
            pairs = a[valid].astype(np.int64) * base_scale + b[valid].astype(np.int64)
            u_p, u_c = np.unique(pairs, return_counts=True)
            for p_val, c_val in zip(u_p, u_c):
                u_i, v_i = int(p_val // base_scale), int(p_val % base_scale)
                adj_counts[(u_i, v_i)] = adj_counts.get((u_i, v_i), 0) + int(c_val)
                adj_counts[(v_i, u_i)] = adj_counts.get((v_i, u_i), 0) + int(c_val)
        # Ngang
        a = labels[:, :-gap]
        b = labels[:, gap:]
        mid_ok = labels[:, 1 : labels.shape[1] - gap + 1] == 0
        if gap == 3:
            mid_ok &= labels[:, 2 : labels.shape[1] - 1] == 0
        valid = (a > 0) & (b > 0) & (a != b) & mid_ok
        if np.any(valid):
            pairs = a[valid].astype(np.int64) * base_scale + b[valid].astype(np.int64)
            u_p, u_c = np.unique(pairs, return_counts=True)
            for p_val, c_val in zip(u_p, u_c):
                u_i, v_i = int(p_val // base_scale), int(p_val % base_scale)
                adj_counts[(u_i, v_i)] = adj_counts.get((u_i, v_i), 0) + int(c_val)
                adj_counts[(v_i, u_i)] = adj_counts.get((v_i, u_i), 0) + int(c_val)

    # Diện tích chuẩn: 1 CV mặc định 0.2m x 0.2m = 0.04 m^2
    all_areas = [max(1, int(counts[k])) * 0.04 for k in range(1, n_comp + 1)]
    med_area = float(np.median(all_areas)) if all_areas else 25.0

    # Xây adjacency dict per comp id -> VAV id
    comp_neighbors: dict[int, dict[str, float]] = {k: {} for k in range(1, n_comp + 1)}
    raw_by_src: dict[int, dict[int, float]] = {k: {} for k in range(1, n_comp + 1)}
    for (u_i, v_i), cnt in adj_counts.items():
        if f"room_{v_i}" in room_to_vav:
            raw_by_src[u_i][v_i] = float(cnt)

    zones_info: dict[str, dict[str, Any]] = {}
    for comp_id in range(1, n_comp + 1):
        rname = f"room_{comp_id}"
        if rname not in room_to_vav:
            continue
        vid = room_to_vav[rname]
        area_m2 = max(1.0, float(counts[comp_id]) * 0.04)
        w_tot = max(float(wall_counts[comp_id]), 1.0)
        ext_ratio = min(1.0, max(0.0, float(ext_counts[comp_id]) / w_tot))

        nbr_raw = raw_by_src.get(comp_id, {})
        nbr_sum = sum(nbr_raw.values())
        nbr_weights: dict[str, float] = {}
        if nbr_sum > 0.0:
            for nb_c, val in nbr_raw.items():
                nbr_weights[room_to_vav[f"room_{nb_c}"]] = val / nbr_sum

        zones_info[vid] = {
            "area_m2": area_m2,
            "area_rel": area_m2 / max(med_area, 1e-6),
            "ext_wall_ratio": ext_ratio,
            "nbr_degree": len(nbr_weights),
            "nbr_weights": nbr_weights,
        }

    # Bổ sung fallback an toàn cho VAV nếu chưa khớp số thành phần
    for vid in ordered_vavs:
        if vid not in zones_info:
            zones_info[vid] = {
                "area_m2": med_area,
                "area_rel": 1.0,
                "ext_wall_ratio": 0.4,
                "nbr_degree": 0,
                "nbr_weights": {},
            }

    return {"has_spatial_graph": True, "n_components": n_comp, "med_area_m2": med_area, "zones": zones_info}


def _fallback_graph(ahu_zone_assignments: Mapping[str, Sequence[str]]) -> dict[str, Any]:
    zones_info: dict[str, dict[str, Any]] = {}
    for ahu_id in sorted(ahu_zone_assignments.keys()):
        rooms = list(ahu_zone_assignments[ahu_id])
        vids = [r.replace("room_", "VAV_") for r in rooms]
        n_v = len(vids)
        for v in vids:
            nbrs = {o: 1.0 / max(n_v - 1, 1) for o in vids if o != v}
            zones_info[v] = {
                "area_m2": 25.0,
                "area_rel": 1.0,
                "ext_wall_ratio": 0.4,
                "nbr_degree": len(nbrs),
                "nbr_weights": nbrs,
            }
    return {"has_spatial_graph": False, "n_components": len(zones_info), "med_area_m2": 25.0, "zones": zones_info}
