"""CP5 · Thời gian (slide 41–50, 52).

Mỗi điểm LiDAR được đo lúc t_point = scan_stamp − tau + t_rel. Driver gắn scan_stamp lúc nhận dữ liệu,
nên scan_stamp trễ hơn thời điểm bắt đầu thật của vòng quét một khoảng tau; tau là đại lượng cần tìm.
Camera đo lúc t_meas (giữa lúc phơi sáng).
odom: dict các mảng t, x, y, yaw (100 Hz) là pose của {B} trong {W}.
"""
from __future__ import annotations

import numpy as np

from lib.metrics import line_rms
from lib.poles import scan_centers

from . import camera, frames


class ExtrapolationError(ValueError):
    """Thời điểm truy vấn nằm ngoài khoảng có dữ liệu pose (không ngoại suy, giống tf2)."""


def interp_pose(t_query, odom: dict):
    """Pose (x, y, yaw) của robot tại t_query (vô hướng hoặc mảng), nội suy tuyến tính theo timestamp.

    Phải unwrap yaw (np.unwrap) trước khi nội suy, để góc không bị nhảy 2π khi đi qua ±π.
    Ném ExtrapolationError nếu có t_query ngoài [odom["t"][0], odom["t"][-1]].
    Trả ba mảng cùng hình dạng với t_query.
    Ví dụ (slide 45): x = 1,00 tại 2,20 s; 1,30 tại 2,40 s → x(2,30) = 1,15.
    """
    t = np.asarray(odom["t"], dtype=float)
    query = np.asarray(t_query, dtype=float)
    if np.any((query < t[0]) | (query > t[-1])):
        raise ExtrapolationError(f"Timestamp nằm ngoài khoảng odom [{t[0]}, {t[-1]}] s")
    return (
        np.interp(query, t, odom["x"]),
        np.interp(query, t, odom["y"]),
        np.interp(query, t, np.unwrap(odom["yaw"])),
    )


def _body_pose(t, odom):
    x, y, yaw = interp_pose(t, odom)
    return lib_rot_z_batch(yaw), np.column_stack((x, y, np.zeros_like(x)))


def _lidar_to_world(points_L, t_point, calib, odom):
    points_B = frames.transform(calib["T_B_L"], points_L)
    rotation, translation = _body_pose(t_point, odom)
    return np.einsum("nij,nj->ni", rotation, points_B) + translation


def _world_to_body(points_W, t, odom):
    rotation, translation = _body_pose(t, odom)
    return np.einsum("nji,nj->ni", rotation, points_W - translation)


def project_center_at_camera_time(c_L, t_point, t_cam, calib: dict, odom: dict) -> np.ndarray:
    """Chuỗi slide 49 cho N tâm cọc: {L} lúc t_point → {B} → {W} (pose lúc t_point) → {B} (pose lúc t_cam)
    → {C} → pixel. Trả uv (N, 2).

    c_L (N, 3); t_point, t_cam (N,). Dùng interp_pose, frames.transform, frames.inv_T, camera.project.
    Pose của {B} trong {W} ở thời điểm t là: p_W = rot_z(yaw)·p_B + (x, y, 0); chiều ngược lại
    p_B = rot_z(yaw)ᵀ·(p_W − (x, y, 0)). Có thể dùng lib_rot_z_batch(yaw) để có (N, 3, 3).
    """
    points_W = _lidar_to_world(c_L, t_point, calib, odom)
    points_B = _world_to_body(points_W, t_cam, odom)
    points_C = frames.transform(frames.inv_T(calib["T_B_C"]), points_B)
    uv, _ = camera.project(calib["K"], points_C)
    return uv


def estimate_tau(log, calib: dict, grid_ms=None, segments=("S1", "S2", "S3")) -> tuple[float, dict]:
    """Ước lượng tau (s).

    Với mỗi tau trên grid_ms (mặc định −50…250 ms, bước 2 ms): gọi tau_cost cho từng đoạn, rồi cộng tổng bình
    phương sai số của mọi đoạn, tức sum(rms² · n). Chọn tau cho tổng này nhỏ nhất. Sau đó quét mịn ±3 ms quanh
    giá trị đó, bước 0,25 ms.

    Trả (tau_s, curves) với curves = {"grid_ms": [...], "<đoạn>": [rms...], "total": [rms...]}
    (đường cost trên lưới thô, rms tính bằng px).
    """
    grid = np.arange(-50.0, 251.0, 2.0) if grid_ms is None else np.asarray(grid_ms, float)
    if grid.ndim != 1 or not grid.size or not np.isfinite(grid).all():
        raise ValueError("Lưới tau phải là mảng một chiều hữu hạn và có ít nhất một mẫu")
    segments = tuple(segments)

    def score(tau_ms):
        segment_rms = {}
        squared_error = 0.0
        count = 0
        extrapolated = False
        for segment in segments:
            try:
                rms, n = tau_cost(log, calib, tau_ms / 1000.0, segment)
            except ExtrapolationError:
                rms, n = float("nan"), 0
                # Loại ứng viên nếu thiếu pose để vẫn so sánh trên cùng các đoạn.
                extrapolated = True
            segment_rms[segment] = rms
            if n:
                squared_error += rms ** 2 * n
                count += n
        if extrapolated or not count:
            return float("inf"), float("nan"), segment_rms
        return squared_error, float(np.sqrt(squared_error / count)), segment_rms

    coarse_scores = [score(tau_ms) for tau_ms in grid]
    best_index = min(range(len(grid)), key=lambda i: coarse_scores[i][0])
    if not np.isfinite(coarse_scores[best_index][0]):
        raise ValueError("Không có giá trị tau với các cặp đo hợp lệ trong khoảng odom")
    curves = {"grid_ms": grid.tolist()}
    curves.update({segment: [trial[2][segment] for trial in coarse_scores] for segment in segments})
    curves["total"] = [trial[1] for trial in coarse_scores]

    fine_grid = grid[best_index] + np.arange(-12, 13) * 0.25
    best_ms = min(fine_grid, key=lambda tau_ms: score(tau_ms)[0])
    return float(best_ms / 1000.0), curves


def world_shift(log, calib: dict, tau: float) -> dict:
    """Đưa tâm cọc sang {W} bằng pose tại t_point = scan_stamp − tau + t_rel, trung bình theo cọc trong mỗi đoạn
    S0, S1, S2; độ dời dọc x của S1 và S2 so với S0 (trung bình trên các cọc có ở cả hai đoạn).

    Cọc đứng yên nên nếu tau đúng thì độ dời ≈ 0. Với tau sai một lượng Δ, độ dời ≈ v·Δ (slide 44).
    Trả {"dx_S1_m", "dx_S2_m", "v_S1", "v_S2" (tốc độ trung bình từ odom = quãng đường đầu–cuối / thời gian), "ratio" = dx_S1/dx_S2,
         "tau_S1_ms" = (tau + dx_S1/v_S1)·1000, "tau_S2_ms" tương tự}.
    """
    centers = scan_centers(log.lidar, calib["pole_radius"])
    stamp = log.lidar["scan_stamp"][centers["scan_id"]]
    t_point = stamp - tau + centers["t_rel"]
    first, last = log.odom["t"][[0, -1]]
    has_pose = (t_point >= first) & (t_point <= last)
    pole_ids = centers["pole_id"][has_pose]
    t_point = t_point[has_pose]
    c_L = centers["c_L"].reshape(-1, 3)[has_pose]
    world_x = _lidar_to_world(c_L, t_point, calib, log.odom)[:, 0]

    def mean_x_by_pole(start, end):
        in_segment = (t_point >= start) & (t_point <= end)
        return {
            pole_id: world_x[in_segment & (pole_ids == pole_id)].mean()
            for pole_id in np.unique(pole_ids[in_segment])
        }

    baseline = mean_x_by_pole(*log.segment("S0"))
    result = {}
    for segment in ("S1", "S2"):
        start, end = log.segment(segment)
        means = mean_x_by_pole(start, end)
        shared = baseline.keys() & means.keys()
        shifts = [means[pole_id] - baseline[pole_id] for pole_id in sorted(shared)]
        dx = float(np.mean(shifts)) if shifts else float("nan")
        (x0, x1), (y0, y1), _ = interp_pose([start, end], log.odom)
        speed = float(np.hypot(x1 - x0, y1 - y0) / (end - start))
        result[f"dx_{segment}_m"] = dx
        result[f"v_{segment}"] = speed
        result[f"tau_{segment}_ms"] = 1000.0 * (tau + dx / speed) if speed else float("nan")
    dx_s2 = result["dx_S2_m"]
    result["ratio"] = result["dx_S1_m"] / dx_s2 if dx_s2 else float("nan")
    return result


def deskew_scan(points_L, t_rel, t0: float, calib: dict, odom: dict) -> np.ndarray:
    """Đưa mọi điểm của một vòng quét về hệ {B} tại thời điểm t0 (đầu vòng quét thật) (slide 46).

    Điểm i đo lúc t0 + t_rel[i]: {L} → {B} (calib["T_B_L"]) → {W} (pose lúc t0 + t_rel[i]) → {B} (pose lúc t0).
    Trả (N, 3).
    """
    t_point = t0 + np.asarray(t_rel, dtype=float)
    points_W = _lidar_to_world(points_L, t_point, calib, odom)
    return _world_to_body(points_W, t0, odom)


# ---------------------------------------------------------------- cho sẵn
def camera_time(cam: dict) -> np.ndarray:
    """Timestamp dùng để ghép số đo camera: thời điểm đo (giữa phơi sáng), không phải lúc nhận (slide 43). (cho sẵn)"""
    return cam["t_meas"]


def lib_rot_z_batch(yaw) -> np.ndarray:
    """(N, 3, 3) ma trận xoay quanh z cho từng góc. (cho sẵn)"""
    yaw = np.atleast_1d(np.asarray(yaw, float))
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.zeros((yaw.size, 3, 3))
    R[:, 0, 0], R[:, 0, 1], R[:, 1, 0], R[:, 1, 1], R[:, 2, 2] = c, -s, s, c, 1.0
    return R


def pair_frames(log, calib: dict, segment: str) -> dict:
    """Ghép mỗi phát hiện camera trong đoạn với tâm cùng cọc ở vòng quét có (scan_stamp + t_rel) gần t_cam nhất.

    Trả dict: c_L (N, 3), t_point_raw = scan_stamp + t_rel (N,), t_cam (N,), uv_cam (N, 2). Cache trong log.cache.
    """
    key = ("pairs", segment, calib["pole_radius"], id(camera_time))
    if key in log.cache:
        return log.cache[key]
    t0, t1 = log.segment(segment)
    cen = scan_centers(log.lidar, calib["pole_radius"])
    t_raw = log.lidar["scan_stamp"][cen["scan_id"]] + cen["t_rel"]
    cam = log.camera
    tc = camera_time(cam)
    m = (tc >= t0) & (tc <= t1)
    rows = {"c_L": [], "t_point_raw": [], "t_cam": [], "uv_cam": []}
    for k in np.flatnonzero(m):
        idx = np.flatnonzero(cen["pole_id"] == cam["pole_id"][k])
        if idx.size == 0:
            continue
        j = idx[np.argmin(np.abs(t_raw[idx] - tc[k]))]
        if abs(t_raw[j] - tc[k]) > 0.1:
            continue
        rows["c_L"].append(cen["c_L"][j])
        rows["t_point_raw"].append(t_raw[j])
        rows["t_cam"].append(tc[k])
        rows["uv_cam"].append([cam["u"][k], cam["v"][k]])
    out = {k: np.asarray(v, float) for k, v in rows.items()}
    log.cache[key] = out
    return out


def tau_cost(log, calib: dict, tau: float, segment: str) -> tuple[float, int]:
    """RMS pixel (px) giữa LiDAR (đưa về mốc ảnh bằng pose nội suy) và camera trên một đoạn, với tau cho trước.
    Trả (rms, số cặp)."""
    p = pair_frames(log, calib, segment)
    if len(p["t_cam"]) == 0:
        return float("nan"), 0
    uv = project_center_at_camera_time(p["c_L"], p["t_point_raw"] - tau, p["t_cam"], calib, log.odom)
    d = np.sum((uv - p["uv_cam"]) ** 2, axis=1)
    d = d[np.isfinite(d)]
    return float(np.sqrt(np.mean(d))), int(d.size)


def deskew_report(log, calib: dict, tau: float, segment: str = "S3") -> dict:
    """Độ thẳng của tường (RMS khoảng cách tới đường thẳng fit, m) trước và sau deskew, trung vị trên các vòng quét."""
    t0, t1 = log.segment(segment)
    L = log.lidar
    before, after = [], []
    for s in np.flatnonzero((L["scan_stamp"] - tau >= t0) & (L["scan_stamp"] - tau + 0.1 <= t1)):
        m = (L["scan_id"] == s) & (L["label"] == 0)
        if m.sum() < 20:
            continue
        P = L["points"][m]
        naive = frames.transform(calib["T_B_L"], P[:, :3])
        fixed = deskew_scan(P[:, :3], P[:, 3], L["scan_stamp"][s] - tau, calib, log.odom)
        before.append(line_rms(naive[:, :2]))
        after.append(line_rms(fixed[:, :2]))
    return {"segment": segment, "n_scans": len(before),
            "wall_rms_before_m": float(np.median(before)) if before else float("nan"),
            "wall_rms_after_m": float(np.median(after)) if after else float("nan")}
