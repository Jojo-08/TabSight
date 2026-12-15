"""Build a stabilized 6-string x 12-fret coordinate grid from YOLOv8-seg fret-zone masks.

Why this works even when Zone1-Zone4 are occluded by the fretting hand or glare:
  1. Samples N frames across the fixed-camera video and collects every detected fret-zone
     polygon (Zone1..zone12).
  2. Finds the 2D neck axis (unit vector u from Nut -> Bridge, perpendicular vector v from
     top neck edge -> bottom neck edge) using PCA on zone centroids + zone-index slope.
  3. Projects every detected zone's left/right fretwire edges onto u and fits the physical
     12-tone equal-temperament (12-TET) guitar scale equation via RANSAC:
         s(f) = s_nut + L * (1 - 2**(-f / 12))
     Because phi(f) = 1 - 2**(-f/12) is known for each fret wire f = 0..12, this is a
     2-parameter straight line! RANSAC rejects mislabeled outlier masks (e.g. glare causing
     Fret 2 to be mislabeled Zone4) and recovers exact fretwire positions f = 0..12.
     High-consensus inlier detections refine each fretwire locally while missing/occluded
     zones use the fitted scale model.
  4. Fits linear top and bottom neck edges t_top(s), t_bot(s) across all inlier masks to
     capture the physical neck taper (narrower near nut, wider near 12th fret), then places
     Strings 6..1 across the neck width.

Outputs (in --out):
  <clip>_grid.json   neck geometry + pixel coordinates for every (string 1..6, fret 0..12)
  <clip>_grid.jpg    diagnostic image comparing raw single-frame YOLO masks vs reconstructed grid

Usage:
  python vision/fretboard_grid.py --weights runs/seg/baseline_n/weights/best.pt \
      --video recordings/pilot/pilot01.mp4
"""
import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np


def parse_zone_num(class_name: str):
    """Map 'Zone1'..'zone12' -> int 1..12, or None for non-zone classes (e.g. 'Hand')."""
    m = re.search(r"zone\s*(\d+)", class_name, re.I)
    return int(m.group(1)) if m else None


def phi(fret_num):
    """Normalized distance from nut as fraction of guitar scale length L: 1 - 2^(-f/12)."""
    return 1.0 - np.power(2.0, -np.asarray(fret_num, dtype=float) / 12.0)


def fit_grid_from_detections(detections, img_w: int, img_h: int, top_string: int = 6,
                             edge_margin: float = 0.08, seed: int = 0):
    """Fit neck geometry from a list of dicts: {'zone': int 1..12, 'conf': float, 'poly': Nx2 array}.

    Returns a JSON-serializable dict containing the neck basis, fretwires 0..12, neck taper,
    and pixel coordinates for every (string, fret).
    """
    if len(detections) < 4:
        raise ValueError(f"Need at least 4 zone detections across video, got {len(detections)}")

    # 1. Principal neck axis via weighted PCA on polygon centroids, oriented Nut (1) -> Bridge (12)
    centroids = np.array([d["poly"].mean(axis=0) for d in detections])
    zones = np.array([d["zone"] for d in detections], dtype=float)
    weights = np.array([d["conf"] for d in detections], dtype=float)
    origin = np.average(centroids, axis=0, weights=weights)
    centered = centroids - origin
    cov = (centered * weights[:, None]).T @ centered / weights.sum()
    eigvals, eigvecs = np.linalg.eigh(cov)
    u = eigvecs[:, int(np.argmax(eigvals))]  # major axis along neck

    # Orient u so higher zone numbers have larger projection s = (p - origin) . u
    proj_c = centered @ u
    if np.cov(proj_c, zones)[0, 1] < 0:
        u = -u
    # Orient v downward in image (y increases downward -> v_y > 0 means top edge has smaller t)
    v = np.array([-u[1], u[0]])
    if v[1] < 0:
        v = -v

    # 2. Extract (zone, s_left, s_right, t_top, t_bot) for each polygon in (u, v) coordinates
    obs = []
    for d in detections:
        rel = d["poly"] - origin
        s_pts = rel @ u
        t_pts = rel @ v
        # Use robust percentiles on polygon vertices so tiny mask spikes don't skew edges
        s_lo, s_hi = float(np.percentile(s_pts, 3)), float(np.percentile(s_pts, 97))
        t_lo, t_hi = float(np.percentile(t_pts, 5)), float(np.percentile(t_pts, 95))
        if (s_hi - s_lo) < 5.0 or (t_hi - t_lo) < 8.0:
            continue
        obs.append({
            "zone": d["zone"],
            "conf": d["conf"],
            "s_lo": s_lo,
            "s_hi": s_hi,
            "s_mid": 0.5 * (s_lo + s_hi),
            "width": s_hi - s_lo,
            "t_top": t_lo,
            "t_bot": t_hi,
        })
    if len(obs) < 4:
        raise ValueError("Too few valid polygon masks after size filtering.")

    med_width = float(np.median([o["width"] for o in obs]))
    inlier_tol = max(8.0, 0.38 * med_width)

    # Nut-side anchor: when Zone1 (or Zone2) is clearly visible (no glare/occlusion),
    # anchor RANSAC near the leftmost Zone1 cluster so duplicate shifted detections on
    # Frets 7-15 cannot pull the fitted nut 2-4 frets to the right.
    z1_lo = sorted(o["s_lo"] for o in obs if o["zone"] == 1)
    z2_lo = sorted(o["s_lo"] for o in obs if o["zone"] == 2)
    nut_anchor = None
    if len(z1_lo) >= max(3, int(0.03 * len(obs))):
        # Use lower half of Zone1 left edges to stay locked on the true leftmost Fret 1
        nut_anchor = float(np.median(z1_lo[:max(3, len(z1_lo) // 2 + 1)]))
    elif len(z2_lo) >= max(4, int(0.04 * len(obs))):
        nut_anchor = float(np.median(z2_lo[:max(3, len(z2_lo) // 2 + 1)])) - 1.06 * med_width

    # 3. RANSAC fit of s(f) = s_nut + L * phi(f) using both left (z-1) and right (z) edges
    edge_phi = np.array([val for o in obs for val in (phi(o["zone"] - 1), phi(o["zone"]))])
    edge_s = np.array([val for o in obs for val in (o["s_lo"], o["s_hi"])])
    # Slightly up-weight Zone1-Zone5 edges so near-nut detections aren't outvoted by dense high frets
    edge_w = np.array([val for o in obs for val in (
        o["conf"] * (1.5 if o["zone"] <= 5 else 1.0),
        o["conf"] * (1.5 if o["zone"] <= 5 else 1.0),
    )])

    rng = np.random.RandomState(seed)
    distinct_idx = [i for i in range(len(edge_phi))]
    best_score = -1.0
    best_params = None
    n_iter = min(800, max(200, len(edge_phi) * 2))
    for _ in range(n_iter):
        i, j = rng.choice(distinct_idx, size=2, replace=False)
        dphi = edge_phi[j] - edge_phi[i]
        if abs(dphi) < 0.04:  # require edges at least ~1-2 frets apart
            continue
        L_cand = (edge_s[j] - edge_s[i]) / dphi
        if not (0.25 * img_w <= L_cand <= 4.0 * img_w):  # sanity bound on guitar scale length in px
            continue
        snut_cand = edge_s[i] - L_cand * edge_phi[i]
        if nut_anchor is not None and abs(snut_cand - nut_anchor) > 0.85 * med_width:
            continue
        resid = np.abs(edge_s - (snut_cand + L_cand * edge_phi))
        score = float(edge_w[resid <= inlier_tol].sum())
        if score > best_score:
            best_score = score
            best_params = (snut_cand, L_cand)

    if best_params is None:
        # Fallback weighted least squares
        A = np.vstack([np.ones_like(edge_phi), edge_phi]).T
        W = np.sqrt(edge_w)[:, None]
        snut_cand, L_cand = np.linalg.lstsq(A * W, edge_s * W[:, 0], rcond=None)[0]
        best_params = (float(snut_cand), float(L_cand))

    # Refine (s_nut, L) with weighted least squares on all RANSAC inlier edges
    snut, L = best_params
    inlier_mask = np.abs(edge_s - (snut + L * edge_phi)) <= inlier_tol
    A = np.vstack([np.ones(inlier_mask.sum()), edge_phi[inlier_mask]]).T
    W = np.sqrt(edge_w[inlier_mask])[:, None]
    snut, L = [float(x) for x in np.linalg.lstsq(A * W, edge_s[inlier_mask] * W[:, 0], rcond=None)[0]]

    # Filter inlier zone observations (both edges agree with fitted scale model)
    inlier_obs = [
        o for o in obs
        if abs(o["s_lo"] - (snut + L * phi(o["zone"] - 1))) <= inlier_tol
        and abs(o["s_hi"] - (snut + L * phi(o["zone"]))) <= inlier_tol
    ]

    # Blend RANSAC scale-law fretwires with high-consensus measured fretwire medians
    wire_samples = defaultdict(list)
    for o in inlier_obs:
        wire_samples[o["zone"] - 1].append(o["s_lo"])
        wire_samples[o["zone"]].append(o["s_hi"])

    fret_s = {}
    wire_source = {}
    for f in range(13):
        s_model = float(snut + L * phi(f))
        samples = wire_samples.get(f, [])
        if len(samples) >= 5:
            # Smooth blend: mostly measured median when abundant, anchored to physical model
            s_meas = float(np.median(samples))
            fret_s[f] = 0.75 * s_meas + 0.25 * s_model
            wire_source[f] = f"measured({len(samples)})"
        else:
            fret_s[f] = s_model
            wire_source[f] = f"12-TET_reconstructed({len(samples)})"

    # Enforce strict monotonic ordering from nut (0) -> fret 12
    for f in range(1, 13):
        if fret_s[f] <= fret_s[f - 1] + 4.0:
            fret_s[f] = float(snut + L * phi(f))

    # 4. Fit tapered top and bottom neck edges t_top(s) and t_bot(s) using Huber/Theil-Sen-like median slope
    use_obs = inlier_obs if len(inlier_obs) >= 4 else obs
    s_mids = np.array([o["s_mid"] for o in use_obs])
    t_tops = np.array([o["t_top"] for o in use_obs])
    t_bots = np.array([o["t_bot"] for o in use_obs])

    def robust_line(x, y):
        if np.ptp(x) < 20.0:
            return 0.0, float(np.median(y))
        # Fit initial line, reject >2.5 MAD outliers, refit
        m, b = np.polyfit(x, y, 1)
        res = np.abs(y - (m * x + b))
        mad = max(2.0, float(np.median(res)) * 1.4826)
        keep = res <= 2.5 * mad
        if keep.sum() >= 3 and np.ptp(x[keep]) >= 20.0:
            m, b = np.polyfit(x[keep], y[keep], 1)
        return float(m), float(b)

    m_top, b_top = robust_line(s_mids, t_tops)
    m_bot, b_bot = robust_line(s_mids, t_bots)

    def st_to_xy(s_val: float, t_val: float):
        pt = origin + s_val * u + t_val * v
        return [float(pt[0]), float(pt[1])]

    # String ordering across top -> bottom of neck in image
    strings_top_to_bot = [6, 5, 4, 3, 2, 1] if top_string == 6 else [1, 2, 3, 4, 5, 6]
    string_frac = {
        s_num: edge_margin + (1.0 - 2.0 * edge_margin) * (idx / 5.0)
        for idx, s_num in enumerate(strings_top_to_bot)
    }

    positions = {}  # "string:fret" -> {"xy": [x, y], "s": float, "t": float}
    zone_quads = {}
    for f in range(0, 13):
        if f == 0:
            s_pos = fret_s[0]
        else:
            # Guitarists press slightly behind the lower fretwire (~55% from upper to lower wire)
            s_pos = fret_s[f - 1] + 0.55 * (fret_s[f] - fret_s[f - 1])
            s0, s1 = fret_s[f - 1], fret_s[f]
            zone_quads[str(f)] = [
                st_to_xy(s0, m_top * s0 + b_top),
                st_to_xy(s1, m_top * s1 + b_top),
                st_to_xy(s1, m_bot * s1 + b_bot),
                st_to_xy(s0, m_bot * s0 + b_bot),
            ]
        t_hi_edge = m_top * s_pos + b_top
        t_lo_edge = m_bot * s_pos + b_bot
        for s_num, frac in string_frac.items():
            t_pos = t_hi_edge + frac * (t_lo_edge - t_hi_edge)
            positions[f"{s_num}:{f}"] = {
                "xy": st_to_xy(s_pos, t_pos),
                "s": float(s_pos),
                "t": float(t_pos),
                "fret_width_px": float(fret_s[max(1, f)] - fret_s[max(0, f - 1)]),
                "string_gap_px": float((t_lo_edge - t_hi_edge) * (1.0 - 2.0 * edge_margin) / 5.0),
            }

    s_mid5 = 0.5 * (fret_s[0] + fret_s[5])
    mean_neck_w = float((m_bot * s_mid5 + b_bot) - (m_top * s_mid5 + b_top))
    return {
        "image_size": [img_w, img_h],
        "top_string": top_string,
        "edge_margin": edge_margin,
        "origin": [float(origin[0]), float(origin[1])],
        "u": [float(u[0]), float(u[1])],
        "v": [float(v[0]), float(v[1])],
        "s_nut": snut,
        "scale_length_px": L,
        "taper_top": [m_top, b_top],
        "taper_bot": [m_bot, b_bot],
        "fret_wires_s": {str(k): float(val) for k, val in fret_s.items()},
        "wire_source": {str(k): val for k, val in wire_source.items()},
        "total_detections": len(obs),
        "inlier_detections": len(inlier_obs),
        "inlier_ratio": round(len(inlier_obs) / max(1, len(obs)), 3),
        "mean_fret1_5_width_px": round((fret_s[5] - fret_s[0]) / 5.0, 1),
        "mean_string_gap_px": round(mean_neck_w * (1.0 - 2.0 * edge_margin) / 5.0, 1),
        "zone_quads": zone_quads,
        "positions": positions,
    }


def draw_grid_overlay(frame, grid: dict, highlight=None):
    """Draw reconstructed zones 1..12, all 6 string lines, and optional highlighted (string, fret)."""
    vis = frame.copy()
    # Alternating translucent tint on zones 1..12 (frets 1..5 brighter since they are in-scope)
    overlay = vis.copy()
    for f in range(1, 13):
        quad = np.array(grid["zone_quads"][str(f)], dtype=np.int32)
        color = (60, 200, 120) if f <= 5 else (180, 140, 60)
        if f % 2 == 0:
            color = tuple(int(c * 0.75) for c in color)
        cv2.fillPoly(overlay, [quad], color)
    cv2.addWeighted(overlay, 0.22, vis, 0.78, 0, vis)

    # Fretwire segments and zone numbers
    for f in range(1, 13):
        quad = np.array(grid["zone_quads"][str(f)], dtype=np.int32)
        cv2.polylines(vis, [quad], True, (220, 220, 220), 1, cv2.LINE_AA)
        top_mid = ((quad[0] + quad[1]) // 2)
        cv2.putText(vis, f"F{f}", (int(top_mid[0]) - 10, int(top_mid[1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255) if f <= 5 else (200, 200, 200), 1, cv2.LINE_AA)
    # Nut line (fret 0) in bright cyan
    nut_q = np.array(grid["zone_quads"]["1"], dtype=np.int32)
    cv2.line(vis, tuple(nut_q[0]), tuple(nut_q[3]), (255, 255, 0), 3, cv2.LINE_AA)
    cv2.putText(vis, "Nut", (int(nut_q[0][0]) - 18, int(nut_q[0][1]) - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 2, cv2.LINE_AA)

    # 6 string lines from nut (0) to fret 12
    for s_num in range(1, 7):
        p0 = tuple(int(round(x)) for x in grid["positions"][f"{s_num}:0"]["xy"])
        p12 = tuple(int(round(x)) for x in grid["positions"][f"{s_num}:12"]["xy"])
        cv2.line(vis, p0, p12, (255, 200, 80), 1, cv2.LINE_AA)
        cv2.putText(vis, f"S{s_num}", (p0[0] - 26, p0[1] + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 220, 120), 1, cv2.LINE_AA)

    # Small dots at every (string, fret 1..5) intersection
    for s_num in range(1, 7):
        for f in range(1, 6):
            xy = tuple(int(round(x)) for x in grid["positions"][f"{s_num}:{f}"]["xy"])
            cv2.circle(vis, xy, 2, (255, 255, 255), -1)

    if highlight:
        for (s_num, f, color, label) in highlight:
            key = f"{s_num}:{f}"
            if key in grid["positions"]:
                xy = tuple(int(round(x)) for x in grid["positions"][key]["xy"])
                cv2.circle(vis, xy, 8, color, 2, cv2.LINE_AA)
                if label:
                    cv2.putText(vis, label, (xy[0] + 9, xy[1] + 4),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2, cv2.LINE_AA)
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Trained YOLOv8-seg best.pt")
    ap.add_argument("--video", required=True, help="Input guitar video")
    ap.add_argument("--n-frames", type=int, default=50, help="Frames to sample for multi-frame RANSAC grid")
    ap.add_argument("--conf", type=float, default=0.30)
    ap.add_argument("--top-string", type=int, default=6, choices=[1, 6],
                    help="Which string is at the TOP edge of the neck in the video (6 = normal player POV)")
    ap.add_argument("--edge-margin", type=float, default=0.08,
                    help="Inset fraction from top/bottom wood edge to outer strings 6 and 1")
    ap.add_argument("--out", default="outputs/pilot")
    args = ap.parse_args()

    from ultralytics import YOLO

    vid = Path(args.video)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {vid}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    idxs = np.linspace(0, max(0, total - 1), min(args.n_frames, total)).astype(int)

    model = YOLO(args.weights)
    names = model.names
    detections = []
    mid_frame = None
    mid_raw_plot = None

    for k, idx in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok:
            continue
        res = model.predict(frame, conf=args.conf, verbose=False)[0]
        if k == len(idxs) // 2:
            mid_frame = frame.copy()
            mid_raw_plot = res.plot()
        if res.masks is None or res.boxes is None:
            continue
        for poly, cls_id, conf in zip(res.masks.xy, res.boxes.cls.int().tolist(), res.boxes.conf.tolist()):
            z = parse_zone_num(names[cls_id])
            if z is not None and 1 <= z <= 12 and len(poly) >= 3:
                detections.append({"zone": z, "conf": float(conf), "poly": np.asarray(poly, dtype=float)})
    cap.release()

    grid = fit_grid_from_detections(detections, w, h, top_string=args.top_string, edge_margin=args.edge_margin)
    json_path = out / f"{vid.stem}_grid.json"
    json_path.write_text(json.dumps(grid, indent=2), encoding="utf-8")

    print(f"{vid.name}: fitted fretboard grid from {grid['total_detections']} zone masks "
          f"({grid['inlier_detections']} RANSAC inliers = {grid['inlier_ratio']:.0%})")
    print(f"Estimated guitar scale length: {grid['scale_length_px']:.0f} px | "
          f"mean fret 1-5 width: {grid['mean_fret1_5_width_px']:.1f} px | "
          f"string spacing: {grid['mean_string_gap_px']:.1f} px")
    print("Fretwire sources (0 = nut .. 12):")
    for f in range(13):
        print(f"   wire {f:>2}: s={grid['fret_wires_s'][str(f)]:>7.1f} px  [{grid['wire_source'][str(f)]}]")
    print(f"Saved grid -> {json_path}")

    if mid_frame is not None:
        grid_vis = draw_grid_overlay(mid_frame, grid)
        cv2.putText(mid_raw_plot, "Single-frame YOLOv8n-seg (hand occlusion + glare)", (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(grid_vis, "RANSAC 12-TET Reconstructed 6-String x 12-Fret Grid", (16, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 128), 2, cv2.LINE_AA)
        comp = np.vstack([mid_raw_plot, grid_vis])
        img_path = out / f"{vid.stem}_grid.jpg"
        cv2.imwrite(str(img_path), comp)
        print(f"Saved comparison image -> {img_path}")


if __name__ == "__main__":
    main()
