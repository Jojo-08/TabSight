"""Real-time TabSight webcam & video detector demo (YOLOv8n-seg + RANSAC 12-TET + MediaPipe).

Tracks the guitar neck LIVE as you move/tilt while playing:
  - Runs YOLOv8n-seg every --yolo-every frames (default 3; use 5 on slower laptop CPUs)
    and fits the RANSAC 12-TET 6-string x 12-fret grid from visible fret zones (reconstructing
    hand-occluded Zone1-Zone4 live).
  - Applies canonical EMA smoothing (--smooth, default 0.35) so the grid glides smoothly with
    guitar movement without jitter.
  - Runs MediaPipe Hands every frame at full webcam FPS and maps fingertips (I, M, R, P)
    onto live (string, fret) positions & musical note names.

Interactive hotkeys (webcam / GUI mode):
  l : toggle LIVE TRACKING <-> LOCKED grid
  r : reset / recalibrate grid from scratch
  y : toggle raw YOLOv8n-seg mask overlay
  f : toggle fret scope (0-5 core <-> 0-12 stretch)
  s : toggle top string (6 Low-E <-> 1 High-e)
  m : toggle horizontal mirror
  q : quit

Usage (live webcam on laptop):
  python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt --source 0 --mirror --yolo-every 5

Usage (render preview video on Colab, headless):
  python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt \
      --source recordings/pilot/pilot01.mp4 --save outputs/pilot/pilot01_realtime_demo.mp4 --no-gui
"""
import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.candidates import STANDARD_TUNING, midi_to_name  # noqa: E402
from vision.fretboard_grid import draw_grid_overlay, fit_grid_from_detections, parse_zone_num  # noqa: E402
from vision.pilot_hands import TIPS, ensure_model, pick_hand  # noqa: E402

FINGER_COLORS = {
    "I": (0, 255, 128),
    "M": (255, 220, 0),
    "R": (0, 180, 255),
    "P": (255, 80, 255),
}


def canonicalize_grid(grid: dict) -> dict:
    """Shift grid origin to the nut (so s_nut == 0) for drift-free EMA blending across frames."""
    origin = np.array(grid["origin"], dtype=float)
    u = np.array(grid["u"], dtype=float)
    v = np.array(grid["v"], dtype=float)
    s_nut = float(grid["s_nut"])
    nut_xy = origin + s_nut * u

    m_top, b_top = grid["taper_top"]
    m_bot, b_bot = grid["taper_bot"]
    b_top_c = m_top * s_nut + b_top
    b_bot_c = m_bot * s_nut + b_bot
    wires = {f: float(grid["fret_wires_s"][str(f)]) - s_nut for f in range(13)}

    return {
        "image_size": grid["image_size"],
        "top_string": grid["top_string"],
        "edge_margin": grid["edge_margin"],
        "nut_xy": nut_xy,
        "u": u,
        "v": v,
        "scale_length_px": float(grid["scale_length_px"]),
        "taper_top": [float(m_top), float(b_top_c)],
        "taper_bot": [float(m_bot), float(b_bot_c)],
        "wires": wires,
    }


def rebuild_grid(canon: dict) -> dict:
    """Rebuild full grid dict (positions + zone_quads) from canonical nut-anchored parameters."""
    nut_xy = canon["nut_xy"]
    u = canon["u"] / max(1e-9, float(np.linalg.norm(canon["u"])))
    v = np.array([-u[1], u[0]])
    if v[1] < 0:
        v = -v
    m_top, b_top = canon["taper_top"]
    m_bot, b_bot = canon["taper_bot"]
    wires = canon["wires"]
    top_string = canon["top_string"]
    edge_margin = canon["edge_margin"]

    def st_to_xy(s_val: float, t_val: float):
        pt = nut_xy + s_val * u + t_val * v
        return [float(pt[0]), float(pt[1])]

    strings_top_to_bot = [6, 5, 4, 3, 2, 1] if top_string == 6 else [1, 2, 3, 4, 5, 6]
    string_frac = {
        s_num: edge_margin + (1.0 - 2.0 * edge_margin) * (idx / 5.0)
        for idx, s_num in enumerate(strings_top_to_bot)
    }

    positions, zone_quads = {}, {}
    for f in range(0, 13):
        if f == 0:
            s_pos = wires[0]
        else:
            s0, s1 = wires[f - 1], wires[f]
            s_pos = s0 + 0.55 * (s1 - s0)
            zone_quads[str(f)] = [
                st_to_xy(s0, m_top * s0 + b_top),
                st_to_xy(s1, m_top * s1 + b_top),
                st_to_xy(s1, m_bot * s1 + b_bot),
                st_to_xy(s0, m_bot * s0 + b_bot),
            ]
        t_hi = m_top * s_pos + b_top
        t_lo = m_bot * s_pos + b_bot
        for s_num, frac in string_frac.items():
            t_pos = t_hi + frac * (t_lo - t_hi)
            positions[f"{s_num}:{f}"] = {
                "xy": st_to_xy(s_pos, t_pos),
                "s": float(s_pos),
                "t": float(t_pos),
                "fret_width_px": float(wires[max(1, f)] - wires[max(0, f - 1)]),
                "string_gap_px": float((t_lo - t_hi) * (1.0 - 2.0 * edge_margin) / 5.0),
            }

    s_mid5 = 0.5 * (wires[0] + wires[5])
    mean_neck_w = float((m_bot * s_mid5 + b_bot) - (m_top * s_mid5 + b_top))
    return {
        "image_size": canon["image_size"],
        "top_string": top_string,
        "edge_margin": edge_margin,
        "origin": [float(nut_xy[0]), float(nut_xy[1])],
        "u": [float(u[0]), float(u[1])],
        "v": [float(v[0]), float(v[1])],
        "s_nut": 0.0,
        "scale_length_px": float(canon["scale_length_px"]),
        "taper_top": [float(m_top), float(b_top)],
        "taper_bot": [float(m_bot), float(b_bot)],
        "fret_wires_s": {str(k): float(val) for k, val in wires.items()},
        "mean_fret1_5_width_px": round((wires[5] - wires[0]) / 5.0, 1),
        "mean_string_gap_px": round(mean_neck_w * (1.0 - 2.0 * edge_margin) / 5.0, 1),
        "zone_quads": zone_quads,
        "positions": positions,
    }


def blend_grids(prev_grid: dict, new_grid: dict, alpha: float = 0.35, img_w: int = 1280) -> dict:
    """EMA-blend new_grid into prev_grid with sanity guards against single-frame outliers."""
    if prev_grid is None:
        return rebuild_grid(canonicalize_grid(new_grid))

    c_prev = canonicalize_grid(prev_grid)
    c_new = canonicalize_grid(new_grid)

    # Sanity guards: reject wild scale jumps, direction flips, or nut teleports
    scale_ratio = c_new["scale_length_px"] / max(1.0, c_prev["scale_length_px"])
    nut_jump = float(np.linalg.norm(c_new["nut_xy"] - c_prev["nut_xy"]))
    if not (0.75 <= scale_ratio <= 1.33) or nut_jump > 0.25 * img_w or float(np.dot(c_prev["u"], c_new["u"])) < 0.7:
        return prev_grid

    a = float(np.clip(alpha, 0.05, 1.0))
    u_blend = (1.0 - a) * c_prev["u"] + a * c_new["u"]
    u_blend /= max(1e-9, float(np.linalg.norm(u_blend)))
    blended = {
        "image_size": c_new["image_size"],
        "top_string": c_new["top_string"],
        "edge_margin": c_new["edge_margin"],
        "nut_xy": (1.0 - a) * c_prev["nut_xy"] + a * c_new["nut_xy"],
        "u": u_blend,
        "v": c_new["v"],
        "scale_length_px": (1.0 - a) * c_prev["scale_length_px"] + a * c_new["scale_length_px"],
        "taper_top": [(1.0 - a) * c_prev["taper_top"][i] + a * c_new["taper_top"][i] for i in range(2)],
        "taper_bot": [(1.0 - a) * c_prev["taper_bot"][i] + a * c_new["taper_bot"][i] for i in range(2)],
        "wires": {f: (1.0 - a) * c_prev["wires"][f] + a * c_new["wires"][f] for f in range(13)},
    }
    return rebuild_grid(blended)


def map_fingertips_to_cells(tips_px, grid: dict, max_fret: int = 5):
    """Map (4,2) pixel fingertips (I,M,R,P) -> list of (finger_name, string, fret, dist_norm)."""
    origin = np.array(grid["origin"], dtype=float)
    u = np.array(grid["u"], dtype=float)
    v = np.array(grid["v"], dtype=float)
    s_nut = float(grid["fret_wires_s"]["0"])
    s_wire12 = float(grid["fret_wires_s"]["12"])
    mean_fw = float(grid["mean_fret1_5_width_px"])

    rel = tips_px - origin
    s_vals = rel @ u
    t_vals = rel @ v
    if float(np.median(s_vals)) > s_wire12 + 1.5 * mean_fw:
        return []

    m_top, b_top = grid["taper_top"]
    m_bot, b_bot = grid["taper_bot"]
    active = []
    for fn, sv, tv in zip(("I", "M", "R", "P"), s_vals, t_vals):
        if sv < s_nut - 0.35 * mean_fw or sv > float(grid["fret_wires_s"][str(max_fret)]) + 0.35 * mean_fw:
            continue
        t_lo = m_top * sv + b_top
        t_hi = m_bot * sv + b_bot
        neck_h = max(10.0, t_hi - t_lo)
        if tv < t_lo - 0.25 * neck_h or tv > t_hi + 0.35 * neck_h:
            continue

        best_sf, best_d2 = None, 1e9
        for s_num in range(1, 7):
            for fr in range(1, max_fret + 1):
                p = grid["positions"][f"{s_num}:{fr}"]
                ds = (sv - p["s"]) / (0.65 * p["fret_width_px"])
                dt = (tv - p["t"]) / (1.80 * p["string_gap_px"])
                d2 = ds * ds + dt * dt
                if d2 < best_d2:
                    best_d2 = d2
                    best_sf = (s_num, fr)
        if best_sf is not None and best_d2 <= 1.35:
            active.append((fn, best_sf[0], best_sf[1], float(np.sqrt(best_d2))))
    return active


def draw_hud(frame, fps_val: float, calibrated: bool, live_track: bool, max_fret: int,
             active_cells, show_yolo: bool, top_string: int):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 66), (18, 20, 26), -1)
    cv2.addWeighted(bar, 0.72, frame, 0.28, 0, frame)

    if not calibrated:
        status, col = "SEARCHING FOR FRETBOARD...", (0, 200, 255)
    elif live_track:
        status, col = f"LIVE TRACKING (Frets 0-{max_fret})", (80, 255, 140)
    else:
        status, col = f"GRID LOCKED (Frets 0-{max_fret})", (255, 220, 80)

    cv2.putText(frame, f"TabSight | {status} | {fps_val:4.1f} FPS", (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2, cv2.LINE_AA)

    if active_cells:
        by_str = {}
        for fn, s_num, fr, _ in active_cells:
            if s_num not in by_str or fr > by_str[s_num][1]:
                by_str[s_num] = (fn, fr)
        chips = [
            f"{fn}: S{s_num}:F{fr} ({midi_to_name(STANDARD_TUNING[s_num] + fr)})"
            for s_num, (fn, fr) in sorted(by_str.items(), reverse=True)
        ]
        line2 = "Active: " + "  |  ".join(chips)
    else:
        line2 = "Active: Open / No fingers on fretboard"
    cv2.putText(frame, line2, (14, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (240, 240, 240), 1, cv2.LINE_AA)

    hint = (f"[l] track:{'LIVE' if live_track else 'LOCK'}  [r] reset  "
            f"[y] yolo:{'ON' if show_yolo else 'OFF'}  [f] 0-{max_fret}  [s] top:S{top_string}  [m] mirror  [q] quit")
    cv2.rectangle(frame, (0, h - 26), (w, h), (18, 20, 26), -1)
    cv2.putText(frame, hint, (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (185, 195, 210), 1, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Trained YOLOv8-seg best.pt")
    ap.add_argument("--source", default="0", help="Webcam index ('0') or path to video file")
    ap.add_argument("--model", default="models/hand_landmarker.task", help="MediaPipe hand model path")
    ap.add_argument("--yolo-every", type=int, default=3,
                    help="Run YOLOv8-seg every N frames for live tracking (1=every frame GPU, 3-5=fast CPU)")
    ap.add_argument("--smooth", type=float, default=0.35,
                    help="EMA smoothing factor in (0,1]: lower=smoother, higher=snappier tracking")
    ap.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold")
    ap.add_argument("--max-fret", type=int, default=5, choices=[5, 12])
    ap.add_argument("--top-string", type=int, default=6, choices=[1, 6])
    ap.add_argument("--fretting-hand", default="any", choices=["any", "Left", "Right"])
    ap.add_argument("--mirror", action="store_true", help="Horizontally flip frames (useful for raw webcams)")
    ap.add_argument("--show-yolo", action="store_true", help="Overlay live YOLO masks alongside grid")
    ap.add_argument("--locked", action="store_true", help="Start with grid locked after first fit")
    ap.add_argument("--save", default=None, help="Optional output .mp4 path to record the demo")
    ap.add_argument("--no-gui", action="store_true", help="Headless mode (for Colab video export)")
    args = ap.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision
    from ultralytics import YOLO

    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open source: {args.source}")

    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save:
        Path(args.save).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    yolo = YOLO(args.weights)
    names = yolo.names
    mp_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(Path(args.model)))),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.3,
        min_hand_presence_confidence=0.3,
        min_tracking_confidence=0.3,
    )

    grid = None
    recent_dets = deque(maxlen=3)  # short rolling window (3 YOLO frames) stabilizes RANSAC while staying responsive
    live_track = not args.locked
    max_fret = args.max_fret
    top_string = args.top_string
    mirror = args.mirror
    show_yolo = args.show_yolo
    fps_hist = deque(maxlen=20)
    frame_idx = 0
    t_prev = time.perf_counter()

    with mp_vision.HandLandmarker.create_from_options(mp_opts) as hand_lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            vis = frame.copy()
            # 1. Live YOLO update every --yolo-every frames (or every frame until first lock)
            run_yolo = (grid is None) or show_yolo or (live_track and frame_idx % max(1, args.yolo_every) == 0)
            if run_yolo:
                res = yolo.predict(frame, conf=args.conf, verbose=False)[0]
                if show_yolo:
                    vis = res.plot()
                if grid is None or live_track:
                    frame_dets = []
                    if res.masks is not None and res.boxes is not None:
                        for poly, cls_id, conf in zip(
                            res.masks.xy, res.boxes.cls.int().tolist(), res.boxes.conf.tolist()
                        ):
                            z = parse_zone_num(names[cls_id])
                            if z is not None and 1 <= z <= 12 and len(poly) >= 3:
                                frame_dets.append({"zone": z, "conf": float(conf), "poly": np.asarray(poly, float)})
                    if frame_dets:
                        recent_dets.append(frame_dets)
                        pooled = [d for batch in recent_dets for d in batch]
                        if len(pooled) >= 4:
                            try:
                                cand = fit_grid_from_detections(pooled, w, h, top_string=top_string)
                                if cand["inlier_detections"] >= 3:
                                    grid = blend_grids(grid, cand, alpha=args.smooth, img_w=w)
                            except ValueError:
                                pass

            # 2. MediaPipe hand tracking (every frame)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            ts_ms = int(frame_idx * 1000 / max(1.0, fps_in))
            mp_res = hand_lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), ts_ms)
            pts, _ = pick_hand(mp_res, w, h, args.fretting_hand)

            active_cells = []
            if grid is not None:
                hl = []
                if pts is not None:
                    tips = pts[list(TIPS)]
                    active_cells = map_fingertips_to_cells(tips, grid, max_fret=max_fret)
                    for fn, s_num, fr, _ in active_cells:
                        note_lbl = f"{fn} {midi_to_name(STANDARD_TUNING[s_num] + fr)}"
                        hl.append((s_num, fr, FINGER_COLORS[fn], note_lbl))
                vis = draw_grid_overlay(vis, grid, highlight=hl)

            if pts is not None:
                tips = pts[list(TIPS)]
                for (x, y), fn in zip(tips, ("I", "M", "R", "P")):
                    cv2.circle(vis, (int(x), int(y)), 6, FINGER_COLORS[fn], -1, cv2.LINE_AA)
                    cv2.putText(vis, fn, (int(x) + 7, int(y) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, FINGER_COLORS[fn], 2, cv2.LINE_AA)

            # 3. FPS + HUD
            now = time.perf_counter()
            fps_hist.append(1.0 / max(1e-4, now - t_prev))
            t_prev = now
            vis = draw_hud(vis, float(np.mean(fps_hist)), grid is not None, live_track,
                           max_fret, active_cells, show_yolo, top_string)

            if writer is not None:
                writer.write(vis)
            if not args.no_gui:
                cv2.imshow("TabSight Real-Time Detector", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("l"):
                    live_track = not live_track
                elif key == ord("r"):
                    grid = None
                    recent_dets.clear()
                    live_track = True
                elif key == ord("y"):
                    show_yolo = not show_yolo
                elif key == ord("f"):
                    max_fret = 12 if max_fret == 5 else 5
                elif key == ord("s"):
                    top_string = 1 if top_string == 6 else 6
                    if grid is not None:
                        c = canonicalize_grid(grid)
                        c["top_string"] = top_string
                        grid = rebuild_grid(c)
                elif key == ord("m"):
                    mirror = not mirror
            frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved real-time demo video -> {args.save}")
    if not args.no_gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
