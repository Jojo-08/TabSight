"""Real-time TabSight webcam & video detector demo (YOLOv8n-seg + RANSAC 12-TET + MediaPipe).

How it stays fast even on a laptop CPU:
  - Calibrates the fixed-camera 6-string x 12-fret grid over the first ~20 frames using
    YOLOv8n-seg + RANSAC 12-TET scale recovery.
  - Once locked, runs MediaPipe Hands every frame at full webcam FPS and maps fingertips
    (I, M, R, P) onto live (string, fret) positions & musical note names.

Interactive hotkeys (webcam / GUI mode):
  r : recalibrate fretboard grid (hold hand off neck for ~1 sec)
  y : toggle live raw YOLOv8n-seg mask overlay (slower on CPU, great for showing YOLO live)
  f : toggle fret scope (0-5 core <-> 0-12 stretch)
  s : toggle top string (6 Low-E <-> 1 High-e)
  m : toggle horizontal mirror
  q : quit

Usage (live webcam on laptop):
  python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt --source 0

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
    # Reject picking hand over pickups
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
        # Allow a small margin below/above neck edge for curled fingertips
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


def draw_hud(frame, fps_val: float, calibrated: bool, calib_prog: str, max_fret: int,
             active_cells, show_yolo: bool, top_string: int):
    h, w = frame.shape[:2]
    # Top semi-transparent bar
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 66), (18, 20, 26), -1)
    cv2.addWeighted(bar, 0.72, frame, 0.28, 0, frame)

    status = f"GRID LOCKED (Frets 0-{max_fret})" if calibrated else f"CALIBRATING GRID {calib_prog}..."
    col = (80, 255, 140) if calibrated else (0, 200, 255)
    cv2.putText(frame, f"TabSight Live | {status} | {fps_val:4.1f} FPS", (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.68, col, 2, cv2.LINE_AA)

    if active_cells:
        # On each string, the highest active fret determines the sounding note
        by_str = {}
        for fn, s_num, fr, d in active_cells:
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

    # Bottom hotkey hint strip
    hint = f"[r] recalib  [y] yolo:{'ON' if show_yolo else 'OFF'}  [f] 0-{max_fret}  [s] top:S{top_string}  [m] mirror  [q] quit"
    cv2.rectangle(frame, (0, h - 26), (w, h), (18, 20, 26), -1)
    cv2.putText(frame, hint, (12, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (185, 195, 210), 1, cv2.LINE_AA)
    return frame


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="Trained YOLOv8-seg best.pt")
    ap.add_argument("--source", default="0", help="Webcam index ('0') or path to video file")
    ap.add_argument("--model", default="models/hand_landmarker.task", help="MediaPipe hand model path")
    ap.add_argument("--calib-frames", type=int, default=20, help="YOLO frames used to lock RANSAC grid")
    ap.add_argument("--conf", type=float, default=0.30, help="YOLO confidence threshold")
    ap.add_argument("--max-fret", type=int, default=5, choices=[5, 12])
    ap.add_argument("--top-string", type=int, default=6, choices=[1, 6])
    ap.add_argument("--fretting-hand", default="any", choices=["any", "Left", "Right"])
    ap.add_argument("--mirror", action="store_true", help="Horizontally flip frames (useful for raw webcams)")
    ap.add_argument("--show-yolo", action="store_true", help="Also overlay live YOLO masks after calibration")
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
    calib_dets = []
    calib_count = 0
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
            # 1. Calibration or live YOLO overlay
            need_yolo = (grid is None) or show_yolo
            if need_yolo:
                res = yolo.predict(frame, conf=args.conf, verbose=False)[0]
                if show_yolo:
                    vis = res.plot()
                if grid is None:
                    if res.masks is not None and res.boxes is not None:
                        for poly, cls_id, conf in zip(
                            res.masks.xy, res.boxes.cls.int().tolist(), res.boxes.conf.tolist()
                        ):
                            z = parse_zone_num(names[cls_id])
                            if z is not None and 1 <= z <= 12 and len(poly) >= 3:
                                calib_dets.append({"zone": z, "conf": float(conf), "poly": np.asarray(poly, float)})
                    calib_count += 1
                    if calib_count >= args.calib_frames and len(calib_dets) >= 8:
                        try:
                            grid = fit_grid_from_detections(calib_dets, w, h, top_string=top_string)
                            print(f"[Calibrated] {grid['inlier_detections']}/{grid['total_detections']} inliers "
                                  f"| scale={grid['scale_length_px']:.0f}px")
                        except ValueError:
                            calib_count = max(0, calib_count - 5)

            # 2. MediaPipe hand tracking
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
            vis = draw_hud(vis, float(np.mean(fps_hist)), grid is not None,
                           f"{min(calib_count, args.calib_frames)}/{args.calib_frames}",
                           max_fret, active_cells, show_yolo, top_string)

            if writer is not None:
                writer.write(vis)
            if not args.no_gui:
                cv2.imshow("TabSight Real-Time Detector", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("r"):
                    grid, calib_dets, calib_count = None, [], 0
                    print("[Recalibrating grid...]")
                elif key == ord("y"):
                    show_yolo = not show_yolo
                elif key == ord("f"):
                    max_fret = 12 if max_fret == 5 else 5
                elif key == ord("s"):
                    top_string = 1 if top_string == 6 else 6
                    if len(calib_dets) >= 8:
                        grid = fit_grid_from_detections(calib_dets, w, h, top_string=top_string)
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
