"""Real-time TabSight webcam & audio-visual video detector demo.

Tracks the guitar neck LIVE as you move/tilt while playing:
  - Runs YOLOv8n-seg every --yolo-every frames (default 3; use 5 on slower laptop CPUs)
    and fits the RANSAC 12-TET 6-string x 12-fret grid from visible fret zones (reconstructing
    hand-occluded Zone1-Zone4 live).
  - Applies canonical EMA smoothing (--smooth, default 0.35) so the grid glides smoothly with
    guitar movement without jitter.
  - Runs MediaPipe Hands every frame at full FPS and maps fingertips (I, M, R, P) onto live
    (string, fret) positions & musical note names.
  - With --with-audio (or --decoded <clip>_decoded.csv) on a video file:
      * Extracts audio onsets & pYIN pitches (or loads Viterbi-decoded notes)
      * Renders a synchronized live 6-string ASCII guitar tab strip as notes are plucked
      * Automatically muxes the original guitar audio track into the saved --save .mp4 via ffmpeg!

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

Usage (audio-visual demo video export on Colab, headless):
  python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt \
      --source recordings/stretch/stretch01.mp4 --max-fret 12 --yolo-every 2 --with-audio \
      --save outputs/eval_stretch/stretch01_clean_realtime.mp4 --no-gui
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.candidates import STANDARD_TUNING, midi_to_name  # noqa: E402
from fusion.decode_tab import emission_costs  # noqa: E402
from vision.fretboard_grid import draw_grid_overlay, fit_grid_from_detections, parse_zone_num  # noqa: E402
from vision.pilot_hands import TIPS, ensure_model, pick_hand  # noqa: E402

FINGER_COLORS = {
    "I": (0, 255, 128),
    "M": (255, 220, 0),
    "R": (0, 180, 255),
    "P": (255, 80, 255),
}
STRING_LABELS = {1: "e", 2: "B", 3: "G", 4: "D", 5: "A", 6: "E"}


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


def load_audio_events(source_str: str, decoded_path, max_fret: int):
    """Load pre-decoded Viterbi CSV or run pilot_audio.py on video source to get timed note events."""
    events = []
    if decoded_path and Path(decoded_path).exists():
        with open(decoded_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                sf = None
                if r.get("viterbi"):
                    s, fr = r["viterbi"].split(":")
                    sf = (int(s), int(fr))
                cands = [tuple(int(x) for x in tok.split(":")) for tok in r.get("candidates", "").split() if ":" in tok]
                events.append({
                    "time_s": float(r["time_s"]),
                    "note": r["note"],
                    "cands": cands,
                    "sf": sf,
                    "low_conf": bool(int(r.get("low_conf", 0))),
                    "source": "Viterbi",
                })
        return events

    src_p = Path(source_str)
    if not src_p.exists():
        return []
    tmp_dir = Path(tempfile.gettempdir()) / "tabsight_demo_audio"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    subprocess.run([
        sys.executable, str(ROOT / "audio" / "pilot_audio.py"),
        "--input", str(src_p), "--out", str(tmp_dir), "--max-fret", str(max_fret),
    ], check=True)
    notes_csv = tmp_dir / f"{src_p.stem}_notes.csv"
    with open(notes_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cands = [tuple(int(x) for x in tok.split(":")) for tok in r.get("candidates", "").split() if ":" in tok]
            conf = float(r.get("confidence", 0.0))
            events.append({
                "time_s": float(r["time_s"]),
                "note": r["note"],
                "cands": cands,
                "sf": None,  # resolved live against fingertips when onset fires
                "low_conf": conf < 0.45 or not cands,
                "source": "Audio+Vision",
            })
    return events


def mux_audio(silent_mp4: Path, orig_video: Path):
    """Mux original audio track from orig_video into silent_mp4 in-place using ffmpeg."""
    if not shutil.which("ffmpeg") or not orig_video.exists():
        return
    tmp_out = silent_mp4.with_name(silent_mp4.stem + "_mux.mp4")
    res = subprocess.run([
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(silent_mp4), "-i", str(orig_video),
        "-map", "0:v:0", "-map", "1:a:0?",
        "-c:v", "copy", "-c:a", "aac", "-shortest", str(tmp_out),
    ])
    if res.returncode == 0 and tmp_out.exists():
        shutil.move(str(tmp_out), str(silent_mp4))
        print(f"Muxed original audio track -> {silent_mp4}")


def draw_live_tab_panel(frame, tab_history):
    """Draw a live rolling 6-string ASCII guitar tab bar at the bottom of the video."""
    h, w = frame.shape[:2]
    panel_h = 132
    y0 = h - panel_h - 26
    bar = frame.copy()
    cv2.rectangle(bar, (0, y0), (w, h - 26), (16, 18, 24), -1)
    cv2.addWeighted(bar, 0.80, frame, 0.20, 0, frame)

    recent = list(tab_history)[-16:]
    board = {s: [f"{STRING_LABELS[s]}|-"] for s in range(1, 7)}
    for ev in recent:
        sf = ev["sf"]
        tok = f"{sf[1]}{'?' if ev['low_conf'] else ''}" if sf else "x"
        col_w = 4
        for s in range(1, 7):
            if sf is not None and sf[0] == s:
                board[s].append(tok.ljust(col_w, "-"))
            else:
                board[s].append("-" * col_w)
    cv2.putText(frame, "Live Audio+Vision Tab:", (14, y0 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.50, (120, 220, 255), 1, cv2.LINE_AA)
    for row_i, s in enumerate(range(1, 7)):
        line = "".join(board[s]) + "|"
        cv2.putText(frame, line, (14, y0 + 38 + row_i * 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 240, 245), 1, cv2.LINE_AA)
    return frame


def draw_hud(frame, fps_val: float, calibrated: bool, live_track: bool, max_fret: int,
             active_cells, show_yolo: bool, top_string: int, last_audio_ev=None, tab_history=None):
    h, w = frame.shape[:2]
    bar = frame.copy()
    cv2.rectangle(bar, (0, 0), (w, 72), (18, 20, 26), -1)
    cv2.addWeighted(bar, 0.75, frame, 0.25, 0, frame)

    if not calibrated:
        status, col = "SEARCHING FOR FRETBOARD...", (0, 200, 255)
    elif live_track:
        status, col = f"LIVE TRACKING (Frets 0-{max_fret})", (80, 255, 140)
    else:
        status, col = f"GRID LOCKED (Frets 0-{max_fret})", (255, 220, 80)

    cv2.putText(frame, f"TabSight | {status} | {fps_val:4.1f} FPS", (14, 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.66, col, 2, cv2.LINE_AA)

    if last_audio_ev is not None:
        sf = last_audio_ev["sf"]
        sf_txt = f"S{sf[0]}:F{sf[1]}" if sf else "?"
        flag = " [LOW CONF ?]" if last_audio_ev["low_conf"] else ""
        a_col = (0, 210, 255) if last_audio_ev["low_conf"] else (90, 255, 160)
        line2 = f"Audio Pluck [{last_audio_ev['source']}]: {last_audio_ev['note']} -> {sf_txt}{flag}"
        cv2.putText(frame, line2, (14, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.62, a_col, 2, cv2.LINE_AA)
    elif active_cells:
        by_str = {}
        for fn, s_num, fr, _ in active_cells:
            if s_num not in by_str or fr > by_str[s_num][1]:
                by_str[s_num] = (fn, fr)
        chips = [
            f"{fn}: S{s_num}:F{fr} ({midi_to_name(STANDARD_TUNING[s_num] + fr)})"
            for s_num, (fn, fr) in sorted(by_str.items(), reverse=True)
        ]
        cv2.putText(frame, "Fingers: " + "  |  ".join(chips), (14, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 240, 240), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, "Fingers: Open / Waiting for note...", (14, 56),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.56, (210, 210, 210), 1, cv2.LINE_AA)

    if tab_history is not None:
        frame = draw_live_tab_panel(frame, tab_history)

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
    ap.add_argument("--fretting-side", default="left", choices=["left", "right", "auto"])
    ap.add_argument("--with-audio", action="store_true",
                    help="Process video audio (onsets + pYIN pitch), draw live 6-string tab, and mux audio into --save")
    ap.add_argument("--decoded", default=None,
                    help="Optional <clip>_decoded.csv from run_benchmark/decode_tab to sync Viterbi tab with video")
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

    is_video_file = not args.source.isdigit()
    audio_events = []
    if is_video_file and (args.with_audio or args.decoded):
        audio_events = load_audio_events(args.source, args.decoded, args.max_fret)
        print(f"Loaded {len(audio_events)} timed audio events for synchronized tab rendering.")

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
    recent_dets = deque(maxlen=3)
    live_track = not args.locked
    max_fret = args.max_fret
    top_string = args.top_string
    mirror = args.mirror
    show_yolo = args.show_yolo
    fps_hist = deque(maxlen=20)
    frame_idx = 0
    next_ev_idx = 0
    last_audio_ev = None
    last_audio_t = -99.0
    tab_history = [] if audio_events else None
    t_prev = time.perf_counter()

    with mp_vision.HandLandmarker.create_from_options(mp_opts) as hand_lm:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)

            t_s = frame_idx / max(1.0, fps_in)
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
            pts, _ = pick_hand(mp_res, w, h, args.fretting_hand, side=args.fretting_side)
            tips = pts[list(TIPS)] if pts is not None else None

            # 3. Trigger synchronized audio note events (resolve with live grid+tips if not pre-decoded)
            while next_ev_idx < len(audio_events) and t_s >= audio_events[next_ev_idx]["time_s"] + 0.04:
                ev = audio_events[next_ev_idx]
                if ev["sf"] is None and ev["cands"]:
                    if grid is not None and tips is not None:
                        rel = tips - np.array(grid["origin"], dtype=float)
                        tips_st = np.stack([rel @ np.array(grid["u"]), rel @ np.array(grid["v"])], axis=1)
                        em = emission_costs(ev["cands"], tips_st, grid, max_fret=max_fret)
                        ev["sf"] = min(ev["cands"], key=lambda c: (em[c], c[1]))
                    else:
                        ev["sf"] = min(ev["cands"], key=lambda c: (c[1], c[0]))
                last_audio_ev = ev
                last_audio_t = t_s
                tab_history.append(ev)
                next_ev_idx += 1

            active_cells = []
            if grid is not None:
                hl = []
                if tips is not None:
                    active_cells = map_fingertips_to_cells(tips, grid, max_fret=max_fret)
                    for fn, s_num, fr, _ in active_cells:
                        note_lbl = f"{fn} {midi_to_name(STANDARD_TUNING[s_num] + fr)}"
                        hl.append((s_num, fr, FINGER_COLORS[fn], note_lbl))
                # Highlight the recently plucked audio+vision note strongly for 0.6s
                if last_audio_ev is not None and (t_s - last_audio_t) <= 0.65 and last_audio_ev["sf"] is not None:
                    s_hit, f_hit = last_audio_ev["sf"]
                    c_hit = (0, 210, 255) if last_audio_ev["low_conf"] else (0, 255, 0)
                    hl.append((s_hit, f_hit, c_hit, f"PLUCK {last_audio_ev['note']}"))
                vis = draw_grid_overlay(vis, grid, highlight=hl)

            if tips is not None:
                for (x, y), fn in zip(tips, ("I", "M", "R", "P")):
                    cv2.circle(vis, (int(x), int(y)), 6, FINGER_COLORS[fn], -1, cv2.LINE_AA)
                    cv2.putText(vis, fn, (int(x) + 7, int(y) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, FINGER_COLORS[fn], 2, cv2.LINE_AA)

            # 4. FPS + HUD + live audio tab bar
            now = time.perf_counter()
            fps_hist.append(1.0 / max(1e-4, now - t_prev))
            t_prev = now
            show_ev = last_audio_ev if (last_audio_ev is not None and (t_s - last_audio_t) <= 0.9) else None
            vis = draw_hud(vis, float(np.mean(fps_hist)), grid is not None, live_track,
                           max_fret, active_cells, show_yolo, top_string,
                           last_audio_ev=show_ev, tab_history=tab_history)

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
        if is_video_file and (args.with_audio or args.decoded):
            mux_audio(Path(args.save), Path(args.source))
        print(f"Saved real-time demo video -> {args.save}")
    if not args.no_gui:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
