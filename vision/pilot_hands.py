"""Day-1 vision pilot: does MediaPipe track your fretting-hand fingertips at your camera angle?

Outputs (in --out):
  <clip>_hands.mp4       annotated video (fingertips 8/12/16/20 labelled I/M/R/P)
  <clip>_fingertips.csv  per-frame fingertip pixel coords for the fretting hand (reused later in fusion)

Prints detection rate (all frames AND at note onsets, if you pass --notes from pilot_audio.py)
and fingertip jitter. Rough targets: >= 90% detection at onsets, low jitter while holding a note.

Usage:
  python vision/pilot_hands.py --input recordings/pilot/riff01.mp4 --notes outputs/pilot/riff01_notes.csv
"""
import argparse
import csv
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
             "hand_landmarker/float16/latest/hand_landmarker.task")
TIPS = {8: "I", 12: "M", 16: "R", 20: "P"}  # index, middle, ring, pinky (thumb is behind the neck)


def ensure_model(path: Path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading hand landmarker model -> {path}")
        urllib.request.urlretrieve(MODEL_URL, path)
    return path


def pick_hand(result, w, h, want: str, side: str = "left"):
    """Return (landmarks_px, label) of the fretting hand, or (None, None)."""
    hands = []
    for lms, hd in zip(result.hand_landmarks, result.handedness):
        pts = np.array([[p.x * w, p.y * h] for p in lms])
        hands.append((pts, hd[0].category_name))
    if not hands:
        return None, None
    if want in ("Left", "Right"):
        for pts, label in hands:
            if label == want:
                return pts, label
        return None, None
    if side == "left":
        # Pick the leftmost hand (headstock/fretting side) and reject a lone picking hand on the far right
        cand = min(hands, key=lambda t: float(t[0][list(TIPS), 0].mean()))
        if float(cand[0][list(TIPS), 0].mean()) > 0.65 * w:
            return None, None
        return cand
    if side == "right":
        cand = max(hands, key=lambda t: float(t[0][list(TIPS), 0].mean()))
        if float(cand[0][list(TIPS), 0].mean()) < 0.35 * w:
            return None, None
        return cand
    # "auto": take the hand whose fingertips are most spread along the neck
    return max(hands, key=lambda t: np.ptp(t[0][list(TIPS)], axis=0).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--notes", default=None, help="<clip>_notes.csv from pilot_audio.py")
    ap.add_argument("--out", default="outputs/pilot")
    ap.add_argument("--model", default="models/hand_landmarker.task")
    ap.add_argument("--fretting-hand", default="any", choices=["any", "Left", "Right"],
                    help="MediaPipe handedness label of the fretting hand. Labels assume a mirrored "
                         "(selfie) image, so on a normal camera they may be swapped - check the video.")
    ap.add_argument("--fretting-side", default="left", choices=["left", "right", "auto"],
                    help="Side of the image where the fretting hand/headstock sits (default 'left')")
    ap.add_argument("--min-conf", type=float, default=0.3)
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out / f"{src.stem}_hands.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    opts = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(Path(args.model)))),
        running_mode=vision.RunningMode.VIDEO, num_hands=2,
        min_hand_detection_confidence=args.min_conf, min_hand_presence_confidence=args.min_conf,
        min_tracking_confidence=args.min_conf)

    per_frame = []  # None or (4,2) fingertip array
    labels_seen = {}
    with vision.HandLandmarker.create_from_options(opts) as lm:
        idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(idx * 1000 / fps))
            for lms, hd in zip(res.hand_landmarks, res.handedness):
                labels_seen[hd[0].category_name] = labels_seen.get(hd[0].category_name, 0) + 1
                for p in lms:
                    cv2.circle(frame, (int(p.x * w), int(p.y * h)), 2, (160, 160, 160), -1)
            pts, label = pick_hand(res, w, h, args.fretting_hand, side=args.fretting_side)
            if pts is not None:
                tips = pts[list(TIPS)]
                per_frame.append(tips)
                for (x, y), name in zip(tips, TIPS.values()):
                    cv2.circle(frame, (int(x), int(y)), 6, (0, 255, 0), -1)
                    cv2.putText(frame, name, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"fretting hand: {label}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                per_frame.append(None)
                cv2.putText(frame, "NO FRETTING HAND", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            writer.write(frame)
            idx += 1
    cap.release()
    writer.release()

    n = len(per_frame)
    det = [p is not None for p in per_frame]
    with open(out / f"{src.stem}_fingertips.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s"] + [f"{n_}_{c}" for n_ in TIPS.values() for c in "xy"])
        for i, p in enumerate(per_frame):
            wr.writerow([i, f"{i / fps:.3f}"] + ([f"{v:.1f}" for v in p.ravel()] if p is not None else [""] * 8))

    print(f"{src.name}: {n} frames @ {fps:.1f} fps, {w}x{h}")
    print(f"Handedness labels seen (frames): {labels_seen}")
    print(f"Fretting-hand detection rate (all frames): {np.mean(det):.0%}")

    jit = [np.linalg.norm(per_frame[i] - per_frame[i - 1], axis=1).mean()
           for i in range(1, n) if det[i] and det[i - 1]]
    if jit:
        print(f"Fingertip jitter: median {np.median(jit):.1f}px/frame "
              f"(~{np.median(jit) / w:.1%} of width; fret width is often ~5-8% of frame)")

    if args.notes:
        with open(args.notes, newline="") as f:
            onset_frames = [int(round(float(r["time_s"]) * fps)) for r in csv.DictReader(f)]
        # a few frames after the pluck = finger is pressed, not hovering
        look = max(1, int(0.05 * fps))
        hit = [any(det[j] for j in range(fr, min(fr + look + 1, n))) for fr in onset_frames if fr < n]
        print(f"Detection at note onsets: {sum(hit)}/{len(hit)} = {np.mean(hit) if hit else 0:.0%}")
    print(f"Annotated video -> {out / f'{src.stem}_hands.mp4'}")


if __name__ == "__main__":
    main()
