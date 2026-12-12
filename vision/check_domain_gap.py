"""Domain-gap check: run the trained model on frames from YOUR video.

No labels needed. It tells you whether the public-data model already works on your
guitar/camera, and saves raw frames you can label for Stage-2 fine-tuning.

Outputs:
  <out>/overlays/   frames with predicted masks (look at these!)
  <out>/raw/        the same frames un-annotated -> upload to Roboflow/CVAT to label
  summary printed: zones found per frame, mean confidence, which zones are missed

Usage:
  python vision/check_domain_gap.py --weights runs/seg/baseline_n/weights/best.pt \
      --video recordings/pilot/pilot01.mp4 --n 40
"""
import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--video", required=True)
    ap.add_argument("--n", type=int, default=40, help="Number of evenly spaced frames to test")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    vid = Path(args.video)
    out = Path(args.out or f"outputs/domain_gap/{vid.stem}")
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    (out / "raw").mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(vid))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, total - 1, min(args.n, total)).astype(int)
    model = YOLO(args.weights)
    names = model.names

    per_frame, confs, seen = [], [], Counter()
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if not ok:
            continue
        cv2.imwrite(str(out / "raw" / f"{vid.stem}_f{i:05d}.jpg"), frame)
        r = model.predict(frame, conf=args.conf, verbose=False)[0]
        cls = [] if r.boxes is None else r.boxes.cls.int().tolist()
        per_frame.append(len(set(cls)))
        if r.boxes is not None and len(r.boxes):
            confs.extend(r.boxes.conf.tolist())
        seen.update(set(cls))
        cv2.imwrite(str(out / "overlays" / f"{vid.stem}_f{i:05d}.jpg"), r.plot())
    cap.release()

    n = len(per_frame)
    print(f"{vid.name}: tested {n} frames (conf >= {args.conf})")
    print(f"Distinct zones per frame: mean {np.mean(per_frame):.1f}, min {min(per_frame)}, max {max(per_frame)}"
          f"  (frets 0-7 in view -> expect ~7)")
    print(f"Frames with 0 zones: {sum(p == 0 for p in per_frame)}/{n}")
    print(f"Mean detection confidence: {np.mean(confs) if confs else 0:.2f}")
    print("Zone found in % of frames:")
    for c in sorted(names):
        print(f"   {names[c]:<8} {seen[c] / max(n, 1):>5.0%}")
    print(f"\nLook at {out / 'overlays'} - masks should sit on the right frets in the right order.")
    print(f"Raw frames for labeling -> {out / 'raw'}")


if __name__ == "__main__":
    main()
