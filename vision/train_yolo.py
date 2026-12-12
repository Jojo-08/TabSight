"""Fine-tune YOLOv8-seg on the fret-zone dataset, then score it on the held-out test split.

Usage (Colab):
  python vision/train_yolo.py --data /content/fretboard_poly/data.yaml --name baseline_n
  python vision/train_yolo.py --data ... --model yolov8s-seg.pt --name baseline_s      # model-size comparison
  python vision/train_yolo.py --data ... --name noflip --fliplr 0                      # augmentation ablation

Results go to <project>/<name>/ (weights/best.pt, results.csv, curves, val images)
and a one-line summary is appended to <project>/experiments.csv for your report table.
"""
import argparse
import csv
import time
from pathlib import Path

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="yolov8n-seg.pt", help="Pretrained COCO weights or a previous best.pt")
    ap.add_argument("--name", default="baseline_n")
    ap.add_argument("--project", default="runs/seg")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--fliplr", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="val", choices=["val", "test"],
                    help="Split to score after training (keep 'val' while tuning; use 'test' once at the end)")
    ap.add_argument("--eval-weights", default=None,
                    help="Skip training and only run evaluation on an existing best.pt")
    args = ap.parse_args()

    project_dir = Path(args.project).resolve()
    project_dir.mkdir(parents=True, exist_ok=True)

    if args.eval_weights:
        best_path = Path(args.eval_weights)
        train_min = 0.0
    else:
        t0 = time.time()
        model = YOLO(args.model)
        model.train(data=args.data, epochs=args.epochs, patience=args.patience, imgsz=args.imgsz,
                    batch=args.batch, fliplr=args.fliplr, seed=args.seed, deterministic=True,
                    project=str(project_dir), name=args.name, exist_ok=True, plots=True)
        train_min = (time.time() - t0) / 60
        best_path = Path(model.trainer.save_dir) / "weights" / "best.pt"

    best = YOLO(str(best_path))
    m = best.val(data=args.data, split=args.split, imgsz=args.imgsz, project=str(project_dir),
                 name=f"{args.name}_{args.split}", exist_ok=True, plots=True)

    names = best.names
    print(f"\n=== {args.name}: {args.split.upper()} split ===")
    print(f"mask mAP@0.5      = {m.seg.map50:.3f}   (proposal target >= 0.85)")
    print(f"mask mAP@0.5:0.95 = {m.seg.map:.3f}")
    print(f"box  mAP@0.5      = {m.box.map50:.3f}")
    print("Per-class mask mAP@0.5:0.95:")
    for i, ap_c in zip(m.seg.ap_class_index, m.seg.maps[m.seg.ap_class_index]):
        print(f"   {names[int(i)]:<8} {ap_c:.3f}")
    speed = m.speed.get("inference", float("nan"))
    print(f"Inference: {speed:.1f} ms/img | train time {train_min:.1f} min")

    log = Path(args.project) / "experiments.csv"
    new = not log.exists()
    with open(log, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["name", "model", "epochs", "imgsz", "fliplr", "mask_map50", "mask_map50_95",
                        "box_map50", "ms_per_img", "train_min"])
        w.writerow([args.name, args.model, args.epochs, args.imgsz, args.fliplr, f"{m.seg.map50:.4f}",
                    f"{m.seg.map:.4f}", f"{m.box.map50:.4f}", f"{speed:.1f}", f"{train_min:.1f}"])
    print(f"Logged -> {log}")


if __name__ == "__main__":
    main()
