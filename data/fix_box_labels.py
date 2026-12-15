"""Make every label a polygon so YOLOv8-seg can use it, with optional video-grouped resplitting.

Roboflow guitar-fretboard v4 mixes ~5% plain boxes (cls cx cy w h) with polygons.
YOLOv8-seg treats a 4-number line as a broken 2-point "polygon", so we convert each
box to its 4-corner rectangle and copy the dataset to --dst. Polygons are left as-is.

With --split-by-video:
  Re-splits the dataset strictly by source YouTube video ID (e.g. yt-2AilSru0ezs) so
  ZERO videos overlap across train/valid/test, and deduplicates Roboflow's 3x augmented
  copies inside valid and test (keeping 1 unique copy per base frame).

Usage:
  # Default Roboflow split (polygon fix only)
  python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_poly

  # Leak-free video-grouped split (fulfills proposal Section 4)
  python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_vid_split --split-by-video
"""
import argparse
import random
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_dataset import IMG_EXTS, load_names  # noqa: E402

SPLITS = ("train", "valid", "test")


def box_to_poly(cx, cy, w, h):
    c = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    x1, y1, x2, y2 = c(cx - w / 2), c(cy - h / 2), c(cx + w / 2), c(cy + h / 2)
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def convert_label_file(lbl_src: Path, lbl_dst: Path):
    lines = []
    kept = conv = dropped = 0
    for line in (lbl_src.read_text(encoding="utf-8").splitlines() if lbl_src.exists() else []):
        v = line.split()
        if not v:
            continue
        coords = [float(x) for x in v[1:]]
        if len(coords) == 4:
            lines.append(v[0] + " " + " ".join(f"{x:.6f}" for x in box_to_poly(*coords)))
            conv += 1
        elif len(coords) >= 6 and len(coords) % 2 == 0:
            lines.append(line.strip())
            kept += 1
        else:
            dropped += 1
    lbl_dst.write_text("\n".join(lines) + "\n" if lines else "", encoding="utf-8")
    return kept, conv, dropped


def video_id_for(stem: str, pattern: str):
    base = stem.split(".rf.")[0]
    m = re.match(pattern, base)
    return m.group(1) if m else base


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--split-by-video", action="store_true",
                    help="Group images strictly by source video ID (zero video leakage across splits)")
    ap.add_argument("--video-regex", default=r"^(yt-.+)-\d+_",
                    help="Regex with 1 capture group extracting the source video ID from filename stem")
    ap.add_argument("--val-videos", type=int, default=1, help="Number of whole videos held out for valid")
    ap.add_argument("--test-videos", type=int, default=2, help="Number of whole videos held out for test")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    src, dst = Path(args.src), Path(args.dst)
    names = load_names(src)
    if not names:
        raise SystemExit(f"Could not read class names from {src / 'data.yaml'}")

    if dst.exists():
        shutil.rmtree(dst)

    assignments = defaultdict(list)

    if not args.split_by_video:
        for split in SPLITS:
            if not (src / split / "images").exists():
                continue
            for img in sorted(p for p in (src / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
                lbl = src / split / "labels" / (img.stem + ".txt")
                assignments[split].append((img, lbl))
    else:
        by_video = defaultdict(list)
        for orig_split in SPLITS:
            if not (src / orig_split / "images").exists():
                continue
            for img in sorted(p for p in (src / orig_split / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
                lbl = src / orig_split / "labels" / (img.stem + ".txt")
                vid = video_id_for(img.stem, args.video_regex)
                by_video[vid].append((orig_split, img, lbl))

        vids = sorted(by_video.keys())
        rng = random.Random(args.seed)
        rng.shuffle(vids)
        if len(vids) < args.val_videos + args.test_videos + 1:
            raise SystemExit(f"Not enough videos ({len(vids)}) for val={args.val_videos}, test={args.test_videos}")

        test_vids = set(vids[:args.test_videos])
        val_vids = set(vids[args.test_videos:args.test_videos + args.val_videos])
        train_vids = set(vids[args.test_videos + args.val_videos:])

        print(f"Video-grouped split ({len(vids)} total videos, seed={args.seed}):")
        print(f"  train videos ({len(train_vids)}): {sorted(train_vids)}")
        print(f"  valid videos ({len(val_vids)}): {sorted(val_vids)}")
        print(f"  test  videos ({len(test_vids)}): {sorted(test_vids)}\n")

        for vid, items in sorted(by_video.items()):
            target = "test" if vid in test_vids else ("valid" if vid in val_vids else "train")
            if target == "train":
                for _, img, lbl in items:
                    assignments["train"].append((img, lbl))
            else:
                # Deduplicate Roboflow 3x augmented copies inside valid/test -> 1 copy per unique base frame
                by_base = defaultdict(list)
                for orig_split, img, lbl in items:
                    base = img.stem.split(".rf.")[0]
                    prio = 0 if orig_split in ("valid", "test") else 1
                    by_base[base].append((prio, img, lbl))
                for base in sorted(by_base):
                    _, img, lbl = sorted(by_base[base], key=lambda x: (x[0], x[1].name))[0]
                    assignments[target].append((img, lbl))

    for split in SPLITS:
        items = assignments.get(split, [])
        if not items:
            continue
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        kept = conv = dropped = 0
        for img, lbl in items:
            shutil.copy2(img, dst / split / "images" / img.name)
            k, c, d = convert_label_file(lbl, dst / split / "labels" / (img.stem + ".txt"))
            kept += k
            conv += c
            dropped += d
        print(f"{split:<6} images={len(items):>4}  polygons kept={kept:>5}  boxes converted={conv:>4}  dropped={dropped}")

    (dst / "data.yaml").write_text(
        f"path: {dst.resolve().as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(names)}\nnames: [{', '.join(repr(n) for n in names)}]\n", encoding="utf-8")
    print(f"\nWrote {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
