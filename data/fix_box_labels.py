"""Make every label a polygon so YOLOv8-seg can use it.

Roboflow guitar-fretboard v4 mixes ~5% plain boxes (cls cx cy w h) with polygons.
YOLOv8-seg treats a 4-number line as a broken 2-point "polygon", so we convert each
box to its 4-corner rectangle and copy the dataset to --dst. Polygons are left as-is.

Usage:
  python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_poly
"""
import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_dataset import IMG_EXTS, load_names  # noqa: E402

SPLITS = ("train", "valid", "test")


def box_to_poly(cx, cy, w, h):
    c = lambda v: min(1.0, max(0.0, v))  # noqa: E731
    x1, y1, x2, y2 = c(cx - w / 2), c(cy - h / 2), c(cx + w / 2), c(cy + h / 2)
    return [x1, y1, x2, y1, x2, y2, x1, y2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    src, dst = Path(args.src), Path(args.dst)
    names = load_names(src)
    if not names:
        raise SystemExit(f"Could not read class names from {src / 'data.yaml'}")

    for split in SPLITS:
        if not (src / split / "images").exists():
            continue
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        n_img = kept = conv = dropped = 0
        for img in sorted(p for p in (src / split / "images").iterdir() if p.suffix.lower() in IMG_EXTS):
            shutil.copy2(img, dst / split / "images" / img.name)
            n_img += 1
            lbl = src / split / "labels" / (img.stem + ".txt")
            lines = []
            for line in (lbl.read_text().splitlines() if lbl.exists() else []):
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
            (dst / split / "labels" / (img.stem + ".txt")).write_text("\n".join(lines) + "\n" if lines else "")
        print(f"{split:<6} images={n_img:>4}  polygons kept={kept:>5}  boxes converted={conv:>4}  dropped={dropped}")

    (dst / "data.yaml").write_text(
        f"path: {dst.resolve().as_posix()}\ntrain: train/images\nval: valid/images\ntest: test/images\n"
        f"nc: {len(names)}\nnames: [{', '.join(repr(n) for n in names)}]\n", encoding="utf-8")
    print(f"\nWrote {dst / 'data.yaml'}")


if __name__ == "__main__":
    main()
