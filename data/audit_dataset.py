"""Audit a YOLOv8 segmentation dataset (Roboflow export) before training.

Checks:
  1. Label type: polygons (segmentation) vs plain boxes (detection only)
  2. Per-class instance counts and images-per-class, per split
  3. Images with no label file / empty labels
  4. LEAKAGE: the same source image (or source video) appearing in more than one split.
     Roboflow names augmented copies like  frame12_jpg.rf.<hash>.jpg  -> source "frame12_jpg".

Optional --resplit writes a leak-free copy, splitting by source group.

Usage:
  python data/audit_dataset.py --root data/raw/guitar-fretboard-4
  python data/audit_dataset.py --root data/raw/guitar-fretboard-4 --group-regex "^(.*?)[_-]?\\d+_(jpg|png|jpeg)$"
  python data/audit_dataset.py --root data/raw/guitar-fretboard-4 --resplit data/processed/fretboard_clean
"""
import argparse
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLIT_DIRS = {"train": "train", "val": "valid", "test": "test"}


def load_names(root: Path):
    yml = root / "data.yaml"
    if not yml.exists():
        return None
    text = yml.read_text(encoding="utf-8")
    try:
        import yaml
        names = yaml.safe_load(text).get("names")
        return list(names.values()) if isinstance(names, dict) else list(names)
    except ImportError:
        pass
    # Fallback parser (inline list or block list)
    m = re.search(r"^names:\s*\[(.*?)\]", text, re.M | re.S)
    if m:
        return [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
    m = re.search(r"^names:\s*\n((?:\s*(?:-|\d+:).*\n?)+)", text, re.M)
    if m:
        return [re.sub(r"^\s*(-|\d+:)\s*", "", l).strip().strip("'\"")
                for l in m.group(1).splitlines() if l.strip()]
    return None


def source_key(stem: str, group_regex):
    key = stem.split(".rf.")[0]  # strip Roboflow augmentation hash
    if group_regex:
        m = re.match(group_regex, key)
        if m:
            key = m.group(1)
    return key


def scan_split(root: Path, split_dir: str):
    img_dir, lbl_dir = root / split_dir / "images", root / split_dir / "labels"
    if not img_dir.exists():
        return None
    items = []
    for img in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS):
        lbl = lbl_dir / (img.stem + ".txt")
        rows = []
        if lbl.exists():
            for line in lbl.read_text().splitlines():
                parts = line.split()
                if parts:
                    rows.append((int(float(parts[0])), len(parts) - 1))
        items.append({"img": img, "lbl": lbl if lbl.exists() else None, "rows": rows})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="Folder containing data.yaml and train/valid/test")
    ap.add_argument("--group-regex", default=None,
                    help="Regex with one group to map a source name to a source VIDEO "
                         "(e.g. strip trailing frame numbers). Default: group by source image only.")
    ap.add_argument("--resplit", default=None, help="Write a leak-free, group-split copy here")
    ap.add_argument("--ratios", default="0.8,0.1,0.1")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    root = Path(args.root)
    names = load_names(root)
    print(f"Dataset: {root.resolve()}")
    print(f"Classes ({len(names) if names else '?'}): {names}\n")

    splits = {s: scan_split(root, d) for s, d in SPLIT_DIRS.items()}
    splits = {s: v for s, v in splits.items() if v is not None}
    if not splits:
        raise SystemExit("No train/valid/test image folders found. Check --root.")

    # 1-3: label types, class counts, empties
    n_cls = len(names) if names else 1 + max((c for v in splits.values() for it in v for c, _ in it["rows"]), default=0)
    print(f"{'split':<6}{'images':>8}{'no_lbl':>8}{'empty':>7}{'polys':>8}{'boxes':>7}{'bad':>5}")
    inst = {s: Counter() for s in splits}
    imgs_with = {s: Counter() for s in splits}
    for s, items in splits.items():
        poly = box = bad = nolbl = empty = 0
        for it in items:
            if it["lbl"] is None:
                nolbl += 1
            elif not it["rows"]:
                empty += 1
            for c, n in it["rows"]:
                inst[s][c] += 1
                if n == 4:
                    box += 1
                elif n >= 6 and n % 2 == 0:
                    poly += 1
                else:
                    bad += 1
            for c in {c for c, _ in it["rows"]}:
                imgs_with[s][c] += 1
        print(f"{s:<6}{len(items):>8}{nolbl:>8}{empty:>7}{poly:>8}{box:>7}{bad:>5}")

    total_box = sum(1 for v in splits.values() for it in v for _, n in it["rows"] if n == 4)
    if total_box:
        print(f"\n[WARN] {total_box} labels are plain boxes, not polygons. "
              "YOLOv8-seg needs polygons: re-export as 'YOLOv8' segmentation format.")

    print("\nPer-class instances (images containing class):")
    header = f"{'id':>3} {'class':<12}" + "".join(f"{s:>14}" for s in splits)
    print(header)
    for c in range(n_cls):
        name = names[c] if names and c < len(names) else str(c)
        row = "".join(f"{inst[s][c]:>7} ({imgs_with[s][c]:>4})" for s in splits)
        print(f"{c:>3} {name:<12}{row}")
    rare = [names[c] if names else c for c in range(n_cls) if sum(inst[s][c] for s in splits) < 50]
    if rare:
        print(f"\n[WARN] Classes with < 50 total instances: {rare}")
    missing_eval = [names[c] if names else c for c in range(n_cls)
                    if any(inst[s][c] == 0 for s in splits if s != "train")]
    if missing_eval:
        print(f"[WARN] Classes absent from val or test (mAP for them is meaningless): {missing_eval}")

    # 4: leakage
    groups = defaultdict(lambda: defaultdict(list))
    for s, items in splits.items():
        for it in items:
            groups[source_key(it["img"].stem, args.group_regex)][s].append(it)
    leaked = {k: v for k, v in groups.items() if len(v) > 1}
    sizes = Counter(sum(len(x) for x in v.values()) for v in groups.values())
    print(f"\nSource groups: {len(groups)} (images per group: {dict(sorted(sizes.items()))})")
    if leaked:
        n_img = sum(len(x) for v in leaked.values() for x in v.values())
        print(f"[LEAK] {len(leaked)} source groups ({n_img} images) appear in more than one split. Examples:")
        for k, v in list(leaked.items())[:8]:
            print(f"   {k}: " + ", ".join(f"{s}={len(x)}" for s, x in v.items()))
        print("   -> Re-run with --resplit to build a leak-free split.")
    else:
        print("[OK] No source group appears in more than one split.")
    if not args.group_regex:
        print("   Note: this only catches augmented copies of the same image. Look at a few filenames;\n"
              "   if they encode a video/frame number, pass --group-regex to group by video.")

    # Optional resplit
    if args.resplit:
        r = [float(x) for x in args.ratios.split(",")]
        keys = sorted(groups)
        random.Random(args.seed).shuffle(keys)
        n = len(keys)
        cut1, cut2 = int(r[0] * n), int((r[0] + r[1]) * n)
        if n >= 3:  # guarantee at least one group in val and test
            cut1 = min(cut1, n - 2)
            cut2 = max(cut1 + 1, min(cut2, n - 1))
        assign = {k: ("train" if i < cut1 else "val" if i < cut2 else "test") for i, k in enumerate(keys)}
        out = Path(args.resplit)
        counts = Counter()
        for k, by_split in groups.items():
            dst = SPLIT_DIRS[assign[k]]
            for items in by_split.values():
                for it in items:
                    (out / dst / "images").mkdir(parents=True, exist_ok=True)
                    (out / dst / "labels").mkdir(parents=True, exist_ok=True)
                    shutil.copy2(it["img"], out / dst / "images" / it["img"].name)
                    if it["lbl"]:
                        shutil.copy2(it["lbl"], out / dst / "labels" / it["lbl"].name)
                    counts[assign[k]] += 1
        names_yaml = "[" + ", ".join(f"'{x}'" for x in (names or [])) + "]"
        (out / "data.yaml").write_text(
            f"path: {out.resolve().as_posix()}\ntrain: train/images\nval: valid/images\n"
            f"test: test/images\nnc: {len(names or [])}\nnames: {names_yaml}\n", encoding="utf-8")
        print(f"\nWrote leak-free split to {out}: {dict(counts)}")
        print("Tip: val/test now contain Roboflow-augmented copies too; that's OK for leakage, "
              "but for the cleanest numbers, evaluate on un-augmented frames (or your own frames).")


if __name__ == "__main__":
    main()
