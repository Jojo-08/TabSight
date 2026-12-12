import json
from pathlib import Path

cells = [
    ("md", "# TabSight - Day 2: fine-tune YOLOv8n-seg (Colab, T4 GPU)\n"
           "Runtime -> Change runtime type -> **T4 GPU**. Re-upload the updated `TabSight` files to Drive first."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"
             "%cd \"/content/drive/MyDrive/Colab Notebooks/TabSight\"\n!pip -q install -r requirements.txt"),
    ("md", "## 1. Fix the 505 box labels -> polygons\n"
           "Written to `/content` (local disk) because training straight from Drive is very slow."),
    ("code", "!python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_poly\n"
             "!python data/audit_dataset.py --root /content/fretboard_poly | head -n 12"),
    ("md", "## 2. Stage 1: fine-tune YOLOv8n-seg (COCO weights -> fret zones)\n~15-25 min on a T4. "
           "Weights are saved to Drive under `runs/seg/baseline_n/`."),
    ("code", "!python vision/train_yolo.py --data /content/fretboard_poly/data.yaml --name baseline_n --epochs 60"),
    ("code", "from IPython.display import Image, display\n"
             "for f in ['results.png', 'MaskPR_curve.png', 'confusion_matrix_normalized.png']:\n"
             "    p = f'runs/seg/baseline_n/{f}'\n"
             "    try: display(Image(p, width=900))\n"
             "    except Exception: print('missing', p)"),
    ("md", "## 3. Domain-gap check on YOUR video (no labels needed)"),
    ("code", "!python vision/check_domain_gap.py --weights runs/seg/baseline_n/weights/best.pt "
             "--video recordings/pilot/pilot01.mp4 --n 40"),
    ("code", "import glob\nfor p in sorted(glob.glob('outputs/domain_gap/pilot01/overlays/*.jpg'))[::8]:\n"
             "    display(Image(p, width=700))"),
    ("md", "## 4. (Optional, if time) comparison runs for the report\nEach adds a row to `runs/seg/experiments.csv`."),
    ("code", "# Model size comparison\n"
             "# !python vision/train_yolo.py --data /content/fretboard_poly/data.yaml --model yolov8s-seg.pt --name baseline_s\n"
             "# Augmentation ablation: no horizontal flip\n"
             "# !python vision/train_yolo.py --data /content/fretboard_poly/data.yaml --name noflip --fliplr 0"),
    ("code", "import pandas as pd\npd.read_csv('runs/seg/experiments.csv')"),
    ("md", "## 5. Re-check audio with the new onset filter"),
    ("code", "!python audio/pilot_audio.py --input recordings/pilot/pilot01.mp4 --gt tabs/pilot01.csv"),
]

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": []}
for kind, src in cells:
    c = {"cell_type": "markdown" if kind == "md" else "code", "metadata": {},
         "source": src.splitlines(keepends=True)}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)

out = Path(__file__).resolve().parent / "day2_train_yolo.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
