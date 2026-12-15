import json
from pathlib import Path

cells = [
    ("md", "# TabSight - Day 4: Video-Grouped Split, YOLOv8 Ablations, 20-Clip Benchmark & Real-Time Demo\n"
           "Make sure your latest code (`git pull` or Google Drive sync) is up to date before running."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"
             "%cd \"/content/drive/MyDrive/Colab Notebooks/TabSight\"\n!pip -q install -r requirements.txt"),
    ("md", "## 1. Build Both Local Polygon Datasets (Default Split + Leak-Free Video-Grouped Split)\n"
           "- `/content/fretboard_poly`: Roboflow default split (all 10 YouTube videos span train/val/test)\n"
           "- `/content/fretboard_vid_split`: **Strict video-grouped split** (7 train / 1 val / 2 test YouTube videos, "
           "zero shared guitars across splits, val/test deduplicated to 1 copy per base frame — fulfills proposal Section 4)"),
    ("code", "import os\n"
             "if not os.path.exists('/content/fretboard_poly/data.yaml'):\n"
             "    !python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_poly\n"
             "if not os.path.exists('/content/fretboard_vid_split/data.yaml'):\n"
             "    !python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_vid_split --split-by-video\n"
             "!python data/audit_dataset.py --root /content/fretboard_vid_split --group-regex \"^(yt-.+)-\\d+_\" | tail -n 8"),
    ("md", "## 2. YOLOv8 Deep CV Experiments\n"
           "All experiments log to `runs/seg/experiments.csv`:\n"
           "- **2A (`vid_split_n`):** Leak-free video-grouped split (unseen YouTube guitars!) — compare directly vs. default-split `baseline_n` (`0.997`)\n"
           "- **2B (`scratch_n`):** From-scratch random init (`yolov8n-seg.yaml`) vs. COCO pretrained\n"
           "- **2C (`noflip_n`):** Augmentation ablation (`--fliplr 0`, preserves Nut->Bridge left/right direction)"),
    ("code", "# Experiment 2A (PRIORITY): Leak-free video-grouped split (evaluates on unseen test videos)\n"
             "!python vision/train_yolo.py --data /content/fretboard_vid_split/data.yaml \\\n"
             "    --model yolov8n-seg.pt --name vid_split_n --epochs 60 --split test"),
    ("code", "# Experiment 2B: Transfer learning vs. from-scratch (on video-grouped split, val)\n"
             "!python vision/train_yolo.py --data /content/fretboard_vid_split/data.yaml \\\n"
             "    --model yolov8n-seg.yaml --name scratch_vid_n --epochs 60 --split val"),
    ("code", "# Experiment 2C: No horizontal flip ablation (on video-grouped split, val)\n"
             "!python vision/train_yolo.py --data /content/fretboard_vid_split/data.yaml \\\n"
             "    --model yolov8n-seg.pt --name noflip_vid_n --epochs 60 --fliplr 0 --split val\n\n"
             "import pandas as pd\n"
             "pd.read_csv('runs/seg/experiments.csv')"),
    ("md", "## 3. Batch Benchmark on Unseen Test Clips (Frets 0-5)\n"
           "Record `riff01.mp4` .. `riff20.mp4` using `recordings/TEST_RIFFS_SHEET.txt` and put them in `recordings/test/`.\n"
           "Intermediate files are cached in `outputs/eval/clips/`, so re-running after disconnects never loses progress."),
    ("code", "# Quick smoke test on pilot01 cached outputs first (~2s)\n"
             "!python eval/run_benchmark.py --tabs tabs --cache outputs/pilot --out outputs/eval_pilot --max-fret 5 --sweep"),
    ("code", "# Full unseen 20-clip benchmark (recordings/test/riff01.mp4 .. riff20.mp4)\n"
             "!python eval/run_benchmark.py \\\n"
             "    --videos recordings/test \\\n"
             "    --tabs tabs/test \\\n"
             "    --weights runs/seg/baseline_n/weights/best.pt \\\n"
             "    --max-fret 5 \\\n"
             "    --top-string 6 \\\n"
             "    --out outputs/eval"),
    ("code", "from IPython.display import Image, Markdown, display\n"
             "display(Markdown(open('outputs/eval/summary_table.md').read()))\n"
             "for img in ['outputs/eval/method_comparison.png', 'outputs/eval/error_breakdown.png']:\n"
             "    try: display(Image(img, width=820))\n"
             "    except Exception: pass"),
    ("md", "## 4. Optional Stretch Goal: Frets 0-12 Evaluation\n"
           "Upload `stretch01.mp4` .. `stretch05.mp4` to `recordings/stretch/` and run with `--max-fret 12`."),
    ("code", "# !python eval/run_benchmark.py \\\n"
             "#     --videos recordings/stretch \\\n"
             "#     --tabs tabs/stretch \\\n"
             "#     --weights runs/seg/baseline_n/weights/best.pt \\\n"
             "#     --max-fret 12 \\\n"
             "#     --top-string 6 \\\n"
             "#     --cache outputs/eval_stretch/clips \\\n"
             "#     --out outputs/eval_stretch"),
    ("md", "## 5. Real-Time Detector Preview Video & Demo GIF Export (Headless)\n"
           "Renders the live webcam HUD on `pilot01.mp4` and slices a lightweight GIF (`demo/detection.gif`) for README.md."),
    ("code", "!python vision/demo_realtime.py \\\n"
             "    --weights runs/seg/baseline_n/weights/best.pt \\\n"
             "    --source recordings/pilot/pilot01.mp4 \\\n"
             "    --save outputs/pilot/pilot01_realtime_demo.mp4 \\\n"
             "    --no-gui\n"
             "!mkdir -p demo && ffmpeg -y -loglevel error -ss 4 -t 5 -i outputs/pilot/pilot01_realtime_demo.mp4 "
             "-vf \"fps=12,scale=640:-1:flags=lanczos\" demo/detection.gif && ls -lh demo/detection.gif"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "accelerator": "GPU",
        "colab": {"provenance": []},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
    },
    "cells": [],
}
for kind, src in cells:
    c = {
        "cell_type": "markdown" if kind == "md" else "code",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    nb["cells"].append(c)

out = Path(__file__).resolve().parent / "day4_benchmark_and_ablations.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
