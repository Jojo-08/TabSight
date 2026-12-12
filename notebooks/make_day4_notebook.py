import json
from pathlib import Path

cells = [
    ("md", "# TabSight - Day 4: YOLOv8 Ablations, 20-Clip Benchmark & Real-Time Demo\n"
           "Upload the new/updated files (`tabs/make_test_riffs.py`, `tabs/test/`, `tabs/stretch/`, "
           "`fusion/decode_tab.py`, `eval/run_benchmark.py`, `vision/demo_realtime.py`, `vision/train_yolo.py`, "
           "and this notebook) to `MyDrive/Colab Notebooks/TabSight/` first."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"
             "%cd \"/content/drive/MyDrive/Colab Notebooks/TabSight\"\n!pip -q install -r requirements.txt"),
    ("md", "## 1. Rebuild local polygon dataset (only needed if running Section 2 YOLO ablations)\n"
           "Colab resets `/content` on reconnect, so this copies the fixed polygon dataset to fast local SSD (~10s)."),
    ("code", "import os\n"
             "if not os.path.exists('/content/fretboard_poly/data.yaml'):\n"
             "    !python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst /content/fretboard_poly\n"
             "else:\n"
             "    print('Local /content/fretboard_poly already ready.')"),
    ("md", "## 2. YOLOv8 Deep CV Ablations (evaluated on `val` split to keep test hygiene)\n"
           "Compare against your existing COCO-pretrained `baseline_n` (`runs/seg/experiments.csv`):\n"
           "- **Transfer Learning vs. From-Scratch:** `--model yolov8n-seg.yaml` (random init, 60 epochs)\n"
           "- **Augmentation Ablation:** `--fliplr 0` (disables horizontal mirroring of neck)\n"
           "- **Model Size Tradeoff (optional):** `--model yolov8s-seg.pt` (~11.8M params vs ~3.3M nano)"),
    ("code", "# Experiment A: From-scratch YOLOv8n-seg (random weights, no COCO pretraining) ~20 min\n"
             "!python vision/train_yolo.py --data /content/fretboard_poly/data.yaml \\\n"
             "    --model yolov8n-seg.yaml --name scratch_n --epochs 60 --split val"),
    ("code", "# Experiment B: No horizontal flip augmentation (preserves Nut->Bridge left/right order) ~20 min\n"
             "!python vision/train_yolo.py --data /content/fretboard_poly/data.yaml \\\n"
             "    --model yolov8n-seg.pt --name noflip_n --epochs 60 --fliplr 0 --split val"),
    ("code", "# Experiment C (Optional): Larger YOLOv8s-seg backbone (accuracy vs FPS tradeoff)\n"
             "# !python vision/train_yolo.py --data /content/fretboard_poly/data.yaml \\\n"
             "#     --model yolov8s-seg.pt --name baseline_s --epochs 60 --split val\n\n"
             "import pandas as pd\n"
             "pd.read_csv('runs/seg/experiments.csv')"),
    ("md", "## 3. Batch Benchmark on Unseen Test Clips (Frets 0-5)\n"
           "Upload your recorded test videos (`riff01.mp4` .. `riff20.mp4`) to `recordings/test/`.\n"
           "All intermediate CSVs/JSONs are cached in `outputs/eval/clips/`, so re-running is safe after disconnects."),
    ("code", "# Quick smoke test on pilot01 cached outputs first (~2s)\n"
             "!python eval/run_benchmark.py --tabs tabs --cache outputs/pilot --out outputs/eval_pilot --max-fret 5 --sweep"),
    ("code", "# Full unseen test set benchmark (recordings/test/riff01.mp4 .. riff20.mp4)\n"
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
    ("md", "## 5. Real-Time Detector Preview Video (Colab Headless Export)\n"
           "Renders the exact live webcam overlay on `pilot01.mp4` so you can verify it before running "
           "`--source 0` live on your laptop webcam."),
    ("code", "!python vision/demo_realtime.py \\\n"
             "    --weights runs/seg/baseline_n/weights/best.pt \\\n"
             "    --source recordings/pilot/pilot01.mp4 \\\n"
             "    --save outputs/pilot/pilot01_realtime_demo.mp4 \\\n"
             "    --no-gui"),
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
