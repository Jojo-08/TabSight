import json
from pathlib import Path

cells = [
    ("md", "# TabSight - Day 1 (Colab)\nRuntime -> Change runtime type -> **T4 GPU**.\n\n"
           "Upload the `TabSight` folder to Google Drive (`MyDrive/TabSight`) first."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n%cd /content/drive/MyDrive/TabSight"),
    ("code", "!pip -q install -r requirements.txt"),
    ("md", "## 1. Environment check"),
    ("code", "import torch, ultralytics, mediapipe, librosa, cv2\n"
             "print('torch', torch.__version__, '| CUDA:', torch.cuda.is_available(),\n"
             "      torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')\n"
             "print('ultralytics', ultralytics.__version__, '| mediapipe', mediapipe.__version__,\n"
             "      '| librosa', librosa.__version__, '| opencv', cv2.__version__)\n"
             "!ffmpeg -version | head -n 1"),
    ("md", "## 2. Download Roboflow Guitar Fretboard v4 (YOLOv8 segmentation format)\n"
           "Get your private API key from Roboflow -> Settings -> API Keys. Add it under Colab "
           "**Secrets** (key icon) as `ROBOFLOW_API_KEY`, or paste when prompted."),
    ("code", "import os\ntry:\n    from google.colab import userdata\n    key = userdata.get('ROBOFLOW_API_KEY')\n"
             "except Exception:\n    from getpass import getpass\n    key = getpass('Roboflow API key: ')\n\n"
             "from roboflow import Roboflow\nrf = Roboflow(api_key=key)\n"
             "ds = rf.workspace('ghaleb').project('guitar-fretboard').version(4).download(\n"
             "    'yolov8', location='data/raw/guitar-fretboard-4')\nprint(ds.location)"),
    ("md", "## 3. Audit: polygons? class balance? leakage?"),
    ("code", "!python data/audit_dataset.py --root data/raw/guitar-fretboard-4"),
    ("code", "# Look at filenames to see whether they encode a source video / frame number\n"
             "import os\nprint(sorted(os.listdir('data/raw/guitar-fretboard-4/train/images'))[:20])"),
    ("code", "# If leakage was reported, build a leak-free split (add --group-regex if filenames encode videos)\n"
             "!python data/audit_dataset.py --root data/raw/guitar-fretboard-4 --resplit data/processed/fretboard_clean"),
    ("md", "## 4. Quick visual check of a few labels"),
    ("code", "import cv2, numpy as np, random, matplotlib.pyplot as plt\nfrom pathlib import Path\n"
             "root = Path('data/raw/guitar-fretboard-4/train')\nimgs = random.sample(sorted((root/'images').iterdir()), 4)\n"
             "fig, axs = plt.subplots(1, 4, figsize=(20, 5))\nfor ax, p in zip(axs, imgs):\n"
             "    im = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB); h, w = im.shape[:2]\n"
             "    lbl = root/'labels'/(p.stem + '.txt')\n"
             "    for line in (lbl.read_text().splitlines() if lbl.exists() else []):\n"
             "        v = line.split(); c = int(v[0]); pts = (np.array(v[1:], float).reshape(-1, 2) * [w, h]).astype(int)\n"
             "        cv2.polylines(im, [pts], True, tuple(int(x) for x in np.random.RandomState(c).randint(50, 255, 3)), 2)\n"
             "        cv2.putText(im, str(c), tuple(pts[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)\n"
             "    ax.imshow(im); ax.set_title(p.name[:30]); ax.axis('off')"),
    ("md", "## 5. Pilot clips\nUpload your pilot videos to `recordings/pilot/` and tabs to `tabs/`."),
    ("code", "!python fusion/candidates.py | tail -n 3\n"
             "!python audio/pilot_audio.py --input recordings/pilot/pilot01.mp4 --gt tabs/pilot01.csv"),
    ("code", "!python vision/pilot_hands.py --input recordings/pilot/pilot01.mp4 --notes outputs/pilot/pilot01_notes.csv"),
    ("code", "from IPython.display import Image\nImage('outputs/pilot/pilot01_audio.png')"),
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

out = Path(__file__).resolve().parents[0] / "day1_colab.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
