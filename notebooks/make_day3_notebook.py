import json
from pathlib import Path

cells = [
    ("md", "# TabSight - Day 3: Fretboard Grid Reconstruction + 3-Decoder Tab Generation\n"
           "Upload the new files (`vision/fretboard_grid.py`, `fusion/decode_tab.py`, and this notebook) "
           "to `MyDrive/Colab Notebooks/TabSight/` first."),
    ("code", "from google.colab import drive\ndrive.mount('/content/drive')\n"
             "%cd \"/content/drive/MyDrive/Colab Notebooks/TabSight\"\n!pip -q install -r requirements.txt"),
    ("md", "## 1. Refresh audio notes & MediaPipe fingertips on `pilot01.mp4`\n"
           "Ensures `pilot01_notes.csv` and `pilot01_fingertips.csv` both come from your latest 16.7s `pilot01.mp4`."),
    ("code", "!python audio/pilot_audio.py --input recordings/pilot/pilot01.mp4 --gt tabs/pilot01.csv\n"
             "!python vision/pilot_hands.py --input recordings/pilot/pilot01.mp4 --notes outputs/pilot/pilot01_notes.csv"),
    ("md", "## 2. Build the 6-String x 12-Fret Grid (RANSAC 12-TET Scale Recovery)\n"
           "Recovers occluded/glare-washed `Zone1`-`Zone4` from `Zone5`-`zone12` and fits the tapered 6-string grid.\n"
           "- If your thickest string (Low E, String 6) is at the **bottom** instead of the top, pass `--top-string 1`."),
    ("code", "!python vision/fretboard_grid.py --weights runs/seg/baseline_n/weights/best.pt "
             "--video recordings/pilot/pilot01.mp4 --top-string 6"),
    ("code", "from IPython.display import Image, display\n"
             "display(Image('outputs/pilot/pilot01_grid.jpg', width=950))"),
    ("md", "## 3. End-to-End Fusion: Audio-Only vs. Greedy vs. Viterbi -> Editable Tab"),
    ("code", "!python fusion/decode_tab.py \\\n"
             "    --notes outputs/pilot/pilot01_notes.csv \\\n"
             "    --fingertips outputs/pilot/pilot01_fingertips.csv \\\n"
             "    --grid outputs/pilot/pilot01_grid.json \\\n"
             "    --gt tabs/pilot01.csv \\\n"
             "    --video recordings/pilot/pilot01.mp4"),
    ("code", "display(Image('outputs/pilot/pilot01_onsets.jpg', width=1100))"),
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

out = Path(__file__).resolve().parent / "day3_grid_and_fusion.ipynb"
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("wrote", out)
