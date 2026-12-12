# TabSight

Automatic guitar tablature from cover videos (YOLOv8n-seg fret zones + MediaPipe fingertips + librosa pitch).

```
TabSight/
├── data/        audit_dataset.py (+ raw/ and processed/ datasets, git-ignored)
├── vision/      pilot_hands.py   -> later: YOLO training, fretboard grid
├── audio/       pilot_audio.py   -> onsets + pitch
├── fusion/      candidates.py    -> later: greedy + Viterbi decoders, tab renderer
├── eval/        (Day 7+) accuracy vs ground truth, baseline comparison
├── tabs/        ground-truth tab CSVs (one per clip)
├── recordings/  your videos + RECORDING_GUIDE.md
├── notebooks/   day1_colab.ipynb
└── outputs/     generated CSVs, plots, annotated videos (git-ignored)
```

## Day 1 checklist
1. [ ] Upload this folder to Google Drive, open `notebooks/day1_colab.ipynb` in Colab (T4 GPU)
2. [ ] Run env check + Roboflow download + `audit_dataset.py`
   - polygons, not boxes?
   - every Zone1-12 + Hand present in val/test? any very rare class?
   - leakage across splits? -> `--resplit`
3. [ ] Record 2-3 pilot clips following `recordings/RECORDING_GUIDE.md`
4. [ ] `pilot_audio.py` on each clip: onset count matches the tab? pitch accuracy >= 90%?
5. [ ] `pilot_hands.py` on each clip: fretting hand detected at >= 90% of onsets?
6. [ ] Write down what failed -> that decides Day 2 (camera angle, onset threshold, own labels)

All scripts also run locally: `pip install -r requirements.txt` (needs ffmpeg on PATH for video audio).
