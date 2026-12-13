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

