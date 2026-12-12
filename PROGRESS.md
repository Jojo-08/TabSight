# CSC173 Deep Computer Vision Project Progress Report
**Student:** Johann Sebastian Y. Geromo, 2023-0238  
**Date:** December 13, 2026  
**Repository:** https://github.com/Jojo-08/TabSight  

---

## 📊 Current Status
| Milestone | Status | Notes |
|-----------|--------|-------|
| Dataset Preparation & Audit | ✅ Completed | 922 Roboflow images audited (0 image leakage), 505 box labels converted to 4-corner polygons (`data/fix_box_labels.py`) |
| YOLOv8n-seg Fine-Tuning | ✅ Completed | 60 epochs completed on Colab T4 GPU (`baseline_n`); held-out test Mask mAP@0.5 = **0.997** (exceeds ≥ 0.85 target) |
| End-to-End Pilot Pipeline | ✅ Completed | Full audio + MediaPipe + RANSAC 12-TET fretboard grid + Viterbi tab decoder tested on `pilot01.mp4` (**12/12 = 100%** vs. **8/12 = 67%** audio-only) |
| YOLOv8 Ablation Experiments | ⏳ In Progress | Notebook ready (`day4_benchmark_and_ablations.ipynb`) for `from-scratch` (`yolov8n-seg.yaml`) & `no-flip` (`--fliplr 0`) comparisons |
| Unseen 20-Clip Benchmark | ⏳ Pending | 20 core test riffs (`tabs/test/`) + 5 stretch riffs (`tabs/stretch/`, frets 0–12) + `eval/run_benchmark.py` built; recording clips next |
| Real-Time Webcam Demo | ✅ Built / Testing | `vision/demo_realtime.py` implemented (live grid lock + fingertip-to-note HUD); ready for live webcam test |

---

## 1. Dataset Progress
- **Total public images:** 922 images from [Roboflow Guitar Fretboard v4](https://universe.roboflow.com/ghaleb/guitar-fretboard/dataset/4) (384 unique source groups: 269 base images × 3 augmentations in `train`, 115 unaugmented singles across `val` and `test`).
- **Train/Val/Test split:** 807 / 79 / 36 (87.5% / 8.6% / 3.9%). Verified via `data/audit_dataset.py` that **no source image appears in more than one split** and all 12 classes are balanced (~795–810 instances/class in `train`, 78–80 in `val`, 36 in `test`).
- **Classes implemented:** 12 fret-zone segmentation classes: `Zone1`–`Zone9`, `zone10`–`zone12`. *(Roboflow v4 does not contain a `Hand` class; fretting-hand fingertips are tracked using pretrained MediaPipe Hand Landmarker landmarks 8, 12, 16, 20.)*
- **Self-recorded evaluation data:**
  - `pilot01.mp4` (16.7s, 12 notes, PRS Custom 22) recorded and used for end-to-end development/debugging.
  - 20 unseen single-note core test riffs (`tabs/test/riff01.csv`–`riff20.csv`, 242 total notes, 148 ambiguous pitches, theoretical audio-only ceiling 62.8%) and 5 optional stretch riffs (`tabs/stretch/`, frets 0–12, 60 notes) prepared with a printable tab sheet (`recordings/TEST_RIFFS_SHEET.txt`).
- **Preprocessing applied:** Converted 505 mixed 4-value bounding-box annotations into 4-corner polygons (`data/fix_box_labels.py`, yielding 0 box/corrupt labels), resized to `640×640`, normalized, and trained with Ultralytics augmentations (mosaic disabled for final 10 epochs, HSV color jitter, scale `0.5`, translate `0.1`, horizontal flip `0.5`, random erasing `0.4`).

**Sample training batch with fret-zone polygon masks:**  
![Dataset Sample](images/dataset_sample.jpg)

---

## 2. Training & Pipeline Progress

**YOLOv8n-seg Training Curves (60 Epochs, COCO-Pretrained Transfer Learning, `batch=16`, AdamW `lr0=0.000625`, Tesla T4 GPU, ~23 min):**  
![Training Curves](images/training_curves.png)

**Per-Class Mask Precision-Recall Curve (`Zone1`–`zone12`):**  
![Mask PR Curve](images/mask_pr_curve.png)

**YOLOv8n-seg Metrics (`baseline_n`, `best.pt`):**
| Metric | Train (Epoch 60) | Val (`best.pt`, n=79) | Held-Out Test (`best.pt`, n=36) |
|--------|-----------------:|----------------------:|--------------------------------:|
| Box Loss | 0.534 | 0.370 | — |
| Seg Loss | 0.921 | 0.720 | — |
| Cls Loss | 0.353 | 0.285 | — |
| Mask mAP@0.5 | — | **1.000** | **0.997** *(target ≥ 0.85)* |
| Mask mAP@0.5:0.95 | — | **0.783** | **0.771** |
| Mask Precision | — | 0.993 | 0.991 |
| Mask Recall | — | 0.991 | 0.993 |
| Inference Speed | — | 4.7 ms/img | 14.4 ms/img |

**End-to-End Pilot Result (`pilot01.mp4`, 12 notes, 6 ambiguous pitches):**
- **RANSAC 12-TET Grid Recovery (`vision/fretboard_grid.py`):** Projects YOLO fret-zone masks onto the PCA neck axis and fits the physical guitar fret-scale equation $s(f) = s_{\text{nut}} + L(1 - 2^{-f/12})$ via RANSAC (`284/481` inliers = 59%), accurately reconstructing occluded/glare-washed `Zone1`–`Zone4` and all 6 tapered string lines directly onto the PRS bird inlays (`F3, F5, F7, F9, F12`).
- **Decoder Comparison on `pilot01.mp4`:**
  | Decoder | Overall Position Accuracy | Ambiguous Pitches Only (n=6) |
  |---|---:|---:|
  | Audio-only (lowest fret) | 8/12 (**67%**) | 2/6 (**33%**) |
  | Greedy (note-by-note A+V) | 12/12 (**100%**) | 6/6 (**100%**) |
  | **Viterbi (proposed A+V)** | **12/12 (100%)** | **6/6 (100%)** |

**Single-Frame YOLO Masks vs. RANSAC 12-TET Reconstructed 6-String × 12-Fret Grid:**  
![Grid Reconstruction](images/grid_reconstruction.jpg)

**12-Note Onset Diagnostic Strip (Fingertips + Grid + Viterbi Predictions vs. Ground Truth):**  
![Pilot Onsets](images/pilot_onsets.jpg)

---

## 3. Challenges Encountered & Solutions
| Issue | Status | Resolution |
|-------|--------|------------|
| 505 plain bounding boxes mixed into segmentation labels in Roboflow v4 | ✅ Fixed | Wrote `data/fix_box_labels.py` to convert 4-value YOLO boxes into 4-corner polygons while keeping existing polygons untouched (verified 0 remaining boxes). |
| Quiet unplugged audio & mic-start / finger-lift false onsets in initial pilot clip | ✅ Fixed | Re-recorded through clean amp and added RMS energy gating (`--min-rms-ratio 0.15`) + 150 ms minimum onset gap in `audio/pilot_audio.py` → 12/12 exact onsets & 100% pitch accuracy. |
| Domain shift on own PRS guitar (specular glare washing out Frets 1–2, PRS bird inlays, and hand occlusion covering `Zone1`–`Zone4`) | ✅ Fixed (Geometric) / ⏳ Ablation Ongoing | Implemented multi-frame **RANSAC 12-TET scale recovery** (`vision/fretboard_grid.py`) to reject glare outliers and reconstruct `Zone1`–`Zone4` from high-confidence `Zone5`–`zone12` detections; running `--fliplr 0` and from-scratch YOLO ablations next. |
| Ultralytics 8.4 prepended `runs/segment/` to relative `project` paths | ✅ Fixed | Updated `vision/train_yolo.py` to resolve absolute `project` paths and read `model.trainer.save_dir`, and locked `--split val` by default during experiments. |
| Risk of a single extra/missed onset shifting note indices during multi-clip evaluation | ✅ Fixed | Implemented **Needleman-Wunsch dynamic programming MIDI sequence alignment** inside `eval/run_benchmark.py`. |

---

## 4. Next Steps (Before Final Submission)
- [ ] Run YOLOv8 Deep CV ablations (`yolov8n-seg.yaml` from scratch, `--fliplr 0` augmentation ablation, optional `yolov8s-seg.pt`) in `notebooks/day4_benchmark_and_ablations.ipynb` to complete `runs/seg/experiments.csv`.
- [ ] Record the 20 unseen single-note test clips (`recordings/test/riff01.mp4`–`riff20.mp4`) using `recordings/TEST_RIFFS_SHEET.txt` and run `eval/run_benchmark.py` to generate final **Audio-only vs. Greedy vs. Viterbi** accuracy tables and charts (targeting ≥ 75% position accuracy).
- [ ] *(Stretch Goal)* Record and evaluate 5 extended-range riffs (`recordings/stretch/stretch01.mp4`–`stretch05.mp4`) using `--max-fret 12`.
- [ ] Test the real-time webcam detector (`vision/demo_realtime.py --source 0`) live on laptop and record the 5-minute project demo video.
- [ ] Update `README.md` with final benchmark results, ablation tables, and sample generated tabs.
