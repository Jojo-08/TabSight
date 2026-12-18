# TabSight

TabSight turns guitar cover videos into editable ASCII guitar tabs using a single ordinary camera, combining `YOLOv8n-seg` fret-zone segmentation, 12-TET RANSAC fretboard grid reconstruction, MediaPipe fingertip tracking, librosa onset and pYIN pitch estimation, and a Viterbi sequence decoder. It also includes a real-time webcam detector (`vision/demo_realtime.py`) with live neck tracking and optional `--live-mic` rolling tab output.

For the full academic writeup, training curves, and error analysis, see the canonical project report in [Geromo-csc173-repository (`final project/README.md`)](https://github.com/Jojo-08/Geromo-csc173-repository/blob/main/final%20project/README.md).

## Verified results

### YOLOv8n-seg segmentation

All validation ablations trained on the same 7 training videos (659 images) and scored on the same unseen validation video (`yt-5rcCiXqAShY`, 35 unique frames). Test metrics are reported separately for the default Roboflow split and our leak-free video-grouped split.

| Evaluation split | Run | Notes | Mask mAP@0.5 | Mask mAP@0.5:0.95 |
|---|---|---|---:|---:|
| Unseen validation video (35 frames) | `scratch_vid_n` | Random initialization (`yolov8n-seg.yaml`), `fliplr=0.5` | 0.245 | 0.093 |
| Unseen validation video (35 frames) | `noflip_vid_n` | COCO pretrained, `fliplr=0.0` | 0.642 | 0.331 |
| Unseen validation video (35 frames) | `vid_split_n` | COCO pretrained, `fliplr=0.5` (+41.5 pts over scratch) | **0.660** | **0.334** |
| Default Roboflow test (36 images) | `baseline_n` | 10/10 YouTube videos leaked across splits | **0.997** | **0.771** |
| Leak-free test (74 images, unseen guitars) | `vid_split_n` | Held-out YouTube videos, 3.1 ms/frame on L4 GPU | **0.804** | **0.540** |

### End-to-end tab position accuracy

| Benchmark | Audio-only (lowest fret) | Greedy (A+V) | Viterbi (proposed A+V) | Ambiguous notes (Audio -> Viterbi) |
|---|---:|---:|---:|---:|
| Core 20 unseen clips (frets 0-5, clean, 242 notes, 148 ambig.) | 57.9% | 81.0% | **82.2%** *(beats >= 75% target)* | 33.1% -> **73.0%** |
| Stretch 5 clips (frets 0-12, clean, 60 notes, 51 ambig.) | 20.0% | 90.0% | **90.0%** | 7.8% -> **90.2%** |
| Stretch 5 clips (frets 0-12, overdrive, 60 notes, 51 ambig.) | 21.7% | 70.0% | **71.7%** *(strict: 64.2%)* | 7.8% -> **66.7%** |

## Repository structure

```text
TabSight/
├── data/
│   ├── audit_dataset.py             # Dataset check for polygons, class counts, and video leakage
│   ├── fix_box_labels.py            # Converts 505 box labels to polygons; supports --split-by-video
│   ├── raw/                         # Raw Roboflow export (git-ignored)
│   └── processed/                   # Converted / split datasets (git-ignored)
├── vision/
│   ├── train_yolo.py                # YOLOv8-seg training and evaluation logger
│   ├── check_domain_gap.py          # Samples frames and overlays raw YOLO predictions on new videos
│   ├── fretboard_grid.py            # PCA neck axis + nut-anchored RANSAC 12-TET 6x12 grid builder
│   ├── pilot_hands.py               # MediaPipe Hand Landmarker fingertip tracker (--fretting-side left)
│   └── demo_realtime.py             # Live EMA-tracked webcam detector + --live-mic / --with-audio tab bar
├── audio/
│   └── pilot_audio.py               # ffmpeg audio load + RMS/gap onset filtering + librosa pYIN pitch
├── fusion/
│   ├── candidates.py                # Standard tuning MIDI <-> (string, fret) candidate mapping
│   └── decode_tab.py                # Audio-only, Greedy, and Viterbi decoders + editable ASCII tab output
├── eval/
│   └── run_benchmark.py             # Batch benchmark with Needleman-Wunsch DP MIDI alignment and plots
├── tabs/
│   ├── pilot01.csv                  # Pilot ground-truth tab
│   ├── test/                        # Core 20 ground-truth tabs (riff01.csv..riff20.csv)
│   └── stretch/                     # Stretch 0-12 tabs (stretch01.csv..stretch05.csv)
├── recordings/
│   └── RECORDING_GUIDE.md           # Recording setup notes (raw .mp4/.mov clips git-ignored)
├── notebooks/
│   ├── day1_colab.ipynb             # Dataset audit and pilot checks (executed Colab outputs)
│   ├── day2_train_yolo.ipynb        # Polygon fix and baseline YOLOv8n-seg run (executed Colab outputs)
│   ├── day3_grid_and_fusion.ipynb   # RANSAC grid reconstruction and Viterbi pilot (executed Colab outputs)
│   └── day4_benchmark_and_ablations.ipynb  # Video-split ablations, 20-clip/stretch benchmarks, GIF export
├── demo/
│   └── detection.gif                # Live-tracking detection preview
├── outputs/                         # Generated CSVs, plots, and rendered videos (git-ignored)
└── runs/                            # YOLO training runs and *.pt checkpoints (git-ignored)
```

## Reproducibility and usage

### 1. Environment setup

Requires Python 3.10+ and `ffmpeg` available on `PATH` (for extracting audio from video clips).

```bash
git clone https://github.com/Jojo-08/TabSight.git
cd TabSight
pip install -r requirements.txt
```

### 2. Dataset audit and leak-free video split

Download [Roboflow Guitar Fretboard v4](https://universe.roboflow.com/ghaleb/guitar-fretboard/dataset/4) (YOLOv8 format) to `data/raw/guitar-fretboard-4`, then run the audit and deterministic (`seed=0`) video-grouped polygon split:

```bash
python data/audit_dataset.py --root data/raw/guitar-fretboard-4
python data/fix_box_labels.py --src data/raw/guitar-fretboard-4 --dst data/processed/fretboard_vid_split --split-by-video
```

### 3. Training

Because `runs/` and `*.pt` checkpoints are git-ignored, reproduce the weights either with the Colab notebooks (`notebooks/day2_train_yolo.ipynb` or `notebooks/day4_benchmark_and_ablations.ipynb`) or directly via CLI:

```bash
python vision/train_yolo.py --data data/processed/fretboard_vid_split/data.yaml --name vid_split_n --epochs 60 --patience 20 --seed 0
```

Place your trained weights at `runs/seg/baseline_n/weights/best.pt` (or pass `--weights` to your chosen checkpoint) before running evaluation or the live demo.

### 4. Offline benchmark evaluation

```bash
# Core 20 unseen clips (frets 0-5)
python eval/run_benchmark.py --videos recordings/test --tabs tabs/test --weights runs/seg/baseline_n/weights/best.pt --max-fret 5

# Stretch 5 clips (frets 0-12)
python eval/run_benchmark.py --videos recordings/stretch --tabs tabs/stretch --weights runs/seg/baseline_n/weights/best.pt --max-fret 12 --out outputs/eval_stretch
```

### 5. Live webcam and `--live-mic` demo

```bash
# Vision-only live fretboard and fingertip detector
python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt --source 0 --mirror --yolo-every 5

# Live webcam + live microphone rolling ASCII tab generator
python vision/demo_realtime.py --weights runs/seg/baseline_n/weights/best.pt --source 0 --mirror --yolo-every 5 --live-mic
```

Interactive hotkeys: `l` toggle live tracking vs. locked grid, `r` reset grid, `y` toggle raw YOLO masks, `f` switch fret range (`0-5` / `0-12`), `s` toggle top string (`6` / `1`), `m` toggle mirror, `c` clear live tab, `w` save editable `.txt` tab, `[` / `]` adjust `--live-mic` onset threshold, `q` quit.

Note on `--live-mic` limits: live mic tab generation works best with an isolated guitar in a quiet room because background noise above the RMS threshold triggers false notes, and holding a long sustained note can repeat the same `(string, fret)` entry when the volume threshold re-triggers during sustain.
