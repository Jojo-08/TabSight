"""Day-1 audio pilot: note onsets + pitch (librosa pYIN) on one of your clips.

Outputs (in --out):
  <clip>_notes.csv   one row per detected onset: time, f0, MIDI, note, confidence, (string,fret) candidates
  <clip>_audio.png   waveform with onsets + pitch track

If you pass --gt (ground-truth tab CSV, see tabs/README.md), it also reports
onset count match and pitch accuracy, so you know if the audio branch is good enough.

Usage:
  python audio/pilot_audio.py --input recordings/pilot/riff01.mp4 --gt tabs/riff01.csv
"""
import argparse
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import librosa

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fusion.candidates import STANDARD_TUNING, candidates_for_midi, midi_to_name  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def load_audio(path: Path, sr: int):
    if path.suffix.lower() in VIDEO_EXTS:
        if not shutil.which("ffmpeg"):
            raise SystemExit("ffmpeg not found. Install it (Colab has it) or extract a .wav first.")
        wav = Path(tempfile.gettempdir()) / (path.stem + "_tabsight.wav")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                        "-vn", "-ac", "1", "-ar", str(sr), str(wav)], check=True)
        path = wav
    y, _ = librosa.load(str(path), sr=sr, mono=True)
    return y


def read_gt(path: Path):
    with open(path, newline="") as f:
        return [(int(r["string"]), int(r["fret"])) for r in csv.DictReader(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--gt", default=None, help="Ground-truth tab CSV (note_index,string,fret)")
    ap.add_argument("--out", default="outputs/pilot")
    ap.add_argument("--sr", type=int, default=22050)
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--max-fret", type=int, default=5)
    ap.add_argument("--onset-delta", type=float, default=0.07,
                    help="Onset peak threshold; raise if you get extra onsets, lower if you miss notes")
    ap.add_argument("--min-rms-ratio", type=float, default=0.15,
                    help="Drop onsets quieter than this fraction of the clip's peak loudness (room hum)")
    ap.add_argument("--min-gap-ms", type=float, default=150.0,
                    help="Minimum gap between onsets in ms (double triggers)")
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    y = load_audio(src, args.sr)
    print(f"Loaded {src.name}: {len(y) / args.sr:.1f}s @ {args.sr} Hz")

    # Onsets (backtracked to the energy rise so the video frame lands at the pluck)
    gap = max(1, int(args.min_gap_ms / 1000 * args.sr / args.hop))
    onset_env = librosa.onset.onset_strength(y=y, sr=args.sr, hop_length=args.hop)
    raw = librosa.onset.onset_detect(onset_envelope=onset_env, sr=args.sr, hop_length=args.hop,
                                     backtrack=True, delta=args.onset_delta, wait=gap, units="frames")
    # Filter: quiet triggers (mic start / hum) and onsets too close to the previous one
    rms = librosa.feature.rms(y=y, hop_length=args.hop)[0]
    thresh = rms.max() * args.min_rms_ratio
    win = max(1, int(0.15 * args.sr / args.hop))
    kept = []
    for on in raw:
        if rms[on:on + win].max() < thresh:
            continue
        if kept and on - kept[-1] < gap:
            continue
        kept.append(int(on))
    onsets = np.array(kept, dtype=int)
    if len(raw) != len(onsets):
        print(f"Onset filter: {len(raw)} raw -> {len(onsets)} kept")
    # Pitch track over the guitar range (E2 .. ~E6)
    f0, voiced, vprob = librosa.pyin(y, fmin=librosa.note_to_hz("D2"), fmax=librosa.note_to_hz("E6"),
                                     sr=args.sr, hop_length=args.hop)
    times = librosa.frames_to_time(np.arange(len(f0)), sr=args.sr, hop_length=args.hop)

    lo = min(STANDARD_TUNING.values())
    hi = max(STANDARD_TUNING.values()) + args.max_fret
    rows = []
    for i, on in enumerate(onsets):
        end = onsets[i + 1] if i + 1 < len(onsets) else len(f0)
        # skip the noisy attack (~30 ms), look at up to ~200 ms of sustain
        a = on + int(0.03 * args.sr / args.hop)
        b = min(end, on + int(0.20 * args.sr / args.hop))
        seg_f0, seg_v, seg_p = f0[a:b], voiced[a:b], vprob[a:b]
        good = seg_v & ~np.isnan(seg_f0)
        if good.sum() == 0:
            rows.append(dict(idx=i, time=times[on], f0=np.nan, midi=None, note="?", conf=0.0, cands=[]))
            continue
        hz = float(np.median(seg_f0[good]))
        midi = int(round(librosa.hz_to_midi(hz)))
        conf = float(np.mean(seg_p[good]) * good.mean())
        cands = candidates_for_midi(midi, args.max_fret) if lo <= midi <= hi else []
        rows.append(dict(idx=i, time=times[on], f0=hz, midi=midi, note=midi_to_name(midi), conf=conf, cands=cands))

    csv_path = out / f"{src.stem}_notes.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["note_index", "time_s", "f0_hz", "midi", "note", "confidence", "candidates"])
        for r in rows:
            w.writerow([r["idx"], f"{r['time']:.3f}", f"{r['f0']:.1f}", r["midi"], r["note"],
                        f"{r['conf']:.2f}", " ".join(f"{s}:{fr}" for s, fr in r["cands"])])

    print(f"\n{'#':>3} {'time':>7} {'note':>5} {'conf':>5}  candidates (string:fret)")
    for r in rows:
        flag = "  <-- low conf" if r["conf"] < 0.5 else ("  <-- out of range" if r["midi"] and not r["cands"] else "")
        print(f"{r['idx']:>3} {r['time']:>7.2f} {r['note']:>5} {r['conf']:>5.2f}  "
              f"{' '.join(f'{s}:{fr}' for s, fr in r['cands'])}{flag}")
    print(f"\nDetected {len(rows)} onsets -> {csv_path}")

    if args.gt:
        gt = read_gt(Path(args.gt))
        gt_midi = [STANDARD_TUNING[s] + fr for s, fr in gt]
        print(f"\nGround truth: {len(gt)} notes, detected {len(rows)} onsets "
              f"({'MATCH' if len(gt) == len(rows) else 'MISMATCH - tune --onset-delta'})")
        n = min(len(gt), len(rows))
        correct = sum(rows[i]["midi"] == gt_midi[i] for i in range(n))
        octave = sum(rows[i]["midi"] is not None and rows[i]["midi"] != gt_midi[i]
                     and abs(rows[i]["midi"] - gt_midi[i]) % 12 == 0 for i in range(n))
        print(f"Pitch accuracy on first {n} aligned notes: {correct}/{n} = {correct / max(n, 1):.0%} "
              f"(octave errors: {octave})")
        lowest = sum(bool(rows[i]["cands"]) and min(rows[i]["cands"], key=lambda c: c[1]) == gt[i] for i in range(n))
        print(f"Audio-only 'lowest fret' baseline position accuracy: {lowest}/{n} = {lowest / max(n, 1):.0%}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
        t = np.arange(len(y)) / args.sr
        ax[0].plot(t, y, lw=0.4)
        ax[0].vlines(times[onsets], -1, 1, color="r", lw=0.8)
        ax[0].set_ylabel("waveform + onsets")
        ax[1].plot(times, librosa.hz_to_midi(f0), ".", ms=2)
        for r in rows:
            ax[1].annotate(r["note"], (r["time"], r["midi"] or 0), fontsize=8, color="r")
        ax[1].set_ylabel("MIDI pitch")
        ax[1].set_xlabel("time (s)")
        fig.tight_layout()
        fig.savefig(out / f"{src.stem}_audio.png", dpi=120)
        print(f"Plot -> {out / f'{src.stem}_audio.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
