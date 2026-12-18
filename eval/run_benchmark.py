"""Batch TabSight benchmark evaluator: Audio-only vs. Greedy vs. Viterbi across unseen test clips.

Pipeline per clip (cached cleanly so Colab disconnects never lose progress):
  1. audio/pilot_audio.py       -> <clip>_notes.csv
  2. vision/pilot_hands.py      -> <clip>_fingertips.csv
  3. vision/fretboard_grid.py   -> <clip>_grid.json + <clip>_grid.jpg
  4. fusion/decode_tab.py       -> <clip>_decoded.csv + <clip>_tab.txt + <clip>_onsets.jpg
  5. Needleman-Wunsch DP alignment on MIDI pitch -> position accuracy (overall, strict, ambiguous-only)

Outputs (in --out, default outputs/eval):
  per_clip_results.csv     metrics per clip
  summary_table.md         report-ready Markdown table (overall + per riff group)
  method_comparison.png    grouped bar chart (Audio-only vs Greedy vs Viterbi + 75% target line)
  error_breakdown.png      categorized error sources for Viterbi

Usage:
  python eval/run_benchmark.py \
      --videos recordings/test \
      --tabs tabs/test \
      --weights runs/seg/baseline_n/weights/best.pt \
      --max-fret 5
"""
import argparse
import csv
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.candidates import STANDARD_TUNING, candidates_for_midi  # noqa: E402
from fusion.decode_tab import decode_all, load_fingertips, load_gt, load_notes, render_ascii_tab  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


def align_midi_sequences(gt_midis, pred_midis):
    """Needleman-Wunsch DP alignment between GT MIDI sequence and predicted MIDI sequence.

    Returns list of pairs (gt_idx_or_None, pred_idx_or_None) in chronological order.
    Match (+3), Pitch mismatch (-1), Gap/Insertion/Deletion (-2).
    """
    n, m = len(gt_midis), len(pred_midis)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[0] * (m + 1) for _ in range(n + 1)]  # 1=diag, 2=up (del/miss), 3=left (ins/extra)

    for i in range(1, n + 1):
        dp[i][0] = -2 * i
        bt[i][0] = 2
    for j in range(1, m + 1):
        dp[0][j] = -2 * j
        bt[0][j] = 3

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sub = 3 if (pred_midis[j - 1] is not None and gt_midis[i - 1] == pred_midis[j - 1]) else -1
            diag = dp[i - 1][j - 1] + sub
            up = dp[i - 1][j] - 2
            left = dp[i][j - 1] - 2
            best = max(diag, up, left)
            dp[i][j] = best
            bt[i][j] = 1 if best == diag else (2 if best == up else 3)

    pairs = []
    i, j = n, m
    while i > 0 or j > 0:
        move = bt[i][j]
        if move == 1:
            pairs.append((i - 1, j - 1))
            i -= 1
            j -= 1
        elif move == 2:
            pairs.append((i - 1, None))
            i -= 1
        else:
            pairs.append((None, j - 1))
            j -= 1
    pairs.reverse()
    return pairs


def score_clip(gt_sf, notes, pred_aud, pred_grd, pred_vit, meta, max_fret: int = 5):
    """Score one clip using DP MIDI alignment so single onset errors never shift downstream notes."""
    gt_midis = [STANDARD_TUNING[s] + fr for s, fr in gt_sf]
    pred_midis = [n["midi"] for n in notes]
    pairs = align_midi_sequences(gt_midis, pred_midis)

    gt_is_amb = [len(candidates_for_midi(m, max_fret=max_fret)) > 1 for m in gt_midis]
    stats = {
        "n_gt": len(gt_sf),
        "n_pred": len(notes),
        "n_amb": sum(gt_is_amb),
        "pitch_ok": 0,
        "extra_onsets": 0,
        "missed_onsets": 0,
        "aud_ok": 0, "aud_amb_ok": 0,
        "grd_ok": 0, "grd_amb_ok": 0,
        "vit_ok": 0, "vit_amb_ok": 0,
        "errors": Counter(),
    }

    for gi, pi in pairs:
        if gi is None:
            stats["extra_onsets"] += 1
            continue
        if pi is None:
            stats["missed_onsets"] += 1
            stats["errors"]["missed_onset"] += 1
            continue

        pitch_match = (pred_midis[pi] == gt_midis[gi])
        if pitch_match:
            stats["pitch_ok"] += 1

        is_amb = gt_is_amb[gi]
        if pred_aud[pi] == gt_sf[gi]:
            stats["aud_ok"] += 1
            stats["aud_amb_ok"] += int(is_amb)
        if pred_grd[pi] == gt_sf[gi]:
            stats["grd_ok"] += 1
            stats["grd_amb_ok"] += int(is_amb)
        if pred_vit[pi] == gt_sf[gi]:
            stats["vit_ok"] += 1
            stats["vit_amb_ok"] += int(is_amb)
        else:
            if not pitch_match:
                stats["errors"]["wrong_pitch"] += 1
            elif not meta[pi]["has_hand"]:
                stats["errors"]["hand_occluded"] += 1
            else:
                stats["errors"]["wrong_position_visible"] += 1

    return stats


def run_step(cmd):
    print("  >", " ".join(str(x) for x in cmd))
    subprocess.run([str(x) for x in cmd], check=True)


def ensure_clip_features(video_path: Path, gt_path: Path, cache_dir: Path, args):
    stem = video_path.stem
    notes_csv = cache_dir / f"{stem}_notes.csv"
    tips_csv = cache_dir / f"{stem}_fingertips.csv"
    grid_json = cache_dir / f"{stem}_grid.json"

    if args.force or not notes_csv.exists():
        run_step([
            sys.executable, ROOT / "audio" / "pilot_audio.py",
            "--input", video_path, "--gt", gt_path, "--out", cache_dir,
            "--max-fret", args.max_fret,
            "--onset-delta", args.onset_delta,
            "--min-rms-ratio", args.min_rms_ratio,
            "--min-gap-ms", args.min_gap_ms,
        ])
    if args.force or not tips_csv.exists():
        run_step([
            sys.executable, ROOT / "vision" / "pilot_hands.py",
            "--input", video_path, "--notes", notes_csv, "--out", cache_dir,
            "--fretting-hand", args.fretting_hand,
            "--fretting-side", args.fretting_side,
        ])
    if args.force or not grid_json.exists():
        if not args.weights:
            raise SystemExit(f"Missing {grid_json} and no --weights provided to run fretboard_grid.py")
        run_step([
            sys.executable, ROOT / "vision" / "fretboard_grid.py",
            "--weights", args.weights, "--video", video_path,
            "--top-string", args.top_string, "--out", cache_dir,
        ])
    return notes_csv, tips_csv, grid_json


def load_groups(tabs_dir: Path):
    manifest = tabs_dir / "manifest.csv"
    groups = {}
    if manifest.exists():
        with open(manifest, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                groups[r["clip_id"]] = r["group"]
    return groups


def save_plots(totals: dict, err_counts: Counter, out_dir: Path, n_clips: int):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        return

    methods = ["Audio-only\n(lowest fret)", "Greedy\n(note-by-note A+V)", "Viterbi\n(proposed A+V)"]
    overall = [
        100 * totals["aud_ok"] / max(1, totals["n_gt"]),
        100 * totals["grd_ok"] / max(1, totals["n_gt"]),
        100 * totals["vit_ok"] / max(1, totals["n_gt"]),
    ]
    ambig = [
        100 * totals["aud_amb_ok"] / max(1, totals["n_amb"]),
        100 * totals["grd_amb_ok"] / max(1, totals["n_amb"]),
        100 * totals["vit_amb_ok"] / max(1, totals["n_amb"]),
    ]

    x = np.arange(len(methods))
    w = 0.34
    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    b1 = ax.bar(x - w / 2, overall, w, label=f"All Notes (n={totals['n_gt']})", color="#3b82f6")
    b2 = ax.bar(x + w / 2, ambig, w, label=f"Ambiguous Pitches Only (n={totals['n_amb']})", color="#10b981")
    ax.axhline(75.0, color="#ef4444", linestyle="--", linewidth=1.5, label="Proposal Target (75%)")
    ax.set_ylabel("Position Accuracy (%)")
    ax.set_title(f"TabSight Position Accuracy Comparison ({n_clips} Unseen Clips)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + 1.5),
                        ha="center", va="bottom", fontsize=9, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_dir / "method_comparison.png", dpi=150)
    plt.close(fig)

    if sum(err_counts.values()) > 0:
        labels_map = [
            ("wrong_position_visible", "Wrong position (hand visible)"),
            ("wrong_pitch", "Wrong audio pitch"),
            ("missed_onset", "Missed audio onset"),
            ("hand_occluded", "Fretting hand not detected"),
        ]
        labels = [lbl for k, lbl in labels_map if err_counts[k] > 0]
        vals = [err_counts[k] for k, _ in labels_map if err_counts[k] > 0]
        fig, ax = plt.subplots(figsize=(7.5, 3.8))
        bars = ax.barh(labels, vals, color="#f59e0b")
        ax.set_xlabel("Number of Ground-Truth Note Errors (Viterbi)")
        ax.set_title(f"Viterbi Error Breakdown (total errors = {sum(vals)} / {totals['n_gt']} notes)")
        ax.grid(axis="x", alpha=0.25)
        for bar in bars:
            v = bar.get_width()
            ax.annotate(f"{int(v)}", (v + 0.2, bar.get_y() + bar.get_height() / 2), va="center", fontsize=9)
        fig.tight_layout()
        fig.savefig(out_dir / "error_breakdown.png", dpi=150)
        plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", default=None, help="Folder containing test videos (e.g. recordings/test)")
    ap.add_argument("--tabs", required=True, help="Folder containing ground-truth CSVs (e.g. tabs/test)")
    ap.add_argument("--cache", default="outputs/eval/clips", help="Folder for per-clip intermediate files")
    ap.add_argument("--out", default="outputs/eval", help="Folder for summary tables and charts")
    ap.add_argument("--weights", default=None, help="Trained YOLOv8-seg best.pt")
    ap.add_argument("--max-fret", type=int, default=5, help="5 for core scope, 12 for stretch goal")
    ap.add_argument("--top-string", type=int, default=6, choices=[1, 6])
    ap.add_argument("--fretting-hand", default="any", choices=["any", "Left", "Right"])
    ap.add_argument("--fretting-side", default="left", choices=["left", "right", "auto"])
    ap.add_argument("--trans-weight", type=float, default=1.0)
    ap.add_argument("--onset-delta", type=float, default=0.07)
    ap.add_argument("--min-rms-ratio", type=float, default=0.15)
    ap.add_argument("--min-gap-ms", type=float, default=150.0)
    ap.add_argument("--force", action="store_true", help="Re-run audio/hands/grid even if cached files exist")
    ap.add_argument("--sweep", action="store_true",
                    help="Also sweep Viterbi trans_weight in [0.0, 0.25, 0.5, 1.0, 1.5, 2.0]")
    args = ap.parse_args()

    tabs_dir = Path(args.tabs)
    cache_dir = Path(args.cache)
    out_dir = Path(args.out)
    cache_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    groups = load_groups(tabs_dir)

    # Discover clips either from --videos or from already-cached *_notes.csv files in --cache
    clip_items = []  # (stem, video_path_or_None, gt_path)
    if args.videos:
        vid_dir = Path(args.videos)
        for vp in sorted(p for p in vid_dir.iterdir() if p.suffix.lower() in VIDEO_EXTS):
            gt_p = tabs_dir / f"{vp.stem}.csv"
            if gt_p.exists():
                clip_items.append((vp.stem, vp, gt_p))
            else:
                print(f"[SKIP] {vp.name}: no matching {gt_p}")
    else:
        for np_csv in sorted(cache_dir.glob("*_notes.csv")):
            stem = np_csv.stem.replace("_notes", "")
            gt_p = tabs_dir / f"{stem}.csv"
            if gt_p.exists():
                clip_items.append((stem, None, gt_p))

    if not clip_items:
        raise SystemExit("No matching (video/cache, ground-truth CSV) clip pairs found.")

    print(f"Benchmarking {len(clip_items)} clip(s) [max_fret={args.max_fret}, trans_weight={args.trans_weight}]...\n")

    per_clip = []
    cached_inputs = []  # for optional --sweep
    totals = Counter()
    group_totals = defaultdict(Counter)
    err_totals = Counter()

    for stem, vp, gt_p in clip_items:
        print(f"[{stem}] ({groups.get(stem, 'unlabelled')})")
        if vp is not None:
            notes_csv, tips_csv, grid_json = ensure_clip_features(vp, gt_p, cache_dir, args)
        else:
            notes_csv = cache_dir / f"{stem}_notes.csv"
            tips_csv = cache_dir / f"{stem}_fingertips.csv"
            grid_json = cache_dir / f"{stem}_grid.json"

        gt_sf = load_gt(gt_p)
        notes = load_notes(notes_csv)
        ft_rows = load_fingertips(tips_csv)
        grid = json.loads(grid_json.read_text(encoding="utf-8"))

        p_aud, p_grd, p_vit, meta = decode_all(notes, ft_rows, grid, trans_weight=args.trans_weight,
                                               max_fret=args.max_fret)
        # Save editable tab and per-note decoded CSV for every evaluated clip
        (cache_dir / f"{stem}_tab.txt").write_text(
            render_ascii_tab(stem, notes, p_vit, meta, decoder_name="viterbi"), encoding="utf-8"
        )
        with open(cache_dir / f"{stem}_decoded.csv", "w", newline="", encoding="utf-8") as df:
            dw = csv.writer(df)
            dw.writerow(["note_index", "time_s", "note", "candidates", "audio_lowest", "greedy", "viterbi", "low_conf"])
            for i_n, n_obj in enumerate(notes):
                fmt_sf = lambda x: f"{x[0]}:{x[1]}" if x else ""  # noqa: E731
                dw.writerow([i_n, f"{n_obj['time_s']:.3f}", n_obj["note"],
                             " ".join(f"{s}:{fr}" for s, fr in n_obj["cands"]),
                             fmt_sf(p_aud[i_n]), fmt_sf(p_grd[i_n]), fmt_sf(p_vit[i_n]), int(meta[i_n]["low_conf"])])

        st = score_clip(gt_sf, notes, p_aud, p_grd, p_vit, meta, max_fret=args.max_fret)
        grp = groups.get(stem, "default")
        per_clip.append((stem, grp, st))
        cached_inputs.append((stem, gt_sf, notes, ft_rows, grid))

        for k in ("n_gt", "n_pred", "n_amb", "pitch_ok", "extra_onsets", "missed_onsets",
                  "aud_ok", "aud_amb_ok", "grd_ok", "grd_amb_ok", "vit_ok", "vit_amb_ok"):
            totals[k] += st[k]
            group_totals[grp][k] += st[k]
        err_totals.update(st["errors"])

        print(f"   notes {st['n_pred']}/{st['n_gt']} | pitch {st['pitch_ok']}/{st['n_gt']} | "
              f"Audio {st['aud_ok']/st['n_gt']:.0%} | Greedy {st['grd_ok']/st['n_gt']:.0%} | "
              f"Viterbi {st['vit_ok']/st['n_gt']:.0%}")

    # Write per_clip_results.csv
    csv_out = out_dir / "per_clip_results.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "clip_id", "group", "n_gt", "n_pred", "n_amb", "pitch_acc",
            "audio_acc", "greedy_acc", "viterbi_acc",
            "audio_amb_acc", "greedy_amb_acc", "viterbi_amb_acc",
            "viterbi_strict_acc", "extra_onsets", "missed_onsets",
        ])
        for stem, grp, st in per_clip:
            ng = max(1, st["n_gt"])
            na = max(1, st["n_amb"])
            ns = max(st["n_gt"], st["n_pred"], 1)
            w.writerow([
                stem, grp, st["n_gt"], st["n_pred"], st["n_amb"], f"{st['pitch_ok']/ng:.4f}",
                f"{st['aud_ok']/ng:.4f}", f"{st['grd_ok']/ng:.4f}", f"{st['vit_ok']/ng:.4f}",
                f"{st['aud_amb_ok']/na:.4f}" if st["n_amb"] else "",
                f"{st['grd_amb_ok']/na:.4f}" if st["n_amb"] else "",
                f"{st['vit_amb_ok']/na:.4f}" if st["n_amb"] else "",
                f"{st['vit_ok']/ns:.4f}", st["extra_onsets"], st["missed_onsets"],
            ])

    # Build summary_table.md
    ng = max(1, totals["n_gt"])
    na = max(1, totals["n_amb"])
    ns = max(totals["n_gt"], totals["n_pred"], 1)
    md_lines = [
        f"# TabSight Benchmark Summary ({len(per_clip)} clips, frets 0-{args.max_fret})",
        "",
        f"- **Total GT notes:** {totals['n_gt']} ({totals['n_amb']} ambiguous pitches) | "
        f"**Detected onsets:** {totals['n_pred']} (missed: {totals['missed_onsets']}, extra: {totals['extra_onsets']})",
        f"- **Aligned audio pitch accuracy:** {totals['pitch_ok']}/{totals['n_gt']} ({totals['pitch_ok']/ng:.1%})",
        "",
        "## Method Comparison (Overall vs. Ambiguous-Only)",
        "",
        "| Method | Overall Position Accuracy | Strict Accuracy (penalizes extra onsets) | Ambiguous Notes Only |",
        "|---|---:|---:|---:|",
        f"| Audio-only (lowest fret) | {totals['aud_ok']}/{totals['n_gt']} (**{totals['aud_ok']/ng:.1%}**) | "
        f"{totals['aud_ok']/ns:.1%} | {totals['aud_amb_ok']}/{totals['n_amb']} (**{totals['aud_amb_ok']/na:.1%}**) |",
        f"| Greedy (note-by-note A+V) | {totals['grd_ok']}/{totals['n_gt']} (**{totals['grd_ok']/ng:.1%}**) | "
        f"{totals['grd_ok']/ns:.1%} | {totals['grd_amb_ok']}/{totals['n_amb']} (**{totals['grd_amb_ok']/na:.1%}**) |",
        f"| **Viterbi (proposed A+V)** | **{totals['vit_ok']}/{totals['n_gt']} ({totals['vit_ok']/ng:.1%})** | "
        f"**{totals['vit_ok']/ns:.1%}** | **{totals['vit_amb_ok']}/{totals['n_amb']} ({totals['vit_amb_ok']/na:.1%})** |",
        "",
    ]

    if len(group_totals) > 1:
        md_lines += [
            "## Breakdown by Riff Group",
            "",
            "| Group | Notes (Ambig.) | Audio-only | Greedy | Viterbi |",
            "|---|---:|---:|---:|---:|",
        ]
        for grp in sorted(group_totals):
            gtot = group_totals[grp]
            gng = max(1, gtot["n_gt"])
            md_lines.append(
                f"| {grp} | {gtot['n_gt']} ({gtot['n_amb']}) | {gtot['aud_ok']/gng:.1%} | "
                f"{gtot['grd_ok']/gng:.1%} | **{gtot['vit_ok']/gng:.1%}** |"
            )
        md_lines.append("")

    if err_totals:
        md_lines += [
            "## Viterbi Error Breakdown",
            "",
            "| Error Cause | Count |",
            "|---|---:|",
        ]
        for k, v in err_totals.most_common():
            md_lines.append(f"| {k} | {v} |")
        md_lines.append("")

    if args.sweep:
        md_lines += [
            "## Viterbi Transition Weight Sweep",
            "",
            "| `trans_weight` | Overall Accuracy | Ambiguous-Only Accuracy |",
            "|---:|---:|---:|",
        ]
        for tw in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
            ok_all = ok_amb = 0
            for _, gt_sf, notes, ft_rows, grid in cached_inputs:
                _, _, pv, mt = decode_all(notes, ft_rows, grid, trans_weight=tw, max_fret=args.max_fret)
                s = score_clip(gt_sf, notes, pv, pv, pv, mt, max_fret=args.max_fret)
                ok_all += s["vit_ok"]
                ok_amb += s["vit_amb_ok"]
            md_lines.append(f"| {tw:.2f} | {ok_all/ng:.1%} | {ok_amb/na:.1%} |")
        md_lines.append("")

    md_text = "\n".join(md_lines)
    (out_dir / "summary_table.md").write_text(md_text, encoding="utf-8")
    save_plots(totals, err_totals, out_dir, len(per_clip))

    print("\n" + md_text)
    print(f"Saved -> {csv_out}, {out_dir / 'summary_table.md'}, and comparison charts in {out_dir}")


if __name__ == "__main__":
    main()
