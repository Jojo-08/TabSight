"""Fuse audio pitch candidates + MediaPipe fingertips + fretboard grid into an editable tab.

Runs and compares all three decoders required by Proposal Objective 3 on the exact same clip:
  1. audio_lowest : Audio-only baseline (always picks lowest fret matching detected pitch)
  2. greedy       : Note-by-note audio + video (picks lowest visual emission cost per onset)
  3. viterbi      : Sequence-level dynamic programming (visual emission + hand-movement transition)

Outputs (in --out):
  <clip>_tab.txt        Editable ASCII guitar tab (with '?' marking low-confidence notes + top-2 hints)
  <clip>_decoded.csv    Per-note predictions from all 3 methods + confidences
  <clip>_onsets.jpg     (if --video given) Visual strip of onset frames showing grid, fingertips & choice

Usage:
  python fusion/decode_tab.py \
      --notes outputs/pilot/pilot01_notes.csv \
      --fingertips outputs/pilot/pilot01_fingertips.csv \
      --grid outputs/pilot/pilot01_grid.json \
      --gt tabs/pilot01.csv \
      --video recordings/pilot/pilot01.mp4
"""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

STRING_NAMES = {1: "e", 2: "B", 3: "G", 4: "D", 5: "A", 6: "E"}
FINGER_NAMES = ("I", "M", "R", "P")


def load_notes(path: Path):
    notes = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cands = []
            for tok in r["candidates"].split():
                s, fr = tok.split(":")
                cands.append((int(s), int(fr)))
            notes.append({
                "idx": int(r["note_index"]),
                "time_s": float(r["time_s"]),
                "midi": int(r["midi"]) if r["midi"] not in ("", "None") else None,
                "note": r["note"],
                "audio_conf": float(r["confidence"]),
                "cands": cands,
            })
    return notes


def load_fingertips(path: Path):
    rows = []
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r["I_x"]:
                rows.append((int(r["frame"]), float(r["time_s"]), None))
            else:
                pts = np.array([[float(r[f"{fn}_x"]), float(r[f"{fn}_y"])] for fn in FINGER_NAMES])
                rows.append((int(r["frame"]), float(r["time_s"]), pts))
    return rows


def load_gt(path: Path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(int(r["string"]), int(r["fret"])) for r in csv.DictReader(f)]


def tips_at_onset(fingertip_rows, onset_s: float, grid: dict):
    """Return median (4,2) pixel coords & (4,2) (s,t) neck coords of fretting hand near onset_s."""
    origin = np.array(grid["origin"], dtype=float)
    u = np.array(grid["u"], dtype=float)
    v = np.array(grid["v"], dtype=float)
    s_wire12 = float(grid["fret_wires_s"]["12"])
    max_valid_s = s_wire12 + 1.5 * float(grid["mean_fret1_5_width_px"])

    def collect(dt_lo, dt_hi):
        valid_px = []
        for _, t_s, pts in fingertip_rows:
            if pts is None or not (onset_s + dt_lo <= t_s <= onset_s + dt_hi):
                continue
            rel = pts - origin
            s_vals = rel @ u
            # Reject strumming/picking hand over the pickups (way past fret 12)
            if float(np.median(s_vals)) > max_valid_s:
                continue
            valid_px.append(pts)
        return valid_px

    # Prefer 20..150 ms after pluck (finger is pressed on fret, not mid-travel)
    samples = collect(0.02, 0.15)
    if not samples:
        samples = collect(-0.04, 0.22)
    if not samples:
        return None, None

    med_px = np.median(np.stack(samples, axis=0), axis=0)
    rel = med_px - origin
    med_st = np.stack([rel @ u, rel @ v], axis=1)
    return med_px, med_st


def emission_costs(cands, tips_st, grid: dict, open_prior: float = 2.2, max_fret: int = 5):
    """Compute visual negative-log-likelihood cost E(s, f) for each candidate (string, fret)."""
    if not cands:
        return {}
    if tips_st is None:
        return {c: 0.0 for c in cands}

    costs = {}
    for (s_num, fret) in cands:
        if fret == 0:
            # Open string: no finger presses the nut; start from open prior radius^2
            # Add penalty if a fingertip appears to be pressing THIS string on frets 1..max_fret (would mute open note)
            mute_pen = 0.0
            for f_check in range(1, max_fret + 1):
                key = f"{s_num}:{f_check}"
                if key not in grid["positions"]:
                    continue
                p = grid["positions"][key]
                ds = (tips_st[:, 0] - p["s"]) / (0.60 * p["fret_width_px"])
                dt = (tips_st[:, 1] - p["t"]) / (1.50 * p["string_gap_px"])
                d2 = float(np.min(ds ** 2 + dt ** 2))
                if d2 < 0.75:
                    mute_pen = max(mute_pen, 1.5 * (0.75 - d2))
            costs[(s_num, fret)] = open_prior + mute_pen
        else:
            p = grid["positions"][f"{s_num}:{fret}"]
            # Anisotropic normalized distance: tight along frets, tolerant to finger-pad offset across strings
            ds = (tips_st[:, 0] - p["s"]) / (0.70 * p["fret_width_px"])
            dt = (tips_st[:, 1] - p["t"]) / (2.20 * p["string_gap_px"])
            costs[(s_num, fret)] = float(np.min(ds ** 2 + dt ** 2))
    return costs


def transition_cost(prev_sf, prev_anchor_fret: float, curr_sf, dt_s: float):
    """Hand-movement cost from previous note to current candidate."""
    s1, f1 = prev_sf
    s2, f2 = curr_sf
    # String jump penalty (adjacent strings are easier/more common in single-note lines)
    str_cost = 0.20 * abs(s2 - s1)

    if f2 == 0:
        # Plucking an open string doesn't force the fretting hand to shift position
        return str_cost, prev_anchor_fret

    if prev_anchor_fret <= 0:
        return str_cost, float(f2)

    df = abs(f2 - prev_anchor_fret)
    # Within a 3-fret 1-hand span (index..pinky) requires little/no wrist shift; larger jumps penalize shifts
    stretch = max(0.0, df - 3.0)
    time_scale = 1.0 / max(0.25, min(1.5, dt_s))  # fast consecutive notes penalize big jumps more
    fret_cost = (0.12 * df + 0.55 * (stretch ** 2)) * time_scale
    # Update hand anchor smoothly toward current fretted note
    new_anchor = 0.5 * prev_anchor_fret + 0.5 * f2 if df <= 3.0 else float(f2)
    return str_cost + fret_cost, new_anchor


def decode_all(notes, fingertip_rows, grid: dict, trans_weight: float = 1.0, max_fret: int = 5):
    """Run audio_lowest, greedy, and viterbi on the note list."""
    per_note_tips = [tips_at_onset(fingertip_rows, n["time_s"], grid) for n in notes]
    per_note_em = [emission_costs(n["cands"], st, grid, max_fret=max_fret) for n, (_, st) in zip(notes, per_note_tips)]

    # 1. Audio-only baseline: lowest fret (tie-break: lower-pitched/thicker string)
    pred_audio = [min(n["cands"], key=lambda c: (c[1], c[0])) if n["cands"] else None for n in notes]

    # 2. Greedy audio + video: minimum emission cost per note independently
    pred_greedy = [min(n["cands"], key=lambda c: (em[c], c[1])) if n["cands"] else None
                   for n, em in zip(notes, per_note_em)]

    # 3. Viterbi sequence decoder across notes with non-empty candidates
    N = len(notes)
    dp = []       # list of dicts: cand -> total_cost
    back = []     # list of dicts: cand -> prev_cand
    anchors = []  # list of dicts: cand -> hand_anchor_fret

    for i, (n, em) in enumerate(zip(notes, per_note_em)):
        cands = n["cands"]
        if not cands:
            dp.append({})
            back.append({})
            anchors.append({})
            continue
        if i == 0 or not dp[i - 1]:
            dp.append({c: em[c] for c in cands})
            back.append({c: None for c in cands})
            anchors.append({c: float(c[1]) for c in cands})
        else:
            dt_s = max(0.05, n["time_s"] - notes[i - 1]["time_s"])
            cur_dp, cur_back, cur_anc = {}, {}, {}
            for c in cands:
                best_val = math.inf
                best_prev = None
                best_anc = float(c[1])
                for p_c, p_cost in dp[i - 1].items():
                    tc, anc = transition_cost(p_c, anchors[i - 1][p_c], c, dt_s)
                    tot = p_cost + em[c] + trans_weight * tc
                    if tot < best_val:
                        best_val, best_prev, best_anc = tot, p_c, anc
                cur_dp[c] = best_val
                cur_back[c] = best_prev
                cur_anc[c] = best_anc
            dp.append(cur_dp)
            back.append(cur_back)
            anchors.append(cur_anc)

    # Backtrack Viterbi segments
    pred_viterbi = [None] * N
    i = N - 1
    while i >= 0:
        if not dp[i]:
            i -= 1
            continue
        cur = min(dp[i], key=lambda c: (dp[i][c], c[1]))
        while i >= 0 and cur is not None:
            pred_viterbi[i] = cur
            prev = back[i][cur]
            cur = prev
            i -= 1

    # Compute confidence & top-2 alternatives per note for Viterbi output
    meta = []
    for i, (n, em, (px, st)) in enumerate(zip(notes, per_note_em, per_note_tips)):
        cands = n["cands"]
        ranked = sorted(cands, key=lambda c: dp[i].get(c, 0.0)) if cands else []
        margin = (dp[i][ranked[1]] - dp[i][ranked[0]]) if len(ranked) >= 2 else 99.0
        has_hand = st is not None
        low_conf = (
            n["audio_conf"] < 0.45
            or not cands
            or (len(cands) > 1 and (not has_hand or margin < 0.65))
        )
        meta.append({
            "tips_px": px,
            "has_hand": has_hand,
            "em": em,
            "ranked": ranked[:2],
            "margin": margin,
            "low_conf": low_conf,
        })

    return pred_audio, pred_greedy, pred_viterbi, meta


def render_ascii_tab(clip_name: str, notes, preds, meta, decoder_name: str = "viterbi", cols_per_row: int = 16):
    """Render standard 6-line editable ASCII guitar tablature with '?' marking low-confidence notes."""
    lines_out = [
        f"# TabSight Editable Guitar Tab - {clip_name} (decoder: {decoder_name})",
        "# '?' marks low-confidence notes; check suggested alternatives at the bottom.",
        "",
    ]
    for start in range(0, len(preds), cols_per_row):
        chunk_p = preds[start:start + cols_per_row]
        chunk_m = meta[start:start + cols_per_row]
        board = {s: [f"{STRING_NAMES[s]}|-"] for s in range(1, 7)}
        for sf, m in zip(chunk_p, chunk_m):
            width = 4
            for s in range(1, 7):
                if sf is not None and sf[0] == s:
                    tok = f"{sf[1]}{'?' if m['low_conf'] else ''}"
                    board[s].append(tok.ljust(width, "-"))
                else:
                    board[s].append("-" * width)
        for s in range(1, 7):
            lines_out.append("".join(board[s]) + "|")
        lines_out.append("")

    flagged = [(i, notes[i], preds[i], meta[i]) for i in range(len(notes)) if meta[i]["low_conf"]]
    if flagged:
        lines_out.append("# Low-confidence notes to review:")
        for i, n, sf, m in flagged:
            alts = ", ".join(f"S{s}:F{fr}" for s, fr in m["ranked"]) or "none"
            reason = []
            if n["audio_conf"] < 0.45:
                reason.append(f"audio_conf={n['audio_conf']:.2f}")
            if not m["has_hand"]:
                reason.append("hand_occluded")
            elif len(n["cands"]) > 1 and m["margin"] < 0.65:
                reason.append(f"close_candidates(margin={m['margin']:.2f})")
            lines_out.append(f"#   Note #{i} @ {n['time_s']:.2f}s ({n['note']}): "
                             f"picked {f'S{sf[0]}:F{sf[1]}' if sf else '?'} | top candidates: [{alts}] "
                             f"({' / '.join(reason)})")
    return "\n".join(lines_out) + "\n"


def save_onset_strip(video_path: Path, grid: dict, notes, pred_vit, meta, gt, out_path: Path):
    import sys
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vision.fretboard_grid import draw_grid_overlay

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    thumbs = []
    for i, n in enumerate(notes):
        # Grab frame ~60ms after pluck so finger is pressed
        f_idx = int(round((n["time_s"] + 0.06) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, f_idx))
        ok, frame = cap.read()
        if not ok:
            continue
        hl = []
        for (s, fr) in n["cands"]:
            hl.append((s, fr, (0, 200, 255), ""))  # candidate positions in amber
        if gt and i < len(gt):
            hl.append((gt[i][0], gt[i][1], (255, 180, 0), "GT"))
        if pred_vit[i] is not None:
            ok_gt = (gt is None or i >= len(gt) or pred_vit[i] == gt[i])
            col = (0, 255, 0) if ok_gt else (0, 0, 255)
            hl.append((pred_vit[i][0], pred_vit[i][1], col, f"S{pred_vit[i][0]}:F{pred_vit[i][1]}"))
        vis = draw_grid_overlay(frame, grid, highlight=hl)
        if meta[i]["tips_px"] is not None:
            for (x, y), fn in zip(meta[i]["tips_px"], FINGER_NAMES):
                cv2.circle(vis, (int(x), int(y)), 6, (255, 0, 255), -1)
                cv2.putText(vis, fn, (int(x) + 6, int(y) - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
        title = f"#{i} {n['time_s']:.2f}s {n['note']} -> {pred_vit[i]}"
        if gt and i < len(gt):
            title += f" (GT {gt[i]})"
        cv2.rectangle(vis, (0, 0), (540, 36), (0, 0, 0), -1)
        cv2.putText(vis, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
        h, w = vis.shape[:2]
        thumbs.append(cv2.resize(vis, (480, int(480 * h / w))))
    cap.release()
    if not thumbs:
        return
    cols = min(3, len(thumbs))
    rows = math.ceil(len(thumbs) / cols)
    blank = np.zeros_like(thumbs[0])
    while len(thumbs) < rows * cols:
        thumbs.append(blank)
    sheet = np.vstack([np.hstack(thumbs[r * cols:(r + 1) * cols]) for r in range(rows)])
    cv2.imwrite(str(out_path), sheet)
    print(f"Saved onset diagnostic strip -> {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--notes", required=True, help="<clip>_notes.csv from pilot_audio.py")
    ap.add_argument("--fingertips", required=True, help="<clip>_fingertips.csv from pilot_hands.py")
    ap.add_argument("--grid", required=True, help="<clip>_grid.json from fretboard_grid.py")
    ap.add_argument("--gt", default=None, help="Optional ground-truth tab CSV (tabs/<clip>.csv)")
    ap.add_argument("--video", default=None, help="Optional video to render visual onset diagnostic strip")
    ap.add_argument("--trans-weight", type=float, default=1.0, help="Weight on Viterbi hand-movement transition cost")
    ap.add_argument("--max-fret", type=int, default=5, help="Maximum fret in scope (5 core, 12 stretch)")
    ap.add_argument("--out", default="outputs/pilot")
    args = ap.parse_args()

    notes = load_notes(Path(args.notes))
    ft_rows = load_fingertips(Path(args.fingertips))
    grid = json.loads(Path(args.grid).read_text(encoding="utf-8"))
    gt = load_gt(Path(args.gt)) if args.gt else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(args.notes).stem.replace("_notes", "")

    p_aud, p_grd, p_vit, meta = decode_all(notes, ft_rows, grid, trans_weight=args.trans_weight,
                                           max_fret=args.max_fret)

    # Per-note printout
    print(f"\n{'#':>2} {'time':>5} {'note':>4}  {'candidates':<14} {'audio_low':<9} {'greedy':<9} {'viterbi':<9}"
          + ("  GT" if gt else ""))
    for i, n in enumerate(notes):
        c_str = " ".join(f"{s}:{fr}" for s, fr in n["cands"])
        fa = f"{p_aud[i][0]}:{p_aud[i][1]}" if p_aud[i] else "?"
        fg = f"{p_grd[i][0]}:{p_grd[i][1]}" if p_grd[i] else "?"
        fv = f"{p_vit[i][0]}:{p_vit[i][1]}{'?' if meta[i]['low_conf'] else ''}" if p_vit[i] else "?"
        gt_str = f"  {gt[i][0]}:{gt[i][1]}" if (gt and i < len(gt)) else ""
        print(f"{i:>2} {n['time_s']:>5.2f} {n['note']:>4}  {c_str:<14} {fa:<9} {fg:<9} {fv:<9}{gt_str}")

    # Save decoded CSV
    dec_csv = out / f"{stem}_decoded.csv"
    with open(dec_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["note_index", "time_s", "note", "candidates", "audio_lowest", "greedy", "viterbi", "low_conf"])
        for i, n in enumerate(notes):
            fmt = lambda x: f"{x[0]}:{x[1]}" if x else ""  # noqa: E731
            w.writerow([i, f"{n['time_s']:.3f}", n["note"],
                        " ".join(f"{s}:{fr}" for s, fr in n["cands"]),
                        fmt(p_aud[i]), fmt(p_grd[i]), fmt(p_vit[i]), int(meta[i]["low_conf"])])

    # Render and save editable ASCII tab
    tab_txt = render_ascii_tab(stem, notes, p_vit, meta, decoder_name="viterbi")
    tab_path = out / f"{stem}_tab.txt"
    tab_path.write_text(tab_txt, encoding="utf-8")
    print(f"\n{tab_txt}")
    print(f"Saved editable tab -> {tab_path}")

    # Accuracy summary against ground truth (overall + ambiguous-only!)
    if gt:
        n_eval = min(len(gt), len(notes))
        amb_idx = [i for i in range(n_eval) if len(notes[i]["cands"]) > 1]
        print(f"\n=== Position Accuracy on {stem} (n={n_eval} aligned notes, {len(amb_idx)} ambiguous) ===")
        for label, preds in [("Audio-only (lowest fret)", p_aud),
                             ("Note-by-note (greedy A+V)", p_grd),
                             ("Viterbi (proposed A+V)", p_vit)]:
            all_ok = sum(preds[i] == gt[i] for i in range(n_eval))
            amb_ok = sum(preds[i] == gt[i] for i in amb_idx)
            amb_str = f"{amb_ok}/{len(amb_idx)} = {amb_ok / len(amb_idx):.0%}" if amb_idx else "n/a"
            print(f"  {label:<27} overall: {all_ok:>2}/{n_eval} = {all_ok / max(1, n_eval):>4.0%}   "
                  f"| ambiguous-only: {amb_str}")

    if args.video:
        save_onset_strip(Path(args.video), grid, notes, p_vit, meta, gt, out / f"{stem}_onsets.jpg")


if __name__ == "__main__":
    main()
