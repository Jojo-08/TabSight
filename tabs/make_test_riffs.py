"""Generate 20 pre-designed unseen test riffs (frets 0-5) + 5 optional stretch riffs (frets 0-12).

Writes:
  tabs/test/riff01.csv .. riff20.csv         (core unseen test set, frets 0-5)
  tabs/stretch/stretch01.csv .. stretch05.csv (optional stretch goal, frets 0-12)
  tabs/test/manifest.csv                     (metadata: group, note count, ambiguous count)
  recordings/TEST_RIFFS_SHEET.txt            (printable ASCII tab sheet to play from while recording)

Riff groups (frets 0-5, standard tuning, single notes):
  - open   (riff01-riff05): plays ambiguous pitches on open strings (5:0, 4:0, 3:0, 2:0, 1:0)
  - closed (riff06-riff13): plays ambiguous pitches on fretted positions (6:5, 5:5, 4:5, 3:4, 3:5, 2:5)
  - mixed  (riff14-riff20): mixes open + fretted versions of the same pitch & position shifts

Usage:
  python tabs/make_test_riffs.py
"""
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fusion.candidates import STANDARD_TUNING, candidates_for_midi, midi_to_name  # noqa: E402

STRING_NAMES = {1: "e", 2: "B", 3: "G", 4: "D", 5: "A", 6: "E"}

# Each entry: (clip_id, group, title, [(string, fret), ...])
CORE_RIFFS = [
    # --- Group 1: Open-position riffs (verify vision doesn't over-bias to fretted notes) ---
    ("riff01", "open", "Open E-minor climb (frets 0-3)", [
        (6, 0), (6, 2), (6, 3), (5, 0), (5, 2), (4, 0),
        (4, 2), (3, 0), (3, 2), (2, 0), (1, 0), (2, 0),
    ]),
    ("riff02", "open", "Open G-major arpeggio walk", [
        (6, 3), (5, 2), (4, 0), (3, 0), (2, 0), (1, 3),
        (1, 0), (2, 0), (3, 0), (4, 0), (5, 2), (6, 3),
    ]),
    ("riff03", "open", "Open C-major cowboy scale", [
        (5, 3), (4, 0), (4, 2), (4, 3), (3, 0), (3, 2),
        (2, 0), (2, 1), (2, 3), (1, 0), (2, 1), (3, 0),
    ]),
    ("riff04", "open", "Open A-minor folk motif", [
        (5, 0), (5, 2), (5, 3), (4, 0), (4, 2), (3, 0),
        (3, 2), (2, 1), (2, 0), (3, 2), (4, 2), (5, 0),
    ]),
    ("riff05", "open", "Open D-pentatonic melody", [
        (4, 0), (4, 2), (3, 0), (3, 2), (2, 0), (2, 3),
        (1, 0), (1, 2), (1, 0), (2, 3), (3, 2), (4, 0),
    ]),

    # --- Group 2: Closed-position riffs (ambiguous pitches played at frets 4-5) ---
    ("riff06", "closed", "A-minor pentatonic box (frets 2-5)", [
        (6, 5), (5, 3), (5, 5), (4, 2), (4, 5), (3, 2),
        (3, 5), (2, 3), (2, 5), (1, 3), (1, 5), (2, 5),
    ]),
    ("riff07", "closed", "Bassline on Low E & A (5th fret A2/D3)", [
        (6, 3), (6, 5), (5, 3), (5, 5), (4, 3), (4, 5),
        (4, 3), (5, 5), (5, 3), (6, 5), (6, 3), (6, 5),
    ]),
    ("riff08", "closed", "Mid-neck C-major box (frets 2-5)", [
        (5, 3), (5, 5), (4, 2), (4, 3), (4, 5), (3, 2),
        (3, 4), (3, 5), (2, 3), (2, 5), (3, 5), (3, 4),
    ]),
    ("riff09", "closed", "Closed G-major rock riff (frets 2-5)", [
        (6, 3), (6, 5), (5, 2), (5, 5), (4, 2), (4, 5),
        (3, 2), (3, 4), (2, 3), (2, 5), (3, 4), (4, 5),
    ]),
    ("riff10", "closed", "Blues turnaround on strings 4-2 (frets 2-5)", [
        (4, 5), (4, 3), (4, 2), (5, 5), (4, 2), (4, 5),
        (3, 2), (3, 4), (3, 5), (2, 5), (3, 5), (3, 4),
    ]),
    ("riff11", "closed", "Upper-strings closed melody (B3/C4/E4 fretted)", [
        (3, 2), (3, 4), (3, 5), (2, 3), (2, 5), (1, 3),
        (1, 5), (2, 5), (2, 3), (3, 5), (3, 4), (4, 5),
    ]),
    ("riff12", "closed", "Descending closed scale from E4 (2:5) to A2 (6:5)", [
        (2, 5), (2, 3), (3, 5), (3, 4), (3, 2), (4, 5),
        (4, 3), (4, 2), (5, 5), (5, 3), (5, 2), (6, 5),
    ]),
    ("riff13", "closed", "Syncopated 5th-fret anchor lick", [
        (6, 5), (5, 5), (4, 5), (3, 4), (3, 5), (2, 5),
        (3, 5), (3, 4), (4, 5), (5, 5), (6, 5), (5, 3),
    ]),

    # --- Group 3: Mixed-position & shift riffs (same pitch open vs fretted; tests Viterbi!) ---
    ("riff14", "mixed", "Same-pitch echo: A2 & D3 (open then 5th fret)", [
        (5, 0), (5, 2), (5, 3), (5, 5), (4, 0), (4, 2),
        (4, 5), (3, 0), (3, 2), (3, 4), (2, 0), (2, 5),
    ]),
    ("riff15", "mixed", "Same-pitch echo: E4 & B3 (fretted then open)", [
        (2, 5), (2, 3), (2, 1), (1, 0), (2, 0), (3, 4),
        (3, 2), (3, 0), (4, 5), (4, 2), (4, 0), (5, 0),
    ]),
    ("riff16", "mixed", "Low-to-high position shift (C4 as 2:1 then 3:5)", [
        (5, 3), (4, 2), (3, 0), (2, 1), (2, 3), (1, 0),
        (2, 5), (2, 3), (3, 5), (3, 4), (4, 5), (5, 5),
    ]),
    ("riff17", "mixed", "High-to-low shift (G3 as 4:5 then 3:0)", [
        (4, 5), (3, 4), (2, 5), (2, 3), (3, 5), (3, 2),
        (3, 0), (4, 2), (4, 0), (5, 3), (5, 2), (5, 0),
    ]),
    ("riff18", "mixed", "Alternating pedal open A2 with fretted D3/G3", [
        (5, 0), (5, 3), (5, 5), (5, 0), (4, 2), (4, 5),
        (5, 0), (3, 2), (3, 4), (2, 1), (2, 3), (2, 5),
    ]),
    ("riff19", "mixed", "String-skipping mixed lick (tests transition prior)", [
        (6, 5), (4, 5), (5, 5), (3, 4), (4, 5), (2, 5),
        (1, 0), (2, 1), (3, 0), (4, 2), (4, 0), (5, 0),
    ]),
    ("riff20", "mixed", "Full-range phrase (frets 0-5 across all 6 strings)", [
        (6, 0), (6, 3), (6, 5), (5, 3), (5, 5), (4, 2),
        (4, 5), (3, 4), (3, 5), (2, 3), (2, 5), (1, 0), (1, 3), (1, 5),
    ]),
]

# Optional stretch riffs (frets 0-12)
STRETCH_RIFFS = [
    ("stretch01", "stretch_0_12", "E-minor pentatonic 12th-fret box (frets 7-12)", [
        (6, 12), (5, 10), (5, 12), (4, 9), (4, 12), (3, 9),
        (3, 12), (2, 10), (2, 12), (1, 10), (1, 12), (2, 12),
    ]),
    ("stretch02", "stretch_0_12", "Same note A3 across 3 positions (5:12, 4:7, 3:2)", [
        (5, 12), (4, 10), (4, 7), (3, 5), (3, 2), (4, 5),
        (4, 7), (3, 9), (2, 8), (2, 10), (1, 7), (1, 12),
    ]),
    ("stretch03", "stretch_0_12", "A-minor diagonal run (frets 5-10)", [
        (6, 5), (6, 8), (5, 5), (5, 7), (4, 5), (4, 7),
        (3, 5), (3, 7), (3, 9), (2, 8), (2, 10), (1, 8),
    ]),
    ("stretch04", "stretch_0_12", "Mid-neck C-major melody (frets 5-9)", [
        (5, 8), (4, 5), (4, 7), (4, 9), (3, 5), (3, 7),
        (3, 9), (2, 6), (2, 8), (2, 10), (1, 7), (1, 8),
    ]),
    ("stretch05", "stretch_0_12", "Full neck climb (frets 0 -> 12)", [
        (6, 0), (6, 3), (5, 2), (5, 5), (4, 5), (4, 7),
        (3, 7), (3, 9), (2, 8), (2, 10), (1, 10), (1, 12),
    ]),
]


def format_ascii_tab(notes):
    board = {s: [f"{STRING_NAMES[s]}|-"] for s in range(1, 7)}
    for s_hit, fr in notes:
        tok = str(fr)
        width = max(4, len(tok) + 2)
        for s in range(1, 7):
            board[s].append(tok.ljust(width, "-") if s == s_hit else "-" * width)
    return "\n".join("".join(board[s]) + "|" for s in range(1, 7))


def write_set(riffs, out_dir: Path, max_fret: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    sheet_blocks = []
    for cid, group, title, notes in riffs:
        csv_path = out_dir / f"{cid}.csv"
        amb = 0
        non_lowest = 0
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["note_index", "string", "fret"])
            for i, (s, fr) in enumerate(notes):
                assert 1 <= s <= 6 and 0 <= fr <= max_fret, f"Invalid ({s},{fr}) in {cid}"
                w.writerow([i, s, fr])
                midi = STANDARD_TUNING[s] + fr
                cands = candidates_for_midi(midi, max_fret=max_fret)
                if len(cands) > 1:
                    amb += 1
                    lowest = min(cands, key=lambda c: (c[1], c[0]))
                    if (s, fr) != lowest:
                        non_lowest += 1
        note_names = " ".join(midi_to_name(STANDARD_TUNING[s] + fr) for s, fr in notes)
        manifest_rows.append((cid, group, len(notes), amb, non_lowest, title))
        sheet_blocks.append(
            f"=== {cid.upper()} [{group}] - {title} ===\n"
            f"Notes ({len(notes)}, {amb} ambiguous, {non_lowest} non-lowest): {note_names}\n"
            f"{format_ascii_tab(notes)}\n"
        )
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["clip_id", "group", "n_notes", "n_ambiguous", "n_non_lowest", "title"])
        w.writerows(manifest_rows)
    return manifest_rows, sheet_blocks


def main():
    core_rows, core_blocks = write_set(CORE_RIFFS, ROOT / "tabs" / "test", max_fret=5)
    stretch_rows, stretch_blocks = write_set(STRETCH_RIFFS, ROOT / "tabs" / "stretch", max_fret=12)

    tot_notes = sum(r[2] for r in core_rows)
    tot_amb = sum(r[3] for r in core_rows)
    tot_nonlow = sum(r[4] for r in core_rows)
    audio_ceiling = (tot_notes - tot_nonlow) / tot_notes

    header = (
        "=======================================================================\n"
        "  TABSIGHT UNSEEN TEST RIFF RECORDING SHEET (Standard Tuning EADGBE)\n"
        "=======================================================================\n"
        "Recording tips (keep identical to pilot01):\n"
        "  1. Fixed camera/tripod, frets 0-12 visible, clean amp tone, quiet room.\n"
        "  2. First 1-2 seconds: hand OFF the neck (clean open-neck view).\n"
        "  3. Play one clear single note at a time (~1-2 notes/sec), let each ring.\n"
        "  4. Save core clips as:    recordings/test/riff01.mp4 .. riff20.mp4\n"
        "     Save stretch clips as: recordings/stretch/stretch01.mp4 .. stretch05.mp4\n"
        f"\nCore set stats (20 riffs, frets 0-5): {tot_notes} notes total | "
        f"{tot_amb} ambiguous ({tot_amb/tot_notes:.0%}) | "
        f"{tot_nonlow} played at non-lowest fret\n"
        f"Theoretical audio-only (lowest fret) ceiling even with 100% pitch: {audio_ceiling:.1%}\n"
        "=======================================================================\n\n"
    )
    sheet_path = ROOT / "recordings" / "TEST_RIFFS_SHEET.txt"
    sheet_path.parent.mkdir(parents=True, exist_ok=True)
    sheet_path.write_text(
        header
        + "-------------------- CORE TEST SET (FRETS 0-5) --------------------\n\n"
        + "\n".join(core_blocks)
        + "\n---------------- OPTIONAL STRETCH SET (FRETS 0-12) ----------------\n\n"
        + "\n".join(stretch_blocks),
        encoding="utf-8",
    )
    print(f"Wrote {len(core_rows)} core test CSVs -> tabs/test/ ({tot_notes} notes, {tot_amb} ambiguous, "
          f"audio-only ceiling {audio_ceiling:.1%})")
    print(f"Wrote {len(stretch_rows)} stretch CSVs -> tabs/stretch/ ({sum(r[2] for r in stretch_rows)} notes)")
    print(f"Wrote printable ASCII sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
