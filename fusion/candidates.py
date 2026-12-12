"""Pitch -> (string, fret) candidate generation for standard tuning.

String numbering follows tab convention: 1 = high E, 6 = low E.
Pure Python, no dependencies, so it runs anywhere.
"""

# Open-string MIDI numbers, standard tuning (E2 A2 D3 G3 B3 E4)
STANDARD_TUNING = {6: 40, 5: 45, 4: 50, 3: 55, 2: 59, 1: 64}
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def midi_to_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def name_to_midi(name: str) -> int:
    name = name.strip().replace("♯", "#")
    pitch, octave = (name[:2], name[2:]) if len(name) > 1 and name[1] == "#" else (name[:1], name[1:])
    return NOTE_NAMES.index(pitch.upper()) + 12 * (int(octave) + 1)


def candidates_for_midi(midi: int, max_fret: int = 5, tuning=STANDARD_TUNING):
    """All (string, fret) pairs that produce this MIDI pitch within 0..max_fret."""
    out = []
    for string, open_midi in sorted(tuning.items()):
        fret = midi - open_midi
        if 0 <= fret <= max_fret:
            out.append((string, fret))
    return out


def playable_range(max_fret: int = 5, tuning=STANDARD_TUNING):
    return min(tuning.values()), max(tuning.values()) + max_fret


if __name__ == "__main__":
    lo, hi = playable_range()
    print(f"Playable range (frets 0-5): {midi_to_name(lo)} .. {midi_to_name(hi)}")
    ambiguous = 0
    for m in range(lo, hi + 1):
        c = candidates_for_midi(m)
        ambiguous += len(c) > 1
        print(f"{midi_to_name(m):>4} (MIDI {m}): {c}")
    print(f"\n{ambiguous}/{hi - lo + 1} pitches have more than one position "
          f"-> this is the ambiguity your video + Viterbi must resolve.")
