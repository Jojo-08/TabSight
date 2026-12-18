# Ground-truth tabs

One CSV per clip, **same filename stem as the video** (`riff01.mp4` -> `riff01.csv`).
Write the tab *before* you record, then play exactly that.

```csv
note_index,string,fret
0,5,3
1,5,5
```

- `string`: tab convention, **1 = high E ... 6 = low E**
- `fret`: 0 = open string, 1-5 core scope (0-12 in stretch tests)
- One row per plucked note, in order. No chords (single-note riffs only).

`pilot_audio.py --gt tabs/riff01.csv` uses this to score pitch detection and the
audio-only baseline; `eval/run_benchmark.py` uses it to score all three decoders.

> Tip: for the pilot riffs, deliberately include notes with **more than one valid position**
> (e.g. D3 = string 5 fret 5 *or* string 4 open; G3 = 4:5 or 3:0; B3 = 3:4 or 2:0; E4 = 2:5 or 1:0),
> and play some of them at the *non-lowest* position. Otherwise the audio-only baseline gets
> 100% and you can't show that video helps.
