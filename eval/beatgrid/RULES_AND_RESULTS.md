Beat grid accuracy check (pre-registered 2026-11-30, before running)
Data: eval/heldout/data/slakh (20 songs). Truth = beats/downbeats/time signature of bass.mid (pretty_midi), drums.mid if bass missing.
Tracker: backend/scripts/beat_grid.track_beats (same as app). Metrics (tolerance 70 ms, mir_eval defaults):
 1. Beat F-measure. Pass if median >= 0.90. Half/double tempo counted separately (F vs truth beats at 2x / every other).
 2. Grid hit rate: share of truth beats within 35 ms of a grid line. New = tracked beats; Old = fixed grid at tracked median tempo from 0 s.
 3. Downbeat F-measure (report), meter correct (beat_grid._meter == MIDI numerator) (report).
No rule changes after seeing results.

Check 1 result: INVALID. The heldout Slakh MIDIs have tempo stripped (all 120 bpm, 1 tempo event), so MIDI beats are not truth.
Check 2 (pre-registered 2026-11-30, before running): truth = drum note onsets from drums.mid (exact, tempo-free), same 20 songs, beats reused from check 1 run (re-tracked).
 Metric: share of drum onsets within 25 ms of a 16th subdivision (beat/4) of
   NEW = tracked beats (what the editor now uses),
   OLD-A = fixed grid at tracked median tempo from 0 s,
   OLD-B = same fixed tempo with the best phase (most generous old grid).
 Pass if NEW median >= 0.85 and NEW >= OLD-B on >= 16/20 songs.

Check 2 result: NEW median 0.903 (>=0.85 pass), NEW>=OLD-B on 15/20 (needs 16) -> FAIL by one song. NEW>=OLD-A on 17/20.
Diagnosis (on the 20 test songs, so they are no longer unseen for this): tracked beats lag drum onsets by +1.5..+30 ms (median ~12);
some songs have missed beats (interval ~2x), e.g. Track01901 has 17. A missed beat shifts every later bar by one beat.

Check 3 (pre-registered 2026-11-30, before running): gap fill = where an interval is r x the local median (9-interval window),
k=round(r)>=2 and |r-k|<0.25, insert k-1 evenly spaced beats. No other change (no offset correction, no extra-beat removal).
Data: eval/heldout/data/slakh_train (57 songs, not used for any beat decision so far). Same drum-onset hit metric (25 ms, 16ths).
Adopt if: no song drops by more than 0.01, AND median change over songs with >=1 filled gap is >= 0.

Check 3 result: 57 songs, 3 with filled gaps (33 beats added), worst change 0.000, median change on gap songs 0.000 -> ADOPTED
(fill_gaps in backend/scripts/beat_grid.py). The bar-numbering benefit is by construction; this metric cannot show it.
Scripts: drum_onset_hit.py (check 2), gap_fill_check.py (check 3). Run: .venv-backend/bin/python <script> "$PWD" out.json
