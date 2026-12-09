# Test set 1: 16 YouTube clips of local matches (10 Dec 2026)

The clips themselves are not in git (`*.mp4` is ignored). Put them in this
folder; `rename_clips.ps1` renames your downloaded files (c9.mp4 ...) to
T01.mp4 ... T16.mp4 and deletes nothing:

    cd data\test_matches
    powershell -ExecutionPolicy Bypass -File .\rename_clips.ps1

- T01-T09 keepers, T10-T16 maybes (mark the keepers first).
- `Project_R_test_set.xlsx` (sheet Matches): each clip's YouTube link, channel,
  length and old file name. Fill in kit colours, team names and Sound
  ("yes" = crowd or whistle, "music" = drop the clip). Permission is "not asked".
- `marks/T01_Anik.xlsx` ... `marks/T16_Aryan.xlsx`: one marking file per clip per
  marker, Match ID and marker already filled in. Do not open the other
  person's files until both are done.
- `candidate_links.txt`: all 30 candidates with their check verdicts.
- `Project_R_marking_template.xlsx`: empty file for new clips
  (or `python src/make_marking_sheet.py`).

When both markers have finished a clip:

    python src\score_test_set.py agree data\test_matches\marks\T01_Anik.xlsx data\test_matches\marks\T01_Aryan.xlsx

then settle the yellow rows of `marks\T01_settle.xlsx` together. Only then run
the app on the clip (Video tab) and score it:

    python src\score_test_set.py system data\test_matches\marks\T01_settle.xlsx outputs\live\<session>

Guide: https://claude.ai/artifact/DQYhronerxJdtrayu9Nc8W
