# Test set 1: 14 YouTube clips of local matches (10 Dec 2026)

The clips are your own files t1.mp4 ... t16.mp4 in this folder (not in git,
`*.mp4` is ignored). The test set is 14 of them:

| Group | Clips |
| --- | --- |
| Keepers (mark first) | t1, t2, t3, t5, t6, t8, t9, t12, t13 |
| Maybes (drop any with music) | t4, t11, t14, t15, t16 |
| Not in the test set | t7 (under 1 min), t10 (pre-match only), t17 (casual kickabout) |

- `Project_R_test_set.xlsx` (sheet Matches): each clip's YouTube link, channel and
  length. Fill in kit colours, team names and Sound ("yes" = crowd or whistle,
  "music" = drop the clip). Permission is "not asked".
- `marks/t1_Anik.xlsx` ... `marks/t16_Aryan.xlsx`: one marking file per clip per
  marker, Match ID and marker already filled in. Do not open the other
  person's files until both are done.
- `candidate_links.txt`: all 30 candidates with their check verdicts (link IDs C01-C30;
  t1=C02, t2=C03, t3=C04, t4=C05, t5=C06, t6=C11, t8=C13, t9=C14, t11=C17,
  t12=C18, t13=C19, t14=C21, t15=C22, t16=C24).
- `Project_R_marking_template.xlsx`: empty file for new clips
  (or `python src/make_marking_sheet.py`).
- `marks/T01_*.xlsx` ... `marks/T16_*.xlsx` and `rename_clips.ps1` are from the first
  numbering and are not used; do not mark in them.

## Marking page (faster than the Excel files)

Open `marker.html` (this folder) in Chrome or Edge. Pick the clip (t1.mp4), check
the Match ID (filled from the file name) and Marker (Anik unless you change it),
choose both kit colours, then play the clip with sound and press one key the
moment each event happens:

| Key | Event | Key | Event |
| --- | --- | --- | --- |
| G | Goal | K | Goal kick |
| S | Shot | Y | Yellow card |
| C | Corner kick | R | Red card |
| F | Free kick | B | Kick-off |
| O | Foul | H | Half time / full time |
| P | Penalty | X | Shootout kick |
| T | Throw-in | | |

Then 1 or 2 = which team (Team 1 / Team 2 kit), U = not sure, Backspace = remove
the last one, Space = play/pause, left/right arrow = 3 s back/on, [ ] = slower/faster.
Each row can be fixed in the list, and the play button on a row watches it again.
Marks are kept in the browser as you go; Save file (Ctrl+S) puts `t1_Anik.csv`
in Downloads. Move it to `marks\`. The scorer reads `.csv` and `.xlsx` alike.
"Continue a saved file" opens a saved .csv to carry on.

When both markers have finished a clip:

    python src\score_test_set.py agree data\test_matches\marks\t1_Anik.csv data\test_matches\marks\t1_Aryan.csv

(or the .xlsx files, if you marked in Excel)

then settle the yellow rows of `marks\t1_settle.xlsx` together. Only then run
the app on the clip (Video tab, press only Kick-off) and score it:

    python src\score_test_set.py system data\test_matches\marks\t1_settle.xlsx outputs\live\<session>

Guide: https://claude.ai/artifact/DQYhronerxJdtrayu9Nc8W
