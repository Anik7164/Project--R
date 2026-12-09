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

When both markers have finished a clip:

    python src\score_test_set.py agree data\test_matches\marks\t1_Anik.xlsx data\test_matches\marks\t1_Aryan.xlsx

then settle the yellow rows of `marks\t1_settle.xlsx` together. Only then run
the app on the clip (Video tab, press only Kick-off) and score it:

    python src\score_test_set.py system data\test_matches\marks\t1_settle.xlsx outputs\live\<session>

Guide: https://claude.ai/artifact/DQYhronerxJdtrayu9Nc8W
