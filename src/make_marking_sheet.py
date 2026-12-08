"""
The empty marking file for the journal test set: one copy per marker per
match (T01_Anik.xlsx, T01_Aryan.xlsx), read by score_test_set.py.

    python src/make_marking_sheet.py --out data/test_matches/marks/Project_R_marking_template.xlsx

Sheets: Read me, Events (what the marker fills in), Matches (one row per
test match), Event list (what to mark and when), Counts (totals so far).
"""

import argparse
from pathlib import Path

from score_test_set import COLOURS, EVENTS

GUIDE_URL = "https://claude.ai/artifact/DQYhronerxJdtrayu9Nc8W"
ROWS = 1500                     # rows ready for events

# (event, mark the time when, team to write, notes)
WHEN = {
    "goal": ("the ball crosses the line (if unseen: the referee points to the centre)",
             "scoring team", "own goal, header, from a penalty"),
    "shot": ("the ball is kicked or headed at goal", "shooting team",
             "saved, off target, blocked, hit post"),
    "corner": ("the corner is taken", "team taking it", ""),
    "freekick": ("the free kick is taken", "team taking it", "direct, near the box"),
    "foul": ("the foul happens (contact), whistle or not", "team that fouled",
             "advantage played"),
    "penalty": ("the penalty is taken", "team taking it", "scored, saved, missed"),
    "throw_in": ("the ball leaves the thrower's hands", "team throwing", ""),
    "goal_kick": ("the goal kick is taken", "team taking it", ""),
    "yellow_card": ("the card is shown", "player's team", "jersey number if seen"),
    "red_card": ("the card is shown", "player's team", "jersey number if seen"),
    "kickoff": ("the first kick, at the start of each half and after each goal",
                "team kicking off", "start of half or after goal"),
    "half_end": ("the final whistle of the half", "none", ""),
    "shootout_kick": ("each kick in a penalty shootout", "team taking it",
                      "scored, saved, missed"),
}


def make(path):
    from openpyxl import Workbook
    from openpyxl.comments import Comment
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    arial = Font(name="Arial", size=10)
    bold = Font(name="Arial", size=10, bold=True)
    title = Font(name="Arial", size=14, bold=True)
    grey = PatternFill("solid", fgColor="D9D9D9")
    fill_in = PatternFill("solid", fgColor="FFF2CC")
    wrap = Alignment(wrap_text=True, vertical="top")

    def header(sheet, row, heads, widths):
        for column, (head, width) in enumerate(zip(heads, widths), start=1):
            cell = sheet.cell(row=row, column=column, value=head)
            cell.font, cell.fill = bold, grey
            sheet.column_dimensions[cell.column_letter].width = width

    book = Workbook()

    # -- Read me --------------------------------------------------------
    readme = book.active
    readme.title = "Read me"
    lines = [
        ("Project R: event marking file", title),
        ("One copy of this file per marker per match. Name it <match>_<marker>.xlsx, "
         "for example T01_Anik.xlsx.", arial),
        ("Fill in only the yellow cells. Do not look at the other marker's file or at "
         "Project R's output for this match until you have finished.", arial),
        ("", arial),
        ("Steps", bold),
        ("1. On the Events sheet, write the match ID (T01, T02 ...) and your name at the top.",
         arial),
        ("2. Watch the match file in VLC at normal speed. Pause and go back as often as you like.",
         arial),
        ("3. One row per event: the time shown by the player (mm:ss from the start of the "
         "file), the event, the team by kit colour, sure or unsure.", arial),
        ("4. Times: type 07:26 or 7:26. Past one hour keep counting minutes: 1 h 5 min 3 s is "
         "65:03. The Time column is kept as text so Excel does not change it.", arial),
        ("5. Mark only the 13 events on the Event list sheet, at the moment it gives.", arial),
        ("6. Save, and put the file in F:\\AI_Projects\\Project--R\\data\\test_matches\\marks\\.",
         arial),
        ("", arial),
        ("Example rows (how the Events sheet looks when filled)", bold),
    ]
    for n, (text, font) in enumerate(lines, start=1):
        readme.cell(row=n, column=1, value=text).font = font
    example_at = len(lines) + 1
    heads = ["Time (mm:ss)", "Event", "Team (kit colour)", "Jersey no.", "Sure?", "Notes"]
    header(readme, example_at, heads, [14, 22, 18, 11, 9, 44])
    examples = [("03:03", "Corner kick", "white", None, "sure", ""),
                ("07:26", "Goal", "red", 9, "sure", "header"),
                ("09:00", "Foul", "white", None, "unsure", "in the box, camera far away"),
                ("09:22", "Penalty", "red", 10, "sure", "scored"),
                ("09:22", "Goal", "red", 10, "sure", "from a penalty")]
    for n, row in enumerate(examples, start=example_at + 1):
        for column, value in enumerate(row, start=1):
            readme.cell(row=n, column=column, value=value).font = arial
    after = example_at + len(examples) + 2
    readme.cell(row=after, column=1, value="Full guide (what counts, how to settle):").font = bold
    link = readme.cell(row=after + 1, column=1, value=GUIDE_URL)
    link.hyperlink, link.font = GUIDE_URL, Font(name="Arial", size=10, color="0563C1",
                                                underline="single")
    readme.column_dimensions["A"].width = 14

    # -- Events ---------------------------------------------------------
    events = book.create_sheet("Events")
    events["A1"], events["A2"] = "Match ID", "Marker"
    events["A1"].font = events["A2"].font = bold
    for ref in ("B1", "B2"):
        events[ref].fill, events[ref].font = fill_in, arial
    events["D1"] = "Fill the yellow cells. One row per event. Time = video file time, mm:ss."
    events["D1"].font = arial
    heads = ["Time (mm:ss)", "Event", "Team (kit colour)", "Jersey no.", "Sure?", "Notes"]
    header(events, 4, heads, [14, 22, 18, 11, 9, 50])
    events["A4"].comment = Comment("Time shown by the video player, from the start of the "
                                   "file: 07:26. Past an hour: 65:03.", "Project R")
    first, last = 5, 4 + ROWS
    for row in events.iter_rows(min_row=first, max_row=last, max_col=len(heads)):
        for cell in row:
            cell.fill, cell.font = fill_in, arial
        row[0].number_format = "@"
    kinds = DataValidation(type="list", formula1="='Event list'!$A$2:$A$14",
                           allow_blank=True, showErrorMessage=True,
                           errorTitle="Event", error="Pick one of the 13 events in the list.")
    colours = DataValidation(type="list", formula1="='Event list'!$H$2:$H$13",
                             allow_blank=True)
    sure = DataValidation(type="list", formula1='"sure,unsure"', allow_blank=True)
    for validation, column in ((kinds, "B"), (colours, "C"), (sure, "E")):
        events.add_data_validation(validation)
        validation.add(f"{column}{first}:{column}{last}")
    events.freeze_panes = "A5"
    events.auto_filter.ref = f"A4:F{last}"

    # -- Matches --------------------------------------------------------
    matches = book.create_sheet("Matches")
    heads = ["Match ID", "File name", "Match date", "Ground / place", "Team A name",
             "Team A kit colour", "Team B name", "Team B kit colour", "Source",
             "Link", "Permission", "Length (mm:ss)", "Sound", "Scoreboard on screen",
             "Halves in the file", "Notes"]
    header(matches, 1, heads, [10, 30, 12, 20, 16, 15, 16, 15, 12, 30, 12, 13, 8, 12, 12, 40])
    example = ["T00 (example)", "T00_Rotonpur_2022-03-14.mp4", "2022-03-14", "Rotonpur field",
               "Rotonpur XI", "red", "Dinajpur FC", "white", "YouTube",
               "https://www.youtube.com/...", "asked", "94:10", "yes", "yes", "both",
               "phone in the stands; replays cut in after goals"]
    for column, value in enumerate(example, start=1):
        cell = matches.cell(row=2, column=column, value=value)
        cell.font = Font(name="Arial", size=10, italic=True, color="7F7F7F")
    for row in matches.iter_rows(min_row=3, max_row=12, max_col=len(heads)):
        for cell in row:
            cell.fill, cell.font = fill_in, arial
        row[11].number_format = "@"
    match_lists = [
        (DataValidation(type="list", formula1="='Event list'!$H$2:$H$12", allow_blank=True),
         ("F", "H")),
        (DataValidation(type="list", formula1='"own recording,YouTube,Facebook,other"',
                        allow_blank=True), ("I",)),
        (DataValidation(type="list", formula1='"yes,asked,no,own"', allow_blank=True), ("K",)),
        (DataValidation(type="list", formula1='"yes,no"', allow_blank=True), ("M", "N")),
        (DataValidation(type="list", formula1='"both,first only,second only"',
                        allow_blank=True), ("O",)),
    ]
    for validation, columns in match_lists:
        matches.add_data_validation(validation)
        for column in columns:
            validation.add(f"{column}3:{column}12")
    matches.freeze_panes = "B2"

    # -- Event list -----------------------------------------------------
    event_list = book.create_sheet("Event list")
    heads = ["Event", "Mark the time when", "Team to write", "Notes column",
             "Markers agree if within (s)", "", "", "Kit colours"]
    header(event_list, 1, heads, [22, 60, 18, 34, 14, 3, 3, 14])
    for n, (label, key, seconds) in enumerate(EVENTS, start=2):
        when, team, notes = WHEN[key]
        for column, value in enumerate((label, when, team, notes, seconds), start=1):
            cell = event_list.cell(row=n, column=column, value=value)
            cell.font, cell.alignment = arial, wrap
    for n, colour in enumerate(COLOURS + ["none"], start=2):
        event_list.cell(row=n, column=8, value=colour).font = arial
    rules = [
        "A shot that scores is marked once, as Goal. A penalty that scores gets two rows: "
        "Penalty and Goal.",
        "A foul gets its own row, and the free kick after it gets another.",
        "Do not mark events seen only in a replay.",
        "Camera missed the moment but the event is clear (restart shown, referee signals): "
        "mark your best time and choose unsure.",
    ]
    start = len(EVENTS) + 3
    event_list.cell(row=start, column=1, value="Rules").font = bold
    for n, rule in enumerate(rules, start=start + 1):
        event_list.cell(row=n, column=1, value=rule).font = arial
    event_list.freeze_panes = "A2"

    # -- Counts ---------------------------------------------------------
    counts = book.create_sheet("Counts")
    header(counts, 1, ["Event", "Marked", "Unsure"], [22, 10, 10])
    for n, (label, _, _) in enumerate(EVENTS, start=2):
        counts.cell(row=n, column=1, value=label).font = arial
        counts.cell(row=n, column=2,
                    value=f"=COUNTIFS(Events!$B${first}:$B${last},$A{n})").font = arial
        counts.cell(row=n, column=3,
                    value=f'=COUNTIFS(Events!$B${first}:$B${last},$A{n},'
                          f'Events!$E${first}:$E${last},"unsure")').font = arial
    total = len(EVENTS) + 2
    counts.cell(row=total, column=1, value="All events").font = bold
    counts.cell(row=total, column=2, value=f"=SUM(B2:B{total - 1})").font = bold
    counts.cell(row=total, column=3, value=f"=SUM(C2:C{total - 1})").font = bold

    for sheet in book.worksheets:          # only Events selected (else Excel groups them)
        sheet.sheet_view.tabSelected = sheet.title == "Events"
    book.active = book.sheetnames.index("Events")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    book.save(path)
    return Path(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path,
                        default=Path("data/test_matches/marks/Project_R_marking_template.xlsx"))
    args = parser.parse_args()
    print("Made", make(args.out))


if __name__ == "__main__":
    main()
