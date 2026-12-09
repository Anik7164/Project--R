import datetime
import json
from pathlib import Path

import pytest
from openpyxl import load_workbook

import make_marking_sheet
import score_test_set as sts


def fill(template, path, match_id, marker, rows):
    book = load_workbook(template)
    sheet = book["Events"]
    sheet["B1"], sheet["B2"] = match_id, marker
    for n, row in enumerate(rows, start=5):
        for column, value in enumerate(row, start=1):
            sheet.cell(row=n, column=column, value=value)
    book.save(path)
    return path


@pytest.fixture
def template(tmp_path):
    return make_marking_sheet.make(tmp_path / "template.xlsx")


def test_times_as_typed():
    assert sts.parse_time("07:26") == 446
    assert sts.parse_time("7:26") == 446
    assert sts.parse_time("65:03") == 3903
    assert sts.parse_time("1:05:03") == 3903
    assert sts.parse_time(datetime.time(12, 5)) == 725       # Excel made 12:05 a clock time
    assert sts.parse_time(datetime.timedelta(hours=75, minutes=30)) == 4530
    assert sts.parse_time("") is None
    with pytest.raises(ValueError):
        sts.parse_time("7.26 min")


def test_colours_are_the_systems():
    import ast
    source = (Path(sts.__file__).parent / "appearance.py").read_text(encoding="utf-8")
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and node.targets[0].id == "BENGALI_COLOUR_NAMES":
            assert sts.COLOURS == [key.value for key in node.value.keys]
            return
    raise AssertionError("BENGALI_COLOUR_NAMES not found")


def test_template_has_every_event(template):
    book = load_workbook(template)
    assert book.sheetnames == ["Read me", "Events", "Matches", "Event list", "Counts"]
    labels = [book["Event list"].cell(row=n, column=1).value for n in range(2, 15)]
    assert labels == [label for label, _, _ in sts.EVENTS]
    assert book["Events"]["A5"].number_format == "@"


def test_two_markers_agree_and_settle(template, tmp_path):
    anik = fill(template, tmp_path / "T01_Anik.xlsx", "T01", "Anik", [
        ("03:03", "Corner kick", "white", None, "sure", None),
        ("07:26", "Goal", "red", 9, "sure", "header"),
        ("09:00", "Foul", "white", None, "unsure", None),
        ("12:00", "Throw-in", "red", None, "sure", None),
    ])
    aryan = fill(template, tmp_path / "T01_Aryan.xlsx", "T01", "Aryan", [
        ("03:05", "Corner kick", "white", None, "sure", None),   # 2 s apart: same
        ("07:27", "Goal", "white", None, "sure", None),          # same goal, other team
        ("09:04", "Foul", None, None, "sure", None),             # 4 s: fouls allow 5
        ("12:09", "Throw-in", "red", None, "sure", None),        # 9 s: two throw-ins
    ])
    summary = sts.run_agree(anik, aryan)
    assert summary["both"] == 3
    assert summary["per_event"]["throw_in"] == {"first": 1, "second": 1, "both": 0,
                                                "agreement": 0.0}
    assert summary["team"] == {"both_named": 2, "same": 1}
    assert summary["to_settle"] == 2

    settle = tmp_path / "T01_settle.xlsx"
    sheet = load_workbook(settle)["Settle"]
    rows = [[c.value for c in row] for row in sheet.iter_rows(min_row=5, max_col=5)]
    assert [r[1] for r in rows] == ["Corner kick", "Goal", "Foul", "Throw-in", "Throw-in"]
    assert [r[3] for r in rows] == ["yes", None, "yes", None, None]   # goal: teams differ
    assert rows[0][0] == "03:04"

    with pytest.raises(SystemExit):           # not settled yet
        sts.load_truth(settle)
    book = load_workbook(settle)
    sheet = book["Settle"]
    sheet["C6"], sheet["D6"] = "red", "yes"
    sheet["D8"], sheet["D9"] = "yes", "no"
    book.save(settle)
    match_id, truth = sts.load_truth(settle)
    assert match_id == "T01"
    assert [(e["type"], e["team"]) for e in truth] == [
        ("corner", "white"), ("goal", "red"), ("foul", "white"), ("throw_in", "red")]


def test_marking_page_csv(template, tmp_path):
    """The file data/test_matches/marker.html saves: BOM, Match ID / Marker /
    kit rows above the headings, m:ss times, quoted notes."""
    page = tmp_path / "t1_Anik.csv"
    page.write_bytes(("\ufeffMatch ID,t1\r\nMarker,Anik\r\nTeam 1 kit,white\r\n"
                      "Team 2 kit,red\r\n\r\n"
                      "Time (mm:ss),Event,Team (kit colour),Jersey no.,Sure?,Notes\r\n"
                      "3:03,Corner kick,white,,sure,\r\n"
                      "7:26,Goal,red,9,sure,\"header, \"\"far post\"\"\"\r\n"
                      "9:00,Foul,,,unsure,\r\n").encode("utf-8"))
    match_id, marker, events = sts.load_marks(page)
    assert (match_id, marker) == ("t1", "Anik")
    assert [(e["time"], e["type"], e["team"], e["sure"]) for e in events] == [
        (183, "corner", "white", True), (446, "goal", "red", True), (540, "foul", None, False)]
    assert events[1]["notes"] == 'header, "far post"'

    other = fill(template, tmp_path / "t1_Aryan.xlsx", "t1", "Aryan", [
        ("03:05", "Corner kick", "white", None, "sure", None),
        ("07:27", "Goal", "red", None, "sure", None),
    ])
    summary = sts.run_agree(page, other)                  # a .csv and an .xlsx mix
    assert summary["both"] == 2
    assert (tmp_path / "t1_settle.xlsx").exists()


def test_unknown_event_is_reported(template, tmp_path):
    bad = fill(template, tmp_path / "T02_Anik.xlsx", "T02", "Anik",
               [("01:00", "Offside", None, None, None, None)])
    with pytest.raises(SystemExit, match="unknown event"):
        sts.load_marks(bad)


def session(folder, events):
    folder.mkdir()
    lines = []
    for n, event in enumerate(events, start=1):
        if event.pop("_silent", False):
            continue
        said_at = event["time"] + event.pop("_late", 2.0)
        lines.append({"id": n, "time": event["time"], "said_at": said_at,
                      "delay": said_at - event["time"], "type": event["type"],
                      "source": event.get("source"), "team": None, "text": "...",
                      "audio": "/a.mp3", "voice_seconds": 1.0})
    (folder / "events.json").write_text(json.dumps(events), encoding="utf-8")
    (folder / "commentary.json").write_text(json.dumps(lines), encoding="utf-8")
    return folder


def test_system_scored_against_the_settled_list(template, tmp_path):
    truth_file = fill(template, tmp_path / "T01_Anik.xlsx", "T01", "Anik", [
        ("03:03", "Corner kick", "white", None, "sure", None),
        ("07:26", "Goal", "red", None, "sure", None),
        ("09:00", "Foul", "white", None, "sure", None),
        ("09:20", "Free kick", "red", None, "sure", None),
        ("12:00", "Throw-in", "red", None, "sure", None),
        ("15:00", "Shot", "white", None, "sure", None),
    ])
    folder = session(tmp_path / "live1", [
        {"time": 447.5, "type": "goal", "template_type": "goal_board",
         "team_colour": "red", "source": "scoreboard"},                    # right
        {"time": 470.0, "type": "goal", "team_colour": "red",
         "source": "operator"},                                            # button: left out
        {"time": 562.0, "type": "freekick", "template_type": "foul_restart",
         "source": "wait"},                                                # free kick 09:20
        {"time": 541.0, "type": "player_down", "team_colour": "red",
         "source": "picture"},                                             # foul, wrong team
        {"time": 725.0, "type": "throw_in", "template_type": "throw_in_restart",
         "source": "wait"},                                                # right
        {"time": 800.0, "type": "throw_in", "source": "wait"},             # wrong
        {"time": 1000.0, "type": "whistle_stop", "source": "sound"},       # general: wrong
        {"time": 300.0, "type": "pass", "source": "picture"},              # not checked
        {"time": 180.0, "type": "corner_kick", "source": "picture", "_silent": True},
    ])
    summary = sts.run_system(truth_file, folder)
    per = summary["per_event"]
    assert per["goal"]["right"] == 1 and per["goal"]["lines"] == 1
    assert per["freekick"]["right"] == 1
    assert per["foul"] == {"lines": 1, "real": 1, "right": 1, "precision": 1.0,
                           "recall": 1.0, "f1": 1.0}
    assert per["throw_in"]["precision"] == 0.5
    assert per["corner"]["lines"] == 0 and per["corner"]["recall"] == 0.0   # never said
    assert per["shot"]["recall"] == 0.0
    assert summary["all"] == {"lines": 5, "real": 6, "right": 4, "precision": 0.8,
                              "recall": 0.667, "f1": 0.727}
    assert summary["team"] == {"both_named": 2, "right": 1}
    assert summary["general_lines"] == {"lines": 1, "right": 0}
    assert summary["delay_seconds"]["median"] == pytest.approx(3.5, abs=1.0)
    assert (folder / "score_T01.json").exists() and (folder / "score_T01.xlsx").exists()

    assisted = sts.run_system(truth_file, folder, with_buttons=True)
    assert assisted["per_event"]["goal"]["lines"] == 1          # the button folded in
    assert assisted["folded_button_lines"] == 1
