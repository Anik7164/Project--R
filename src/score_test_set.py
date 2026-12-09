"""
The journal test set: how well two people agree on what happened in a
test match, and how well the frozen system finds it.

    python src/score_test_set.py agree T01_Anik.xlsx T01_Aryan.xlsx
    (or the .csv files the marking page saves: T01_Anik.csv ...)

        Pairs the two markers' lists (the same event within 3 s, 5 s for
        fouls and shots), prints how well they agree for each event and
        writes T01_settle.xlsx beside the first file: every event, with
        Keep = yes where both found it. Watch the other rows together and
        write yes or no under Keep.

    python src/score_test_set.py system T01_settle.xlsx outputs/live/<session>

        Scores a live session (events.json and commentary.json) against
        the settled list: precision, recall and F1 for each event, team
        accuracy, how late the lines came. Lines from the operator's
        buttons are left out; --with-buttons scores an assisted run.
        --offset S: the match file's second 0 was the session's second S.

The marking files come from make_marking_sheet.py. A single marker's
file (no Keep column) can be scored directly too, for a quick look.
"""

import argparse
import datetime
import json
import re
import statistics
from pathlib import Path

# (label in the sheet, key, how far apart two markers' times may be, s)
EVENTS = [
    ("Goal", "goal", 3.0),
    ("Shot", "shot", 5.0),
    ("Corner kick", "corner", 3.0),
    ("Free kick", "freekick", 3.0),
    ("Foul", "foul", 5.0),
    ("Penalty", "penalty", 3.0),
    ("Throw-in", "throw_in", 3.0),
    ("Goal kick", "goal_kick", 3.0),
    ("Yellow card", "yellow_card", 3.0),
    ("Red card", "red_card", 3.0),
    ("Kick-off", "kickoff", 3.0),
    ("Half time / full time", "half_end", 3.0),
    ("Shootout kick", "shootout_kick", 3.0),
]
LABEL = {key: label for label, key, _ in EVENTS}
TOLERANCE = {key: seconds for _, key, seconds in EVENTS}
# The kit colours the system names (appearance.BENGALI_COLOUR_NAMES).
COLOURS = ["red", "orange", "yellow", "green", "sky blue", "blue", "purple", "pink",
           "white", "grey", "black"]

# What each system line claims, and where the real event may be: from
# this many seconds before the moment the system gives to this many after.
SYSTEM_CLASS = {}
for _kinds, _claim in [
    (("goal", "goal_celebration", "goal_board", "header_goal", "own_goal", "penalty_goal",
      "goal_fixed", "goal_confirmed"),
     ("goal", -40.0, 10.0)),          # a scoreboard can change well after the goal
    (("missed_shot", "save", "woodwork", "volley"), ("shot", -8.0, 8.0)),
    (("big_chance", "attack"), ("shot", -8.0, 12.0)),
    (("corner_kick",), ("corner", -20.0, 6.0)),
    (("corner_awarded",), ("corner", -6.0, 60.0)),   # button: given now, taken later
    (("freekick", "freekick_restart", "foul_restart"), ("freekick", -30.0, 6.0)),
    (("freekick_awarded",), ("freekick", -6.0, 60.0)),
    (("foul", "player_down", "handball"), ("foul", -10.0, 10.0)),
    (("throw_in", "throw_in_restart"), ("throw_in", -10.0, 6.0)),
    (("goal_kick",), ("goal_kick", -15.0, 6.0)),
    (("yellow_card", "yellow_card_team"), ("yellow_card", -30.0, 10.0)),
    (("red_card", "red_card_team"), ("red_card", -30.0, 10.0)),
    (("penalty_kick", "penalty_miss"), ("penalty", -8.0, 8.0)),
    (("penalty", "penalty_awarded"), ("penalty", -10.0, 150.0)),
    (("shootout_kick",), ("shootout_kick", -6.0, 6.0)),
    (("kickoff", "second_half"), ("kickoff", -10.0, 10.0)),
    (("half_time", "full_time"), ("half_end", -10.0, 10.0)),
]:
    for _kind in _kinds:
        SYSTEM_CLASS[_kind] = _claim
# General lines: right when any of these real events is this close.
GENERAL = {
    "whistle_stop": ({"foul", "freekick", "yellow_card", "red_card", "goal", "corner",
                      "goal_kick", "throw_in", "half_end", "penalty", "shootout_kick"},
                     (-8.0, 8.0)),
    "shootout_start": ({"shootout_kick"}, (-10.0, 90.0)),
}
# Lines about open play: too many to mark by hand.
NOT_CHECKED = {"pass", "long_pass", "run_with_ball", "possession_spell", "tackle_won",
               "interception", "dribble", "through_pass", "cross", "counter_attack",
               "tackle", "filler", "match_intro", "replay", "replay_goal", "undo_goal",
               "pause", "resume", "assist", "substitution", "injury", "stoppage_time",
               "wall_block", "offside", "gk_clearance", "crowd_roar"}
# Two button presses for one thing (the Goal button after the scoreboard
# changed): the later one is folded into the first within this many s.
FOLD_SECONDS = {"goal": 90.0}
FOLD_DEFAULT = 20.0


# ----------------------------------------------------------------------
# Reading the sheets
# ----------------------------------------------------------------------

def _norm(text):
    return re.sub(r"[^a-z]", "", str(text or "").lower())


_ALIASES = {_norm(label): key for label, key, _ in EVENTS}
_ALIASES.update({_norm(key): key for _, key, _ in EVENTS})
_ALIASES.update({"halftime": "half_end", "fulltime": "half_end", "yellow": "yellow_card",
                 "red": "red_card", "penaltykick": "penalty", "shootout": "shootout_kick",
                 "throwin": "throw_in", "corner": "corner"})


def event_key(text):
    """'Corner kick', 'corner', 'Throw-in' ... -> the key, or None."""
    return _ALIASES.get(_norm(text))


def parse_time(value):
    """Seconds from a cell: '12:05' (mm:ss), '75:30', '1:15:30', or a time
    Excel made of a typed 12:05 in a cell not kept as text (read as mm:ss)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    if isinstance(value, datetime.datetime):
        value = value.time()
    if isinstance(value, datetime.time):
        if value.second == 0 and value.microsecond == 0:
            return float(value.hour * 60 + value.minute)
        return float(value.hour * 3600 + value.minute * 60 + value.second)
    if isinstance(value, datetime.timedelta):
        hours, rest = divmod(int(value.total_seconds()), 3600)
        minutes, seconds = divmod(rest, 60)
        if seconds == 0:
            return float(hours * 60 + minutes)
        return value.total_seconds()
    text = str(value).strip()
    found = re.fullmatch(r"(\d+):(\d{1,2})(?::(\d{1,2}))?(\.\d+)?", text)
    if not found:
        raise ValueError(f"time {text!r}: write it as mm:ss, e.g. 07:26 or 75:30")
    first, second, third, fraction = found.groups()
    seconds = (int(first) * 3600 + int(second) * 60 + int(third)) if third is not None \
        else int(first) * 60 + int(second)
    return seconds + float(fraction or 0)


def clock(seconds):
    minutes, rest = divmod(int(round(seconds)), 60)
    return f"{minutes:02d}:{rest:02d}"


def _team(value):
    text = re.sub(r"\s+", " ", str(value or "").strip().lower())
    return None if text in ("", "none", "-", "?", "unknown") else text


def same_team(a, b):
    """'sky blue' and 'blue' count as the same kit; blanks are not compared."""
    a, b = _team(a), _team(b)
    return a == b or (a is not None and b is not None and (a in b or b in a))


def _open(path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise SystemExit("Reading .xlsx needs openpyxl: pip install openpyxl")
    return load_workbook(path, data_only=True)


HEADS = {"time": "time", "event": "event", "team": "team", "jersey": "jersey",
         "sure": "sure", "notes": "notes", "keep": "keep"}


def load_marks(path):
    """(match id, marker, events) from a marking or settling file. Each
    event: time (s), type, team, sure, jersey, notes, keep, row."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        # From the marking page (data/test_matches/marker.html): the same
        # columns, with "Match ID" and "Marker" rows above the headings.
        import csv
        with path.open(newline="", encoding="utf-8-sig") as file:
            rows = [tuple(c if c != "" else None for c in row) for row in csv.reader(file)]
    else:
        book = _open(path)
        sheet = None
        for name in ("Events", "Settle"):
            if name in book.sheetnames:
                sheet = book[name]
                break
        sheet = sheet or book.active
        rows = list(sheet.iter_rows(values_only=True))
    header, columns, info = None, {}, {}
    for n, row in enumerate(rows[:15]):
        names = [_norm(c) for c in row]
        if any(x.startswith("time") for x in names) and "event" in names:
            header = n
            for i, x in enumerate(names):
                for prefix, key in HEADS.items():
                    if x.startswith(prefix) and key not in columns:
                        columns[key] = i
            break
        for i, x in enumerate(names[:-1]):
            if x in ("matchid", "marker", "markers") and row[i + 1] not in (None, ""):
                info[x] = str(row[i + 1]).strip()
    if header is None:
        raise SystemExit(f"{path.name}: no row with 'Time' and 'Event' headings")
    stem = path.stem.split("_")
    match_id = info.get("matchid") or stem[0]
    marker = info.get("marker") or info.get("markers") or ("_".join(stem[1:]) or path.stem)

    def cell(row, key):
        i = columns.get(key)
        return row[i] if i is not None and i < len(row) else None

    events, problems = [], []
    for n, row in enumerate(rows[header + 1:], start=header + 2):
        time_value, event_value = cell(row, "time"), cell(row, "event")
        if time_value in (None, "") and event_value in (None, ""):
            continue
        kind = event_key(event_value)
        if kind is None:
            problems.append(f"row {n}: unknown event {event_value!r}")
            continue
        try:
            seconds = parse_time(time_value)
        except ValueError as error:
            problems.append(f"row {n}: {error}")
            continue
        if seconds is None:
            problems.append(f"row {n}: no time")
            continue
        keep = cell(row, "keep")
        events.append({
            "time": seconds, "type": kind, "team": _team(cell(row, "team")),
            "sure": _norm(cell(row, "sure")) != "unsure",
            "jersey": cell(row, "jersey"), "notes": cell(row, "notes"),
            "keep": None if "keep" not in columns else _norm(keep),
            "row": n,
        })
    if problems:
        raise SystemExit(f"{path.name}:\n  " + "\n  ".join(problems))
    events.sort(key=lambda e: e["time"])
    return match_id, marker, events


def load_truth(path):
    """The settled list: rows with Keep = yes (every row of a file
    without a Keep column)."""
    match_id, _, events = load_marks(path)
    if all(e["keep"] is None for e in events):
        return match_id, events
    open_rows = [e["row"] for e in events if e["keep"] not in ("yes", "y", "no", "n")]
    if open_rows:
        raise SystemExit(f"{Path(path).name}: write yes or no under Keep in rows "
                         + ", ".join(map(str, open_rows[:30]))
                         + (" ..." if len(open_rows) > 30 else ""))
    return match_id, [e for e in events if e["keep"] in ("yes", "y")]


# ----------------------------------------------------------------------
# Two markers
# ----------------------------------------------------------------------

def pair(first, second):
    """One-to-one pairs of the same event within its tolerance, closest
    first. Returns (pairs as (i, j)), unpaired i, unpaired j."""
    candidates = sorted(
        (abs(a["time"] - b["time"]), i, j)
        for i, a in enumerate(first) for j, b in enumerate(second)
        if a["type"] == b["type"] and abs(a["time"] - b["time"]) <= TOLERANCE[a["type"]])
    used_i, used_j, pairs = set(), set(), []
    for _, i, j in candidates:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j))
    pairs.sort()
    return (pairs, [i for i in range(len(first)) if i not in used_i],
            [j for j in range(len(second)) if j not in used_j])


def agreement(first, second):
    pairs, only_first, only_second = pair(first, second)
    per_event = {}
    for _, key, _ in EVENTS:
        a = sum(e["type"] == key for e in first)
        b = sum(e["type"] == key for e in second)
        both = sum(first[i]["type"] == key for i, _ in pairs)
        if a or b:
            per_event[key] = {"first": a, "second": b, "both": both,
                              "agreement": round(2 * both / (a + b), 3)}
    named = [(first[i], second[j]) for i, j in pairs if first[i]["team"] and second[j]["team"]]
    gaps = [abs(first[i]["time"] - second[j]["time"]) for i, j in pairs]
    total = len(first) + len(second)
    return {
        "first": len(first), "second": len(second), "both": len(pairs),
        "agreement": round(2 * len(pairs) / total, 3) if total else None,
        "per_event": per_event,
        "team": {"both_named": len(named),
                 "same": sum(same_team(a["team"], b["team"]) for a, b in named)},
        "median_time_gap_seconds": round(statistics.median(gaps), 1) if gaps else None,
        "pairs": pairs, "only_first": only_first, "only_second": only_second,
    }


def _style_header(sheet, row, count):
    from openpyxl.styles import Font, PatternFill
    for column in range(1, count + 1):
        cell = sheet.cell(row=row, column=column)
        cell.font = Font(name="Arial", bold=True)
        cell.fill = PatternFill("solid", fgColor="D9D9D9")


def write_settle(path, match_id, names, first, second, result):
    """Every event of both markers, one row each, for settling together."""
    from openpyxl import Workbook
    from openpyxl.styles import Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    rows = []
    for i, j in result["pairs"]:
        a, b = first[i], second[j]
        teams_clash = a["team"] and b["team"] and not same_team(a["team"], b["team"])
        rows.append({"time": (a["time"] + b["time"]) / 2, "type": a["type"],
                     "team": None if teams_clash else (a["team"] or b["team"]),
                     "keep": None if teams_clash else "yes",
                     "found": "both" + (" (teams differ)" if teams_clash else ""),
                     "a": a, "b": b})
    for i in result["only_first"]:
        rows.append({"time": first[i]["time"], "type": first[i]["type"],
                     "team": first[i]["team"], "keep": None, "found": names[0],
                     "a": first[i], "b": None})
    for j in result["only_second"]:
        rows.append({"time": second[j]["time"], "type": second[j]["type"],
                     "team": second[j]["team"], "keep": None, "found": names[1],
                     "a": None, "b": second[j]})
    rows.sort(key=lambda r: r["time"])

    book = Workbook()
    sheet = book.active
    sheet.title = "Settle"
    plain, bold = Font(name="Arial"), Font(name="Arial", bold=True)
    to_fill = PatternFill("solid", fgColor="FFF2CC")
    sheet["A1"], sheet["B1"] = "Match ID", match_id
    sheet["A2"], sheet["B2"] = "Markers", f"{names[0]} and {names[1]}"
    sheet["D1"] = ("Rows found by both already say yes. Watch every yellow row together, "
                   "then write yes or no under Keep; fix Time or Team if needed.")
    for ref in ("A1", "A2"):
        sheet[ref].font = bold
    heads = ["Time (mm:ss)", "Event", "Team (kit colour)", "Keep?", "Found by",
             f"Time {names[0]}", f"Time {names[1]}", f"Team {names[0]}", f"Team {names[1]}",
             f"Sure {names[0]}", f"Sure {names[1]}", f"Notes {names[0]}", f"Notes {names[1]}"]
    for column, head in enumerate(heads, start=1):
        sheet.cell(row=4, column=column, value=head)
    _style_header(sheet, 4, len(heads))
    for n, row in enumerate(rows, start=5):
        a, b = row["a"] or {}, row["b"] or {}
        values = [clock(row["time"]), LABEL[row["type"]], row["team"], row["keep"], row["found"],
                  clock(a["time"]) if a else None, clock(b["time"]) if b else None,
                  a.get("team"), b.get("team"),
                  ("sure" if a.get("sure") else "unsure") if a else None,
                  ("sure" if b.get("sure") else "unsure") if b else None,
                  a.get("notes"), b.get("notes")]
        for column, value in enumerate(values, start=1):
            cell = sheet.cell(row=n, column=column, value=value)
            cell.font = plain
        sheet.cell(row=n, column=1).number_format = "@"
        if row["keep"] is None:
            sheet.cell(row=n, column=4).fill = to_fill
    last = max(5, 4 + len(rows))
    keep = DataValidation(type="list", formula1='"yes,no"', allow_blank=True)
    kinds = DataValidation(type="list", formula1='"' + ",".join(LABEL.values()) + '"')
    colours = DataValidation(type="list", formula1='"' + ",".join(COLOURS + ["none"]) + '"',
                             allow_blank=True)
    for validation, column in ((keep, "D"), (kinds, "B"), (colours, "C")):
        sheet.add_data_validation(validation)
        validation.add(f"{column}5:{column}{last}")
    widths = [13, 22, 17, 8, 20, 11, 11, 12, 12, 10, 10, 30, 30]
    for column, width in enumerate(widths, start=1):
        sheet.column_dimensions[chr(64 + column)].width = width
    sheet.freeze_panes = "A5"
    book.save(path)


def run_agree(first_path, second_path, output=None):
    match_a, name_a, first = load_marks(first_path)
    match_b, name_b, second = load_marks(second_path)
    if match_a != match_b:
        print(f"Note: match IDs differ ({match_a} / {match_b}); using {match_a}")
    if name_a == name_b:
        name_a, name_b = f"{name_a} 1", f"{name_b} 2"
    result = agreement(first, second)
    print(f"Match {match_a}: {name_a} marked {len(first)}, {name_b} marked {len(second)}, "
          f"both {result['both']}")
    print(f"\n{'Event':<22} {name_a[:10]:>10} {name_b[:10]:>10} {'both':>6} {'agree':>7}")
    for key, row in result["per_event"].items():
        print(f"{LABEL[key]:<22} {row['first']:>10} {row['second']:>10} {row['both']:>6} "
              f"{100 * row['agreement']:>6.0f}%")
    if result["agreement"] is not None:
        print(f"{'All events':<22} {len(first):>10} {len(second):>10} {result['both']:>6} "
              f"{100 * result['agreement']:>6.0f}%")
    team = result["team"]
    if team["both_named"]:
        print(f"\nSame team on {team['same']} of {team['both_named']} paired events "
              f"({100 * team['same'] / team['both_named']:.0f}%)")
    if result["median_time_gap_seconds"] is not None:
        print(f"Median gap between the two times: {result['median_time_gap_seconds']} s")
    first_path = Path(first_path)
    output = Path(output) if output else first_path.with_name(f"{match_a}_settle.xlsx")
    write_settle(output, match_a, (name_a, name_b), first, second, result)
    summary = {k: v for k, v in result.items() if k not in ("pairs", "only_first", "only_second")}
    summary.update(match=match_a, markers=[name_a, name_b],
                   to_settle=len(result["only_first"]) + len(result["only_second"]))
    output.with_name(f"{match_a}_agreement.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nTo settle together: {summary['to_settle']} rows -> {output}")
    return summary


# ----------------------------------------------------------------------
# The system against the settled list
# ----------------------------------------------------------------------

def load_session(folder):
    """The lines of a live session, each with its event's fields (type,
    template_type, team_colour, source) and when it was said and voiced."""
    folder = Path(folder)
    events_path, lines_path = folder / "events.json", folder / "commentary.json"
    if not events_path.exists():
        raise SystemExit(f"No events.json in {folder}")
    events = json.loads(events_path.read_text(encoding="utf-8"))
    if not lines_path.exists():
        return [dict(e, said=None, said_at=None, voiced_at=None) for e in events]
    waiting = {}
    for line in json.loads(lines_path.read_text(encoding="utf-8")):
        waiting.setdefault((round(float(line["time"]), 2), line["type"]), []).append(line)
    out = []
    for event in events:
        options = waiting.get((round(float(event["time"]), 2), event["type"]))
        if not options:
            continue                      # found but nothing was said
        line = options.pop(0)
        voiced = None
        if line.get("audio") and line.get("voice_seconds") is not None:
            voiced = line["said_at"] + line["voice_seconds"]
        out.append(dict(event, said=line.get("text"), said_at=line.get("said_at"),
                        voiced_at=voiced))
    return out


def claim(event):
    kind = event.get("template_type") or event["type"]
    if kind in SYSTEM_CLASS or kind in GENERAL:
        return kind
    return event["type"]


def score_session(truth, lines, with_buttons=False, offset=0.0):
    """Precision, recall and F1 per event, one real event per line."""
    kept, folded, skipped, unknown = [], [], [], {}
    for line in sorted(lines, key=lambda e: e["time"]):
        line = dict(line, time=float(line["time"]) - offset)
        kind = claim(line)
        if line.get("source") == "operator" and not with_buttons:
            skipped.append(line)
            continue
        if kind in NOT_CHECKED or kind not in SYSTEM_CLASS and kind not in GENERAL:
            if kind not in NOT_CHECKED:
                unknown[kind] = unknown.get(kind, 0) + 1
            skipped.append(line)
            continue
        if kind in SYSTEM_CLASS:
            cls = SYSTEM_CLASS[kind][0]
            if line.get("source") == "operator" and any(
                    SYSTEM_CLASS.get(claim(k), (None,))[0] == cls
                    and 0 <= line["time"] - k["time"] <= FOLD_SECONDS.get(cls, FOLD_DEFAULT)
                    for k in kept):
                folded.append(line)
                continue
        kept.append(line)

    classed = [(n, line) for n, line in enumerate(kept) if claim(line) in SYSTEM_CLASS]
    candidates = []
    for n, line in classed:
        cls, before, after = SYSTEM_CLASS[claim(line)]
        for t, real in enumerate(truth):
            gap = real["time"] - line["time"]
            if real["type"] == cls and before <= gap <= after:
                candidates.append((abs(gap), n, t))
    matched, used_lines, used_truth = {}, set(), set()
    for _, n, t in sorted(candidates):
        if n not in used_lines and t not in used_truth:
            used_lines.add(n)
            used_truth.add(t)
            matched[n] = t

    verdicts = []
    for n, line in enumerate(kept):
        kind = claim(line)
        if kind in GENERAL:
            allowed, (before, after) = GENERAL[kind]
            near = [r for r in truth if r["type"] in allowed
                    and before <= r["time"] - line["time"] <= after]
            verdicts.append((line, "right" if near else "wrong", near[0] if near else None))
        elif n in matched:
            verdicts.append((line, "right", truth[matched[n]]))
        else:
            verdicts.append((line, "wrong", None))

    per_event = {}
    for _, key, _ in EVENTS:
        found = sum(SYSTEM_CLASS[claim(line)][0] == key for _, line in classed)
        real = sum(r["type"] == key for r in truth)
        right = sum(truth[t]["type"] == key for t in matched.values())
        if not found and not real:
            continue
        precision = right / found if found else None
        recall = right / real if real else None
        f1 = (2 * right / (found + real)) if found + real else None
        per_event[key] = {"lines": found, "real": real, "right": right,
                          "precision": _round(precision), "recall": _round(recall),
                          "f1": _round(f1)}
    found_all = len(classed)
    real_all = len(truth)
    right_all = len(matched)
    named = [(kept[n], truth[t]) for n, t in matched.items()
             if kept[n].get("team_colour") and truth[t]["team"]]
    said = [kept[n]["said_at"] - offset - truth[t]["time"] for n, t in matched.items()
            if kept[n].get("said_at") is not None]
    voiced = [kept[n]["voiced_at"] - offset - truth[t]["time"] for n, t in matched.items()
              if kept[n].get("voiced_at") is not None]
    general = [v for line, v, _ in verdicts if claim(line) in GENERAL]
    return {
        "per_event": per_event,
        "all": {"lines": found_all, "real": real_all, "right": right_all,
                "precision": _round(right_all / found_all if found_all else None),
                "recall": _round(right_all / real_all if real_all else None),
                "f1": _round(2 * right_all / (found_all + real_all)
                             if found_all + real_all else None)},
        "general_lines": {"lines": len(general), "right": general.count("right")},
        "team": {"both_named": len(named),
                 "right": sum(same_team(a.get("team_colour"), b["team"]) for a, b in named)},
        "delay_seconds": _spread(said),
        "voice_delay_seconds": _spread(voiced),
        "spoken_share_of_right": _round(len(voiced) / right_all if right_all else None),
        "buttons": "scored" if with_buttons else "left out",
        "folded_button_lines": len(folded),
        "not_checked_lines": len(skipped),
        "unknown_types": unknown,
        "verdicts": verdicts,
    }


def _round(value):
    return None if value is None else round(value, 3)


def _spread(values):
    if not values:
        return None
    values = sorted(values)
    return {"median": round(statistics.median(values), 1),
            "p90": round(values[min(len(values) - 1, int(0.9 * len(values)))], 1),
            "n": len(values)}


def write_lines(path, result, truth):
    from openpyxl import Workbook
    from openpyxl.styles import Font
    book = Workbook()
    sheet = book.active
    sheet.title = "Summary"
    heads = ["Event", "Lines", "Real", "Right", "Precision", "Recall", "F1"]
    sheet.append(heads)
    rows = list(result["per_event"].items()) + [("all", result["all"])]
    for key, row in rows:
        sheet.append([LABEL.get(key, "All events"), row["lines"], row["real"], row["right"],
                      row["precision"], row["recall"], row["f1"]])
    for row in sheet.iter_rows(min_row=2, min_col=5, max_col=7):
        for cell in row:
            cell.number_format = "0%"
    _style_header(sheet, 1, len(heads))
    lines = book.create_sheet("Lines")
    lines.append(["Time (mm:ss)", "Line type", "Claims", "Verdict", "Real event",
                  "Real time", "Team said", "Real team", "Said after (s)", "Text"])
    for line, verdict, real in result["verdicts"]:
        kind = claim(line)
        claims = SYSTEM_CLASS.get(kind, (None,))[0] or "general"
        lines.append([clock(line["time"]), kind, LABEL.get(claims, claims), verdict,
                      LABEL[real["type"]] if real else None,
                      clock(real["time"]) if real else None, line.get("team_colour"),
                      real["team"] if real else None,
                      round(line["said_at"] - line["time"], 1)
                      if line.get("said_at") is not None else None,
                      line.get("said")])
    _style_header(lines, 1, 10)
    missed = book.create_sheet("Missed")
    missed.append(["Time (mm:ss)", "Event", "Team"])
    found = {id(real) for _, verdict, real in result["verdicts"]
             if real is not None and verdict == "right"}
    for real in truth:
        if id(real) not in found:
            missed.append([clock(real["time"]), LABEL[real["type"]], real["team"]])
    _style_header(missed, 1, 3)
    for ws in book.worksheets:
        for row in ws.iter_rows():
            for cell in row:
                cell.font = Font(name="Arial", bold=cell.row == 1)
        for column, width in zip("ABCDEFGHIJ", (13, 18, 14, 9, 14, 10, 11, 11, 13, 60)):
            ws.column_dimensions[column].width = width
    book.save(path)


def run_system(truth_path, session, with_buttons=False, offset=0.0):
    match_id, truth = load_truth(truth_path)
    lines = load_session(session)
    result = score_session(truth, lines, with_buttons=with_buttons, offset=offset)
    print(f"Match {match_id}: {len(truth)} real events, session {Path(session).name} "
          f"(buttons {result['buttons']})")
    print(f"\n{'Event':<22} {'lines':>6} {'real':>6} {'right':>6} {'prec.':>6} "
          f"{'recall':>7} {'F1':>6}")

    def pct(value):
        return "-" if value is None else f"{100 * value:.0f}%"

    for key, row in list(result["per_event"].items()) + [("all", result["all"])]:
        print(f"{LABEL.get(key, 'All events'):<22} {row['lines']:>6} {row['real']:>6} "
              f"{row['right']:>6} {pct(row['precision']):>6} {pct(row['recall']):>7} "
              f"{pct(row['f1']):>6}")
    general = result["general_lines"]
    if general["lines"]:
        print(f"\nGeneral lines (whistle, shootout start): {general['right']} of "
              f"{general['lines']} right")
    team = result["team"]
    if team["both_named"]:
        print(f"Team right on {team['right']} of {team['both_named']} found events "
              f"that name one ({100 * team['right'] / team['both_named']:.0f}%)")
    for name, key in (("Line shown", "delay_seconds"), ("Line spoken", "voice_delay_seconds")):
        spread = result[key]
        if spread:
            print(f"{name} after the real event: median {spread['median']} s, "
                  f"90% within {spread['p90']} s (n={spread['n']})")
    if result["unknown_types"]:
        print("Line types not scored (unknown):", result["unknown_types"])
    session = Path(session)
    stem = f"score_{match_id}" + ("_buttons" if with_buttons else "")
    summary = {k: v for k, v in result.items() if k != "verdicts"}
    summary.update(match=match_id, session=session.name, truth=str(truth_path), offset=offset)
    (session / f"{stem}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_lines(session / f"{stem}.xlsx", result, truth)
    print(f"\nScore: {session / (stem + '.json')} and {stem}.xlsx (every line, every miss)")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    agree = commands.add_parser("agree", help="compare two markers' files")
    agree.add_argument("first", type=Path)
    agree.add_argument("second", type=Path)
    agree.add_argument("--out", type=Path, help="settling file (default <match>_settle.xlsx)")
    system = commands.add_parser("system", help="score a live session")
    system.add_argument("truth", type=Path, help="settled file (or one marker's file)")
    system.add_argument("session", type=Path, help="outputs/live/<session> folder")
    system.add_argument("--with-buttons", action="store_true",
                        help="score the operator's button lines too (assisted run)")
    system.add_argument("--offset", type=float, default=0.0,
                        help="session second at which the match file started")
    args = parser.parse_args()
    if args.command == "agree":
        run_agree(args.first, args.second, args.out)
    else:
        run_system(args.truth, args.session, args.with_buttons, args.offset)


if __name__ == "__main__":
    main()
