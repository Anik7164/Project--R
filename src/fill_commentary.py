"""
Continuous commentary: fill the silences between the real event lines.

The event lines (goal, whistle, crowd, tackle, ...) are left as they are.
Where nothing is said for more than MAX_SILENCE seconds, a short line is
added every EVERY seconds about what is going on at that moment: which
team has the ball (from the ball and player tracks), the ball changing
hands, or, when the ball is not seen, a neutral line about the game.
In a penalty shootout (match_events.py finds it) the filler is about the
shootout instead, and after its last kick nothing more is added.

Run it after player_identity.py and before speak_commentary.py:

    python src/player_identity.py --video data/videos/match4.mp4
    python src/fill_commentary.py --video data/videos/match4.mp4 [--kickoff 1:22] [--pause 7:13-7:25]
    python src/speak_commentary.py --video data/videos/match4.mp4 --voice edge

It rewrites <name>_commentary.json. The event-only version is kept as
<name>_commentary_events.json and read again on a re-run, until
player_identity.py writes a new commentary file.
"""

import project_cache  # noqa: F401  keeps downloads/caches in <project>/.cache
import argparse
import csv
import json
import random
from pathlib import Path

import cv2

from match_events import TRACKING_DIR, _clock, _clock_range, _silent, find_touches, load_match
from penalty_kicks import SHOOTOUT_AFTER_SECONDS
from play_events import reliable

EVERY = 5.0
MAX_SILENCE = 8.0
LOOK_BACK = 5.0          # seconds of play a filler line describes
KEEP_SHARE = 0.65        # share of the ball time for "team X has the ball"
SPEECH_GAP = 3.0         # leave room after a line before the next one
SHOOTOUT_EVERY = 15.0    # a shootout is mostly waiting: fewer filler lines

# Pools are large and pick() skips every line said lately (RECENT_LINES),
# so a long quiet spell does not repeat the same few sentences.
KEEPING = [
    "বল এখন {team} জার্সির দলের দখলে।",
    "{team} জার্সির দলের পায়ে বল।",
    "পাস দিয়ে খেলা গড়ছে {team} জার্সির দল।",
    "ধীরে ধীরে সামনে এগোচ্ছে {team} জার্সির দল।",
    "{team} জার্সির দল বল ঘুরিয়ে সুযোগ খুঁজছে।",
    "বল নিজেদের পায়ে রেখেছে {team} জার্সির দল।",
    "{team} জার্সির দলের খেলোয়াড়রা বল নিয়ে এগোচ্ছেন।",
    "আক্রমণ গড়ার চেষ্টা করছে {team} জার্সির দল।",
    "বলের নিয়ন্ত্রণ এখন {team} জার্সির দলের হাতে।",
    "খেলার গতি নিয়ন্ত্রণ করছে {team} জার্সির দল।",
]
CHANGE = [
    "বলের দখল বদলাল, এবার {team} জার্সির দলের পালা।",
    "বল কেড়ে নিল {team} জার্সির দল!",
    "এবার বল {team} জার্সির দলের কাছে।",
    "{team} জার্সির দল বল ফিরিয়ে নিল।",
    "পাল্টা আক্রমণের সুযোগ {team} জার্সির দলের সামনে।",
    "বল হারাল প্রতিপক্ষ, এখন আক্রমণে {team} জার্সির দল।",
]
NEUTRAL = [
    "চলছে বলের লড়াই।",
    "দুই দলই সুযোগ খুঁজছে।",
    "কেউ কাউকে এক ইঞ্চি জায়গা ছাড়ছে না।",
    "ম্যাচ জমে উঠেছে, দর্শকরা তাকিয়ে আছেন মাঠের দিকে।",
    "দুই দলের লড়াই চলছে সমানে সমানে।",
    "খেলা চলছে, গোলের অপেক্ষায় দর্শকরা।",
    "মাঝমাঠে চলছে বল দখলের লড়াই।",
    "আক্রমণে ওঠার পথ খুঁজছে দুই দল।",
    "গতিময় খেলা, এক প্রান্ত থেকে আরেক প্রান্তে ছুটছে বল।",
    "রক্ষণভাগ বেশ সতর্ক, ফাঁকা জায়গা মিলছে না।",
    "খেলোয়াড়দের দৌড়ঝাঁপে জমজমাট মাঠ।",
    "মাঠের চারপাশে দর্শকদের উপচে পড়া ভিড়।",
    "গ্যালারি থেকে ভেসে আসছে সমর্থকদের চিৎকার।",
    "ধৈর্য ধরে সুযোগের অপেক্ষায় দুই দলই।",
    "পাস দিয়ে ফাঁক খোঁজার চেষ্টা চলছে।",
    "দুই দলের খেলোয়াড়রাই আজ বেশ উজ্জীবিত।",
    "একটি গোলই বদলে দিতে পারে ম্যাচের চেহারা।",
    "খেলায় এখনও কোনো দলের একক আধিপত্য নেই।",
    "মাঠে চলছে শারীরিক লড়াই, কেউ ছাড় দিচ্ছেন না।",
    "প্রতিটি বলের জন্য লড়ছেন খেলোয়াড়রা।",
]
# After a goal: the celebration and the walk back to the centre spot,
# not "the fight for the ball" (AFTER_GOAL_SECONDS).
AFTER_GOAL = [
    "গোলের রেশ এখনও কাটেনি মাঠে।",
    "উল্লাসে মাতোয়ারা গ্যালারি।",
    "গোলের পর আবার মাঝমাঠ থেকে খেলা শুরুর অপেক্ষা।",
    "স্কোরলাইন বদলে গেছে, ম্যাচ এখন আরও জমে উঠবে।",
    "এই গোল ম্যাচের মোড় ঘুরিয়ে দিতে পারে।",
    "উদযাপন শেষে নিজেদের অর্ধে ফিরছেন খেলোয়াড়রা।",
]
AFTER_GOAL_TEAM = [
    "উদযাপনে মেতেছে {team} জার্সির দল।",
    "{team} জার্সির দলের সমর্থকদের মুখে হাসি।",
    "গোলের আনন্দে ভাসছে {team} জার্সির দল।",
]
# The camera shows the crowd, not the pitch (a broadcast cuts to the stands
# after a goal or a big chance).
CROWD = [
    "ক্যামেরা এখন গ্যালারির দিকে, দর্শকদের উচ্ছ্বাস চোখে পড়ার মতো।",
    "মাঠের চারপাশে হাজারো দর্শকের ভিড়।",
    "গ্যালারিতে সমর্থকদের উন্মাদনা।",
    "দর্শকদের চোখেমুখে উত্তেজনার ছাপ।",
    "দর্শকরা দারুণ উপভোগ করছেন আজকের খেলা।",
]
SHOOTOUT = [
    "টাইব্রেকারের টানটান উত্তেজনা!",
    "নিঃশ্বাস বন্ধ করে তাকিয়ে আছেন দর্শকরা।",
    "চাপের মুহূর্ত, চলছে স্নায়ুর লড়াই।",
    "পেনাল্টি শুটআউটেই ঠিক হবে এই ম্যাচের ভাগ্য।",
    "গোলরক্ষক আর শট নেওয়া খেলোয়াড়ের লড়াই, সবার চোখ স্পটের দিকে।",
    "পরের শটের জন্য প্রস্তুত হচ্ছেন খেলোয়াড়।",
    "গোলরক্ষকের সামনে কঠিন পরীক্ষা।",
    "প্রতিটি শটে বদলে যাচ্ছে ম্যাচের সমীকরণ।",
    "স্পটের দিকে এগিয়ে যাচ্ছেন পরের শুটার।",
    "টাইব্রেকারে এক ভুলেই হাতছাড়া হতে পারে ম্যাচ।",
]
RECENT_LINES = 12        # a filler line is not said again within this many lines
AFTER_GOAL_SECONDS = 45.0


GOAL_TYPES = {"goal", "header_goal", "own_goal"}


def last_goal(goals, at):
    """The goal line said in the AFTER_GOAL_SECONDS before at, or None."""
    recent = [g for g in goals if 0 <= at - g["time"] <= AFTER_GOAL_SECONDS]
    return recent[-1] if recent else None


def after_goal_line(team, colours, recent, rng):
    """A line for the minute after a goal; colours: team -> colour name."""
    if team and colours.get(team):
        options = [o.format(team=colours[team]) for o in AFTER_GOAL_TEAM] + AFTER_GOAL
    else:
        options = AFTER_GOAL
    return pick(options, recent, rng)


def shootout_span(lines):
    """(first, last) second of the shootout lines, or None."""
    times = [l["time"] for l in lines if l.get("type") in ("shootout_start", "shootout_kick")]
    return (min(times), max(times)) if times else None


def filler_kind(at, shootout):
    """"shootout", "play", or None (say nothing: the shootout is over)."""
    if shootout and shootout[0] <= at <= shootout[1]:
        return "shootout"
    if shootout and shootout[1] < at <= shootout[1] + SHOOTOUT_AFTER_SECONDS:
        return None
    return "play"


def bengali_colours(teams_csv):
    colours = {}
    if teams_csv.exists():
        with teams_csv.open(newline="", encoding="utf-8-sig") as file:
            for row in csv.DictReader(file):
                if row["team"] and row["role"] == "player" and row.get("team_colour_bn"):
                    colours.setdefault(row["team"], row["team_colour_bn"])
    return colours


def ball_team(touches, fps, at):
    """(team that had the ball in the LOOK_BACK seconds before at, team
    before that) or (None, None)."""
    start, end = (at - LOOK_BACK) * fps, at * fps
    time_by_team, order = {}, []
    for t in touches:
        overlap = min(t.end, end) - max(t.start, start) + 1
        if overlap > 0 and t.team:
            time_by_team[t.team] = time_by_team.get(t.team, 0) + overlap
            order.append(t.team)
    if not time_by_team:
        return None, None
    team = max(time_by_team, key=time_by_team.get)
    if time_by_team[team] < KEEP_SHARE * sum(time_by_team.values()):
        return None, None
    earlier = [t.team for t in touches if t.end < start and t.team]
    return team, (earlier[-1] if earlier else None)


def pick(options, recent, rng, **slots):
    """A line from options that was not said lately, with its {slots}
    filled in. recent: the lines said so far (newest last), or only the
    last one (a string)."""
    if slots:
        options = [o.format(**slots) for o in options]
    if recent is None:
        recent = []
    elif isinstance(recent, str):
        recent = [recent]
    recent = list(recent)[-RECENT_LINES:]
    choices = [o for o in options if o not in recent]
    if not choices:
        # Every line was said lately: the one said longest ago.
        said = {text: i for i, text in enumerate(recent)}
        oldest = min(said.get(o, -1) for o in options)
        choices = [o for o in options if said.get(o, -1) == oldest]
    return rng.choice(choices)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--every", type=float, default=EVERY,
                        help="seconds between filler lines (default 5)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="no filler before this second (intro)")
    parser.add_argument("--kickoff", type=_clock, default=0.0, metavar="M:SS",
                        help="no filler before this time (walkout, line-up); "
                             "give the same as to match_events.py")
    parser.add_argument("--pause", type=_clock_range, action="append", default=[],
                        metavar="M:SS-M:SS",
                        help="no filler in this stretch (half-time); can be "
                             "given more than once")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    name = args.video.stem
    rng = random.Random(args.seed)

    events_only = TRACKING_DIR / f"{name}_commentary_events.json"
    output = TRACKING_DIR / f"{name}_commentary.json"
    # A commentary file with no filler lines in it is a fresh one from
    # player_identity.py: it replaces the event-only copy kept from before.
    if output.exists() and (not events_only.exists() or not any(
            l.get("type") == "filler" for l in json.loads(output.read_text(encoding="utf-8")))):
        events_only.write_text(output.read_text(encoding="utf-8"), encoding="utf-8")
    lines = [l for l in json.loads(events_only.read_text(encoding="utf-8"))]

    capture = cv2.VideoCapture(str(args.video))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    duration = (capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    capture.release()

    match = load_match(TRACKING_DIR / f"{name}_tracks.csv",
                       TRACKING_DIR / f"{name}_teams.csv",
                       TRACKING_DIR / f"{name}_ball.csv", fps)
    touches = sorted(reliable(match, find_touches(match)), key=lambda t: t.start)
    colours = bengali_colours(TRACKING_DIR / f"{name}_teams.csv")

    shootout = shootout_span(lines)
    goals = [l for l in lines if l.get("type") in GOAL_TYPES]
    spoken = sorted(l["time"] for l in lines)
    marks = [max(args.start, spoken[0] if spoken else 0.0)] + spoken + [duration]
    fillers, recent, last_team = [], [], None
    for before, after in zip(marks, marks[1:]):
        if after - before <= MAX_SILENCE:
            continue
        at = before + max(args.every, SPEECH_GAP)
        while at < after - SPEECH_GAP:
            if at < args.start:
                at += args.every
                continue
            kind = filler_kind(at, shootout)
            if kind is None or _silent(at, args.kickoff, args.pause):
                at += args.every
                continue
            team = None if kind == "shootout" else ball_team(touches, fps, at)[0]
            goal = last_goal(goals, at)
            if kind == "shootout":
                text = pick(SHOOTOUT, recent, rng)
            elif goal is not None:
                text = after_goal_line(goal.get("team"), colours, recent, rng)
            elif team and team in colours:
                options = CHANGE if last_team and last_team != team else KEEPING
                last_team = team
                text = pick(options, recent, rng, team=colours[team])
            else:
                text = pick(NEUTRAL, recent, rng)
            fillers.append({"time": round(at, 2), "minute": int(at // 60) + 1,
                            "type": "filler", "text": text})
            recent.append(text)
            at += max(args.every, SHOOTOUT_EVERY) if kind == "shootout" else args.every

    merged = sorted(lines + fillers, key=lambda l: l["time"])
    output.write_text(json.dumps(merged, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(lines)} event lines + {len(fillers)} filler lines -> {output}")
    print(f"Next: python src/speak_commentary.py --video {args.video} --voice edge")


if __name__ == "__main__":
    main()
