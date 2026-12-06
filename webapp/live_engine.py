"""
Live commentary engine: one camera (or stream, or a video played as if
live) in, Bengali commentary lines and speech out, while the match runs.
Up to two more cameras can be shown beside it, and the operator chooses
which one is on air (what viewers and a stream see); the lines come from
camera 1.

Nothing is said unless a match is in the picture: no line while the
camera sends no frames, a black or frozen picture, or fewer people than
a match has (PictureWatch).

The offline scripts in src/ read a whole video. Here the same parts run
one frame at a time and the same rules are asked again every TICK seconds
on the last WINDOW seconds of play:

  every frame   people detection + BoT-SORT + stable IDs (track_players.py),
                ball (ball_tracking.py), kit colour samples (identify_teams.py)
  sound         referee whistle and crowd roar (audio_cues.py), from the
                source's own sound or a microphone, through ffmpeg
  every TICK    teams refitted; set pieces, passes, tackles, players down,
                possession, crowd moments, goals from roar + huddle,
                penalties and shootouts, free kicks from the players'
                waiting (match_events.py and friends) on the last WINDOW seconds;
                what is new and settled becomes a line (player_identity.py),
                silences get a filler line (fill_commentary.py)
  speech        each line is spoken (speak_commentary.py voices) and sent on

An event is only said once it is settled: a goal needs the celebration
that follows it, a whistle needs a few seconds to see nothing bigger
happened. That wait (SETTLE) is why the browser shows the picture a few
seconds late: the line then lands on the moment it is about.

A broadcast's scoreboard is read live (scoreboard.LiveScoreboard): a
change of the score is a goal, said a few seconds after it, and the
scoreboard going out of view is a replay (said once; nothing new is said
about what it shows again).

Not live yet: cards (they need a scan of every frame around the referee
and were unreliable from one camera anyway), jersey numbers, the
SoccerNet event model. The operator buttons cover what the camera cannot
see (kick-off, half-time, a goal, a card); their lines are made ahead,
so they are said at once.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import project_cache  # noqa: E402,F401  keeps downloads/caches in <project>/.cache

import asyncio  # noqa: E402
import hashlib  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import queue  # noqa: E402
import random  # noqa: E402
import shutil  # noqa: E402
import struct  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections import Counter, defaultdict, deque  # noqa: E402

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import audio_cues  # noqa: E402
import audio_events  # noqa: E402
import fill_commentary as filler  # noqa: E402
import match_events as rules  # noqa: E402
import penalty_kicks  # noqa: E402
import scoreboard as board_reader  # noqa: E402
import player_identity  # noqa: E402
from appearance import BENGALI_COLOUR_NAMES, extract_descriptor  # noqa: E402

TRACKER = ROOT / "botsort_custom.yaml"
LIVE_DIR = ROOT / "outputs" / "live"

TICK = 2.0               # seconds between two looks at the match
WINDOW = 240.0           # seconds of play the rules look at
WINDOW_EDGE = 15.0       # events this close to the window's start are cut off ones
TEAM_REFIT_SECONDS = 30.0
MAX_QUICK_VOTES = 2000   # players with a team from their kit before the next refit
QUICK_VOTES = 2          # kit samples that give a new player a team
NEAR_BALL_HEIGHTS = 1.0  # the ball this near a player's feet (in his heights): his team's ball
NEAR_BALL_SECONDS = 0.8  # ... in this much of the last few seconds at least
NEAR_BALL_SHARE = 0.75   # ... and in this share of the frames the ball was seen
CHANGE_LINE_SECONDS = 20.0   # "the ball was won" only when the touches say so and the other team had it this recently
GRASS_EVERY = 3          # every this many analysed frames: where the grass begins (throw-ins)
RESTART_LOOK_BEFORE = 3.0    # seconds before play went on that say where the ball was
RESTART_LOOK_AFTER = 0.5
WIDE_SHOT_HEIGHT = 0.2   # players at most this tall (share of the picture): a wide shot
THROW_IN_EDGE = 0.06     # the ball this near the top of the grass or the picture's bottom: a touchline
THROW_IN_SHARE = 0.6     # ... in this share of the frames it was seen: a throw-in
FOUL_BEFORE_RESTART_SECONDS = 25.0   # a player went down this long before the restart: a foul
FIRST_FIT_SAMPLES = 300  # kit samples before the teams are first named (a few seconds of play)
NAME_CHANGE_FITS = 3     # a team's kit name changes only when the new one comes out this many fits in a row
# Kit names the camera mixes up: a team called one of them keeps it.
NEAR_COLOURS = {frozenset(pair) for pair in [
    ("red", "orange"), ("red", "pink"), ("orange", "yellow"), ("blue", "sky blue"),
    ("sky blue", "white"), ("white", "grey"), ("blue", "purple"), ("grey", "black")]}
TEAM_SAMPLE_PER_SECOND = 5.0
MAX_TEAM_SAMPLES = 3000  # frames of kit samples kept (about 10 min)
STREAM_WIDTH = 960       # picture sent to the browsers
STREAM_QUALITY = 70
OTHER_WIDTH = 960        # ... of cameras 2 and 3 (one of them may be on air)
OTHER_FPS = 20.0
MAX_CAMERAS = 3
# The first byte of a picture message: which camera it is from.
PICTURE_KIND = {1: 1, 2: 3, 3: 4}
CAMERA_OF_KIND = {kind: number for number, kind in PICTURE_KIND.items()}
# The picture the browsers show is sent at the camera's own pace, apart
# from the analysis: a slow GPU makes the commentary later, not the
# picture choppy. The boxes drawn on it are those of the newest analysed
# frame, if it is this recent.
DISPLAY_FPS = 20.0
BOXES_KEEP_SECONDS = 0.6
FIRST_PICTURE_SECONDS = 20.0   # a camera that opens but shows nothing by then has failed
LOST_SECONDS = {"camera": 10.0, "url": 20.0, "phone": 120.0}  # ... and one that goes quiet
# (a phone: long enough for its app to come back after the screen locked or the Wi-Fi dropped)
QUIET_SECONDS = 3.0          # camera 2 or 3 without pictures this long: said, and off air
BAD_PICTURES_IN_A_ROW = 25   # a live camera 1 stops the match only when this many fail in a row

# Why nothing is said (PictureWatch), as shown on the page.
HOLD = {
    "none": "No picture is coming from the camera: commentary is on hold.",
    "blank": "The picture is black or blank (lens covered, or the wrong camera?): "
             "commentary is on hold.",
    "frozen": "The picture is not moving: commentary is on hold.",
    "empty": "No match in view (no players spread over the picture, only people close "
             "to the camera or nobody): commentary is on hold.",
    "kickoff": "The cameras are on. Press Kick-off (Match clock) when the match starts: "
               "the clock and the commentary start with it.",
}

# Seconds after an event before it can be said: what its rule still needs
# to see (see the module text).
SETTLE = {
    "goal": 26.0, "big_chance": 9.0, "whistle_stop": 9.0,
    "penalty_kick": 6.0, "shootout_kick": 3.0, "shootout_start": 0.0,
    "freekick": 2.0, "goal_kick": 2.0, "foul": 1.0,
    "possession_spell": 1.0,
}
DEFAULT_SETTLE = 3.0
# ... and how stale it may be when found (a foul is only known at the
# free kick; a goal after the huddle).
MAX_LATE = {"goal": 60.0, "foul": 40.0, "shootout_start": 240.0, "shootout_kick": 25.0,
            "freekick": 25.0, "throw_in": 25.0}   # (from a wait: known once play has gone on for a while)
DEFAULT_MAX_LATE = 12.0
# The same event found again by a later look.
SAME_EVENT = {"goal": 60.0, "possession_spell": 15.0, "shootout_start": 600.0,
              "big_chance": 12.0, "whistle_stop": 12.0, "player_down": 10.0,
              "freekick": 15.0, "throw_in": 15.0}
DEFAULT_SAME_EVENT = 6.0
# Lines that only describe play give way to anything else.
PLAY_TYPES = {"pass", "long_pass", "run_with_ball", "tackle_won", "interception",
              "possession_spell", "filler"}
PLAY_GAP = 5.0           # between two play lines
SET_PIECE_SHOOTOUT_SECONDS = 60.0   # no free kick from a wait this close before a shootout
SET_PIECE_AFTER_GOAL_SECONDS = 90.0  # ... nor while the players wait for the kick-off after a goal
NEUTRAL_SILENCE = 12.0   # a general filler line ("both teams look for a chance") at most this often
SPEECH_BACKLOG = 2       # play lines are not spoken when this many wait
SPEECH_WORKERS = 2       # lines made at the same time (a slow one does not hold up the next)
VOICE_CACHE = project_cache.CACHE / "voice"   # every line said once, ready the next time
EDGE_RATE = "+10%"       # commentators speak a little faster
EDGE_TIMEOUT = (4, 8)    # seconds: connecting to the online voice, waiting for its sound
EDGE_TRIES = 3           # for a line that matters (2 for a play line)
EDGE_DOWN_LINES = 3      # lines in a row without an answer: the online voice is taken to be gone
EDGE_RETRY_SECONDS = 60.0    # ... and is tried again this often
PLAY_LINE_STALE = 6.0    # a play line that waited this long for the voice is left unsaid
EDGE_HEDGE = 2.5         # no sound from the online voice by then: it is asked once more, the first answer wins
EDGE_DEADLINE = (6.0, 10.0)   # seconds in all for a play line / a line that matters
BOARD_LINK_SECONDS = 90.0     # the Goal button and a change on the scoreboard this close: one goal
PENALTY_SECONDS = 150.0       # after the Penalty button: the next wait-then-kick is the penalty, a goal is from it
BUTTON_TEAM_SECONDS = 60.0    # a corner or free kick given this long before a goal: that team was attacking
REPLAY_SECONDS = 2.5          # the scoreboard out of view this long: a replay (nothing new is said about it)
REPLAY_LONGEST = 40.0         # ... longer: something else (a break, a lineup graphic)
REPLAY_AFTER_GOAL = 60.0      # a replay starting this soon after a goal shows the goal
RESTARTS = {"freekick", "throw_in", "goal_kick", "corner_kick"}
# The operator's buttons say short lines about the team (no minute, no
# player), so every one of them can be made ahead and said at once.
OPERATOR_TEMPLATES = {"corner_kick": "corner_awarded", "freekick": "freekick_awarded",
                      "penalty": "penalty_awarded", "yellow_card": "yellow_card_team",
                      "red_card": "red_card_team"}


def clock_text(seconds):
    minutes, rest = divmod(int(max(0, seconds)), 60)
    return f"{minutes}:{rest:02d}"


# ----------------------------------------------------------------------
# Picture
# ----------------------------------------------------------------------

class FrameSource(threading.Thread):
    """Reads the camera, stream or file and hands out (seconds, frame).

    A camera or stream is live: the newest frame wins and old ones are
    dropped. A file is played at its own speed the same way (realtime),
    or every sampled frame is handed out however long the work takes
    (realtime False: for testing on a slow machine)."""

    def __init__(self, spec, process_fps, realtime=True, on_picture=None,
                 display_fps=DISPLAY_FPS):
        super().__init__(daemon=True)
        self.spec, self.process_fps, self.realtime = spec, process_fps, realtime
        # on_picture(seconds, frame): every picture to show, up to display_fps,
        # whether or not it is analysed (only when the source is live or real time).
        self.on_picture = on_picture if (spec["kind"] in ("camera", "url", "phone")
                                         or realtime) else None
        self.display_step = 1.0 / display_fps
        self.live = spec["kind"] in ("camera", "url", "phone")
        self.drop = self.live or realtime
        self.cond = threading.Condition()
        self.slot = None
        self.queue = queue.Queue(maxsize=2)
        self.stopping = threading.Event()
        self.ended = False
        self.error = None
        self.dropped = 0
        self.duration = None
        self.last_wall = None        # time.monotonic() of the newest picture
        self.read_times = deque(maxlen=90)   # when the last pictures came from a live source
        self.mode = ""               # what the camera really gives, e.g. "1280x720 MJPG"
        # time.monotonic() of second 0: given, a camera that takes over from
        # another goes on with the same clock.
        self.zero = spec.get("zero")

    @property
    def rate(self):
        """Pictures a second the camera or stream really gives (last few seconds)."""
        times = self.read_times
        if len(times) < 2 or time.monotonic() - times[-1] > 2.0:
            return 0.0
        return (len(times) - 1) / max(1e-6, times[-1] - times[0])

    def _open(self):
        kind = self.spec["kind"]
        if kind == "phone":
            return _PushCapture(self.spec["feed"])
        if kind == "camera":
            index = int(self.spec.get("index", 0))
            capture = (cv2.VideoCapture(index, cv2.CAP_DSHOW)
                       if sys.platform == "win32" else cv2.VideoCapture(index))
            # MJPG first: most USB webcams give 1280x720 uncompressed at only
            # 5 to 10 frames a second, compressed at 30. One frame of buffer:
            # the newest picture, not one from a second ago.
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            capture.set(cv2.CAP_PROP_FPS, 30)
            capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))   # again: some drivers reset it with the size
            capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            code = int(capture.get(cv2.CAP_PROP_FOURCC))
            fourcc = "".join(chr((code >> 8 * i) & 0xFF) for i in range(4)).strip("\x00 ") or "?"
            self.mode = (f"{int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                         f"{int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))} {fourcc}")
        elif kind == "url":
            capture = cv2.VideoCapture(self.spec["url"])
        else:
            capture = cv2.VideoCapture(str(self.spec["path"]))
        if not capture.isOpened():
            raise RuntimeError(f"Cannot open the video source: {self.describe()}")
        return capture

    def describe(self):
        kind = self.spec["kind"]
        if self.spec.get("label"):
            return self.spec["label"]
        if kind == "camera":
            return f"camera {self.spec.get('index', 0)}"
        if kind == "phone":
            return f"phone camera {self.spec['feed'].name}"
        return self.spec["url"] if kind == "url" else Path(self.spec["path"]).name

    def _offer(self, item):
        self.last_wall = time.monotonic()
        if not self.drop:
            while not self.stopping.is_set():
                try:
                    self.queue.put(item, timeout=0.2)
                    return
                except queue.Full:
                    pass
            return
        with self.cond:
            if self.slot is not None:
                self.dropped += 1
            self.slot = item
            self.cond.notify()

    def get(self, timeout=0.5):
        if not self.drop:
            try:
                return self.queue.get(timeout=timeout)
            except queue.Empty:
                return None
        with self.cond:
            if self.slot is None:
                self.cond.wait(timeout)
            item, self.slot = self.slot, None
            return item

    def run(self):
        capture = None
        try:
            capture = self._open()
            step = 1.0 / self.process_fps
            taking_over = self.zero is not None and self.live
            if not taking_over:
                self.zero = time.monotonic()
            start = self.zero
            next_at = max(0.0, time.monotonic() - start) if taking_over else 0.0
            next_show = 0.0
            if self.live:
                limit = LOST_SECONDS[self.spec["kind"]]
                last_ok = time.monotonic()
                while not self.stopping.is_set():
                    ok, frame = capture.read()
                    if not ok:
                        if time.monotonic() - last_ok > limit:
                            raise RuntimeError(
                                f"{self.describe()} sent no picture for {limit:.0f} s.")
                        time.sleep(0.1)
                        continue
                    last_ok = time.monotonic()
                    self.read_times.append(last_ok)
                    at = time.monotonic() - start
                    if self.on_picture is not None and at >= next_show:
                        next_show = max(next_show + self.display_step, at)
                        self.on_picture(at, frame)
                    if at < next_at:
                        continue
                    next_at = max(next_at + step, at)
                    self._offer((at, frame))
            else:
                fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
                if not 1.0 <= fps <= 240.0:
                    fps = 25.0
                frames = capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0
                self.duration = frames / fps if frames else None
                start_at = float(self.spec.get("start", 0.0) or 0.0)
                index = 0
                if start_at > 0:
                    index = int(start_at * fps)
                    capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                    next_at = index / fps
                next_show = next_at
                while not self.stopping.is_set():
                    at = index / fps
                    index += 1
                    analyse = at + 1e-6 >= next_at
                    show = self.on_picture is not None and at + 1e-6 >= next_show
                    if not analyse and not show:
                        if not capture.grab():
                            break
                        continue
                    ok, frame = capture.read()
                    if not ok:
                        break
                    if self.realtime:
                        wait = start + (at - start_at) - time.monotonic()
                        if wait > 0 and self.stopping.wait(wait):
                            break
                    if show:
                        next_show += self.display_step
                        self.on_picture(at, frame)
                    if analyse:
                        next_at += step
                        self._offer((at, frame))
        except Exception as error:  # shown in the browser
            self.error = str(error)
        finally:
            if capture is not None:
                capture.release()
            self.ended = True
            with self.cond:
                self.cond.notify()


class PushFeed:
    """Pictures another device (a phone's camera page) sends in over the
    network, newest first: the server puts JPEGs in, a FrameSource of
    kind "phone" takes them out."""

    def __init__(self, name):
        self.name = name
        self.cond = threading.Condition()
        self.jpeg = None
        self.count = 0
        self.last_wall = 0.0
        self.closed = False

    def push(self, jpeg):
        with self.cond:
            self.jpeg, self.count, self.last_wall = jpeg, self.count + 1, time.monotonic()
            self.cond.notify_all()

    def close(self):
        with self.cond:
            self.closed = True
            self.cond.notify_all()

    def reopen(self, name=None):
        """The same phone films again (it was closed or lost the Wi-Fi)."""
        with self.cond:
            self.closed = False
            if name:
                self.name = name
            self.cond.notify_all()

    def fresh(self, within=3.0):
        return not self.closed and self.jpeg is not None and \
            time.monotonic() - self.last_wall <= within

    def wait(self, seen, timeout):
        """The newest JPEG if it is newer than number `seen`, else None."""
        with self.cond:
            if self.count == seen and not self.closed:
                self.cond.wait(timeout)
            if self.count == seen:
                return None
            return self.count, self.jpeg


class _PushCapture:
    """A PushFeed read like a cv2.VideoCapture."""

    def __init__(self, feed):
        self.feed, self.seen = feed, feed.count if not feed.fresh() else feed.count - 1

    def isOpened(self):
        return True

    def read(self):
        item = self.feed.wait(self.seen, 0.5)
        if item is None:
            return False, None
        self.seen, jpeg = item
        frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
        return frame is not None, frame

    def release(self):
        pass


class PictureWatch:
    """Is a match in the picture? Commentary is only said while it is.

    state(): "ok", or why not:
      none    no frame for NO_PICTURE seconds (a live camera or stream)
      blank   black or one flat colour for BLANK seconds (lens cap, a
              virtual camera that is switched off)
      frozen  the very same picture for FROZEN seconds (a placeholder image)
      empty   in the last EMPTY seconds too few frames showed a match:
              `need` or more *small* people (players seen from the side
              of a pitch, under SMALL of the picture's height) in at
              least PLAYERS_SHARE of the frames. People close to the
              camera (someone at a desk, in front of a webcam) do not
              count, and the ball alone does not either: in a room the
              ball model now and then sees a "ball" in a lamp or a face.
              The ball helps only when players are seen too.
              match5 (local match): 3+ small people in 89% of frames.
    Times are seconds of the match feed, except for "none"."""

    NO_PICTURE = 3.0
    BLANK = 2.0
    FROZEN = 5.0
    EMPTY = 20.0
    SEEN = 3
    SMALL = 0.45            # a player's height, as a share of the picture's, at most
    PLAYERS_SHARE = 0.3     # frames with players a match shows, at least
    BALL_SHARE = 0.3        # ... or frames with the ball, when players show in BALL_PLAYERS
    BALL_PLAYERS = 0.1
    # The camera shows the crowd (a broadcast cuts to the stands after a
    # goal or a big chance): in most frames of the last CROWD_SECONDS,
    # CROWD_PEOPLE or more people at least CROWD_HEIGHT of the picture tall.
    CROWD_SECONDS = 2.0
    CROWD_HEIGHT = 0.2
    CROWD_PEOPLE = 4
    CROWD_SHARE = 0.6

    def __init__(self, need, live):
        self.need, self.live = need, live
        self.players_share = self.PLAYERS_SHARE
        self.people = deque()         # (seconds, people in that frame, ball found)
        self.close_up = deque()       # (seconds, people at least CROWD_HEIGHT tall)
        self.last_at = None
        self.last_wall = None
        self.blank_since = None
        self.same_since = None
        self._small = None

    def frame(self, at, picture, people, wall=None, ball=False):
        """`people`: the heights of the people found, each as a share of the
        picture's height (a plain number counts that many small people)."""
        self.last_at, self.last_wall = at, wall
        if isinstance(people, (int, float)):
            small, big = int(people), 0
        else:
            small = sum(1 for height in people if height <= self.SMALL)
            big = sum(1 for height in people if height >= self.CROWD_HEIGHT)
        self.people.append((at, small, bool(ball)))
        while self.people[0][0] < at - self.EMPTY:
            self.people.popleft()
        self.close_up.append((at, big))
        while self.close_up[0][0] < at - self.CROWD_SECONDS:
            self.close_up.popleft()
        if picture is None:
            return
        small = cv2.resize(cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY), (64, 36),
                           interpolation=cv2.INTER_AREA)
        blank = float(small.mean()) < 16 or float(small.std()) < 4
        if not blank:
            self.blank_since = None
        elif self.blank_since is None:
            self.blank_since = at
        same = self._small is not None and float(cv2.absdiff(small, self._small).mean()) < 0.02
        if not same:
            self.same_since = None
        elif self.same_since is None:
            self.same_since = at
        self._small = small

    def relax(self):
        """The operator pressed Kick-off: a match is on, so a sparse picture
        (few players seen, a far camera) is enough. A wall, a desk or a face
        close to the camera still holds the commentary."""
        if self.need > 0:
            self.need = 1
            self.players_share = 0.15

    def crowd_in_view(self):
        """Does the camera show the crowd close up just now?"""
        if len(self.close_up) < 3:
            return False
        crowd = sum(big >= self.CROWD_PEOPLE for _, big in self.close_up)
        return crowd >= self.CROWD_SHARE * len(self.close_up)

    def restart(self):
        """Another camera: what the last one showed no longer counts."""
        self.people.clear()
        self.close_up.clear()
        self.blank_since = self.same_since = self._small = None

    def state(self, wall=None):
        if self.last_at is None:
            return "none"
        if self.live and wall is not None and self.last_wall is not None \
                and wall - self.last_wall > self.NO_PICTURE:
            return "none"
        if self.blank_since is not None and self.last_at - self.blank_since >= self.BLANK:
            return "blank"
        if self.same_since is not None and self.last_at - self.same_since >= self.FROZEN:
            return "frozen"
        if self.need > 0 and not self._match_in_view():
            return "empty"
        return "ok"

    def _match_in_view(self):
        frames = len(self.people)
        players = sum(small >= self.need for _, small, _ in self.people)
        balls = sum(ball for _, _, ball in self.people)
        if players >= max(self.SEEN, self.players_share * frames):
            return True
        return balls >= max(self.SEEN, self.BALL_SHARE * frames) \
            and players >= max(1, self.BALL_PLAYERS * frames)


# ----------------------------------------------------------------------
# Sound
# ----------------------------------------------------------------------

class SoundTrack(threading.Thread):
    """The match sound through ffmpeg, as 16 kHz mono: whistles and crowd
    loudness are worked out as it arrives, and it is passed on to the
    browsers."""

    CHUNK = audio_cues.SAMPLE_RATE // 10          # 0.1 s
    TONE_BLOCK = 3 * audio_cues.SAMPLE_RATE       # whistles are looked for in 3 s pieces
    TONE_CARRY = audio_cues.SAMPLE_RATE           # ... overlapping by 1 s

    def __init__(self, input_args, clock, live, start=0.0, on_chunk=None):
        super().__init__(daemon=True)
        self.input_args, self.clock, self.live = input_args, clock, live
        self.start_at = start
        self.on_chunk = on_chunk
        self.lock = threading.Lock()
        self.say_lock = threading.RLock()   # one look or operator button at a time
        self.stopping = threading.Event()
        self.samples = 0
        self.levels = []             # dB per LOUDNESS_STEP
        self.tones = []              # whistle-like tones, every pitch
        self.error = None
        self._loud = np.zeros(0, dtype=np.float32)
        self._tone = np.zeros(0, dtype=np.float32)
        self._tone_offset = 0        # sample index of _tone[0]
        self.process = None

    @property
    def seconds(self):
        return self.start_at + self.samples / audio_cues.SAMPLE_RATE

    def run(self):
        ffmpeg = audio_cues.ffmpeg_path()
        if ffmpeg is None:
            self.error = "ffmpeg not found (pip install imageio-ffmpeg): no sound cues."
            return
        # A file started part way is read from there; a microphone chosen
        # during the match only starts its clock there.
        seek = ["-ss", str(self.start_at)] if self.start_at > 0 and not self.live else []
        command = [ffmpeg, "-loglevel", "error", "-nostdin", *seek, *self.input_args,
                   "-vn", "-ac", "1", "-ar", str(audio_cues.SAMPLE_RATE),
                   "-f", "s16le", "pipe:1"]
        try:
            self.process = subprocess.Popen(command, stdout=subprocess.PIPE,
                                            stderr=subprocess.PIPE)
        except OSError as error:
            self.error = f"ffmpeg could not start: {error}"
            return
        size = self.CHUNK * 2
        try:
            while not self.stopping.is_set():
                data = self.process.stdout.read(size)
                if not data:
                    break
                data = data[:len(data) // 2 * 2]
                at = self.seconds
                chunk = np.frombuffer(data, dtype=np.int16).astype(np.float32) / 32768.0
                self._add(chunk)
                if self.on_chunk is not None:
                    self.on_chunk(at, data)
                # A file's sound must not run ahead of its picture.
                while (not self.live and not self.stopping.is_set()
                       and self.seconds > self.clock() + 1.0):
                    time.sleep(0.05)
        finally:
            if self.samples == 0 and self.process.poll() not in (None, 0):
                message = self.process.stderr.read().decode("utf-8", "replace").strip()
                self.error = "No sound from the source" + (f": {message[-200:]}" if message else ".")
            self.close()

    def close(self):
        self.stopping.set()
        if self.process is not None and self.process.poll() is None:
            self.process.kill()

    def _add(self, chunk):
        rate = audio_cues.SAMPLE_RATE
        base = self.samples
        self.samples += len(chunk)

        self._loud = np.concatenate([self._loud, chunk])
        block = int(audio_cues.LOUDNESS_STEP * rate)
        if len(self._loud) >= block:
            count = len(self._loud) // block
            levels = audio_cues.loudness(self._loud[:count * block])
            self._loud = self._loud[count * block:]
            with self.lock:
                self.levels.extend(float(v) for v in levels)

        if len(self._tone) == 0:
            self._tone_offset = base
        self._tone = np.concatenate([self._tone, chunk])
        if len(self._tone) >= self.TONE_BLOCK:
            found = audio_cues.find_tones(self._tone, rate)
            offset = self.start_at + self._tone_offset / rate
            limit = (len(self._tone) - self.TONE_CARRY) / rate
            with self.lock:
                for cue in found:
                    if cue["time"] >= limit:
                        continue          # the next piece hears all of it
                    cue = dict(cue, time=round(cue["time"] + offset, 2))
                    last = self.tones[-1] if self.tones else None
                    if last and cue["time"] - (last["time"] + last["duration"]) <= \
                            audio_cues.WHISTLE_MERGE_SECONDS:
                        last["duration"] = round(cue["time"] + cue["duration"] - last["time"], 2)
                        last["strength"] = max(last["strength"], cue["strength"])
                    else:
                        self.tones.append(cue)
            keep = self.TONE_CARRY
            self._tone_offset += len(self._tone) - keep
            self._tone = self._tone[-keep:]

    def cues(self, until):
        """Whistles (the referee's pitch so far) and crowd roars up to now."""
        with self.lock:
            tones = [dict(t) for t in self.tones]
            levels = np.array(self.levels, dtype=np.float64)
        whistles = audio_cues.referee_whistle(tones)
        history = int(600 / audio_cues.LOUDNESS_STEP)
        first = max(0, len(levels) - history)
        roars = audio_cues.find_roars(levels[first:])
        shift = self.start_at + first * audio_cues.LOUDNESS_STEP
        for roar in roars:
            roar["time"] = round(roar["time"] + shift, 2)
            if "longest_at" in roar:
                roar["longest_at"] = round(roar["longest_at"] + shift, 2)
        return sorted((c for c in whistles + roars if c["time"] <= until),
                      key=lambda c: c["time"])


class _CameraRecorder:
    """Keeps the camera motion the stable-ID layer worked out, for the ball."""

    def __init__(self, inner):
        self.inner = inner
        self.last = (None, True)

    def update(self, frame, boxes=()):
        self.last = self.inner.update(frame, boxes)
        return self.last

    def __getattr__(self, name):
        return getattr(self.inner, name)


# ----------------------------------------------------------------------
# Models, loaded once
# ----------------------------------------------------------------------

_WARM = {"lock": threading.Lock(), "parts": None, "error": None}


def gpu_precision(device):
    """The models' arguments for half precision on a GPU (Ultralytics 8.4
    calls it quantize=16, older ones half=True); nothing on the CPU."""
    if device == "cpu":
        return {}
    try:
        from ultralytics.cfg import DEFAULT_CFG_DICT

        if "quantize" in DEFAULT_CFG_DICT:
            return {"quantize": 16}
    except Exception:
        pass
    return {"half": True}


def warm_up(reid=True):
    """What is slow to load and keeps no state between matches, loaded
    once per server: torch and the GPU, the ball model (first run
    included, so the GPU code is ready), the ReID network. The server
    calls it when it starts, so pressing Start does not wait for it.
    Returns the parts; a second caller waits for the first."""
    with _WARM["lock"]:
        parts = _WARM["parts"]
        if parts is not None and (parts["reid"] is not None or not reid
                                  or parts["reid_tried"]):
            return parts
        import torch
        from ultralytics import YOLO

        from detector_classes import ball_class, default_model

        if parts is None:
            device = 0 if torch.cuda.is_available() else "cpu"
            path = default_model()
            ball_model = YOLO(str(path))
            ball_id = ball_class(ball_model)
            # One look at an empty picture: the GPU sets itself up now, not
            # on the first frame of the match.
            blank = np.zeros((720, 1280, 3), dtype=np.uint8)
            precision_ok = True
            try:
                ball_model.predict(blank, classes=[ball_id], imgsz=1280, device=device,
                                   verbose=False, **gpu_precision(device))
            except Exception:           # this GPU or Ultralytics does not take it: full precision
                precision_ok = False
                ball_model = YOLO(str(path))
                ball_model.predict(blank, classes=[ball_id], imgsz=1280, device=device,
                                   verbose=False)
            parts = {"device": device, "path": path, "ball_model": ball_model,
                     "ball_id": ball_id, "reid": None, "reid_tried": False,
                     "precision_ok": precision_ok}
        if reid and not parts["reid_tried"]:
            from reid import load_default as load_reid

            parts["reid"] = load_reid("cuda:0" if parts["device"] == 0 else "cpu")
            parts["reid_tried"] = True
        _WARM["parts"] = parts
        return parts


def warm_up_in_background():
    def run():
        try:
            warm_up(DEFAULTS["reid"])
            print("[live] models ready")
        except Exception as error:     # the match's own start reports it
            _WARM["error"] = f"{type(error).__name__}: {error}"
            print("[live] could not load the models yet:", _WARM["error"])

    threading.Thread(target=run, daemon=True).start()


def models_ready():
    return _WARM["parts"] is not None


# ----------------------------------------------------------------------
# Speech
# ----------------------------------------------------------------------

class Speaker:
    """Speaks lines and saves each as a file the browsers fetch. voice:
    "edge" (online, natural), "mms" (offline) or "off".

    Two workers share one queue, so a slow answer from the online voice
    for one line does not hold up the next; lines that matter (a goal, a
    card, the operator's buttons) go before the general play lines. Every
    line said once is kept in .cache/voice, so the same words are ready at
    once the next time, and the general lines are made ahead while the
    voice has nothing to do (prepare()).

    One worker only takes lines that matter, so a goal never waits behind
    play lines. The online voice is asked again (EDGE_HEDGE) when it is
    slow to answer, and the first answer wins.

    One voice for the whole match: when the online voice does not answer,
    a play line is left unsaid (it is still shown) rather than said in
    another voice. Only a line that matters is said in the offline voice
    then, and only after EDGE_TRIES tries. After EDGE_DOWN_LINES lines in a
    row without an answer the internet is taken to be gone: the offline
    voice takes over until the online one answers again."""

    def __init__(self, voice, speaker, folder, on_ready, on_note, workers=SPEECH_WORKERS):
        self.voice_name, self.speaker_name = voice, speaker
        self.folder, self.on_ready, self.on_note = folder, on_ready, on_note
        self.queue = queue.PriorityQueue()   # play lines
        self.urgent = queue.Queue()          # lines that matter: before the play lines
        self.order = itertools.count()
        self.stopping = threading.Event()
        self.lock = threading.Lock()
        self.mms_lock = threading.Lock()
        self.mms = None
        self.mms_failed = False
        self.edge_ok = None          # can edge_tts be imported (None: not tried yet)
        self.misses = 0              # lines in a row the online voice did not answer
        self.offline_since = None    # the online voice is taken to be gone since then
        self.told_miss = False
        self.busy = 0                # lines being made now
        self.making_ahead = False
        self.ahead = []              # texts to make before they are needed
        self.threads = ([threading.Thread(target=self._work, daemon=True) for _ in range(workers)]
                        + [threading.Thread(target=self._work, args=(True,), daemon=True)])

    # -- what the match calls --------------------------------------------

    def start(self):
        for thread in self.threads:
            thread.start()

    def backlog(self):
        return self.queue.qsize() + self.urgent.qsize() + self.busy

    def say(self, line, urgent=False):
        if self.voice_name != "off":
            item = (0 if urgent else 1, next(self.order), time.monotonic(), urgent, line)
            (self.urgent if urgent else self.queue).put(item)

    def drop(self):
        """Forget the lines not spoken yet."""
        for waiting in (self.urgent, self.queue):
            try:
                while True:
                    waiting.get_nowait()
            except queue.Empty:
                pass

    def prepare(self, texts, first=False):
        """Lines likely to be said: made while the voice has nothing else
        to do, so they are ready at once. first: before the others waiting
        (the operator's buttons)."""
        with self.lock:
            known = set(self.ahead)
            new = [t for t in dict.fromkeys(texts) if t and t not in known]
            self.ahead = new + self.ahead if first else self.ahead + new

    def ready(self, text):
        """Is this line's voice made already (said before, or made ahead)?"""
        if self.voice_name == "off" or not text:
            return False
        path = self._cached("mms" if self.voice_name == "mms" else "edge", text)
        try:
            return path.is_file() and path.stat().st_size > 0
        except OSError:
            return False

    def set_voice(self, voice=None, speaker=None):
        """The operator chose another voice or speaker during the match."""
        with self.lock:
            if voice:
                self.voice_name = voice
            if speaker:
                self.speaker_name = speaker
            self.misses, self.offline_since, self.told_miss = 0, None, False
        if self.voice_name == "off":
            self.drop()

    # -- the voices ------------------------------------------------------

    def _edge_voice(self):
        import speak_commentary as speech

        return speech.EDGE_VOICES.get(self.speaker_name, self.speaker_name)

    def _cached(self, kind, text):
        name = f"{kind}-{self._edge_voice() if kind == 'edge' else 'mms'}-{text}"
        digest = hashlib.sha1(name.encode("utf-8")).hexdigest()[:20]
        return VOICE_CACHE / f"{digest}.{'mp3' if kind == 'edge' else 'wav'}"

    def _edge(self, text, tries=EDGE_TRIES, deadline=None):
        """mp3 bytes of the online voice, or None when it does not answer
        within deadline seconds. When it is slow (EDGE_HEDGE) it is asked
        once more alongside: the first answer wins."""
        if self.edge_ok is None:
            try:
                import edge_tts  # noqa: F401
                self.edge_ok = True
            except ImportError:
                self.edge_ok = False
                self.on_note("The natural voice needs: pip install edge-tts. "
                             "Using the offline voice.")
        if not self.edge_ok:
            return None
        import edge_tts

        voice = self._edge_voice()

        async def synthesise():
            try:
                talk = edge_tts.Communicate(text, voice, rate=EDGE_RATE,
                                            connect_timeout=EDGE_TIMEOUT[0],
                                            receive_timeout=EDGE_TIMEOUT[1])
            except TypeError:            # an older edge-tts
                talk = edge_tts.Communicate(text, voice, rate=EDGE_RATE)
            chunks = []
            async for chunk in talk.stream():
                if chunk["type"] == "audio":
                    chunks.append(chunk["data"])
            return b"".join(chunks)

        limit = deadline or EDGE_DEADLINE[1]

        async def race():
            loop = asyncio.get_running_loop()
            end = loop.time() + limit
            running, started, next_try = set(), 0, loop.time()
            try:
                while not self.stopping.is_set():
                    now = loop.time()
                    if now >= end:
                        return None
                    if started < tries and (not running or now >= next_try):
                        running.add(asyncio.ensure_future(synthesise()))
                        started += 1
                        next_try = now + EDGE_HEDGE
                    if not running:
                        return None
                    wait = end - now
                    if started < tries:
                        wait = min(wait, max(0.05, next_try - now))
                    done, running = await asyncio.wait(
                        running, timeout=wait, return_when=asyncio.FIRST_COMPLETED)
                    for task in done:
                        try:
                            data = task.result()
                        except Exception:
                            data = None
                        if data:
                            return data
                return None
            finally:
                for task in running:
                    task.cancel()

        if self.stopping.is_set():
            return None
        try:
            return asyncio.run(race())
        except Exception:
            return None

    def _offline(self, text, path):
        """The offline voice (loaded the first time it is needed)."""
        with self.mms_lock:
            if self.mms is None and not self.mms_failed:
                try:
                    import speak_commentary as speech

                    self.mms = speech.MmsVoice()
                except Exception as error:
                    self.mms_failed = True
                    self.on_note(f"No offline voice ({type(error).__name__}: {error}).")
            if self.mms is None:
                return False
            import speak_commentary as speech

            speech.write_wav(path, self.mms(text))
            return True

    def _make(self, text, urgent):
        """A file with the line spoken, from the cache when it was said
        before: (path, kind), or (None, None) when it stays unsaid."""
        wanted = "mms" if self.voice_name == "mms" else "edge"
        cached = self._cached(wanted, text)
        if cached.is_file() and cached.stat().st_size > 0:
            return cached, wanted
        VOICE_CACHE.mkdir(parents=True, exist_ok=True)
        if wanted == "edge":
            with self.lock:
                gone = self.offline_since is not None
                probe = gone and time.monotonic() - self.offline_since >= EDGE_RETRY_SECONDS
            if not gone or probe:
                data = self._edge(text, 1 if probe else (EDGE_TRIES if urgent else 2),
                                  EDGE_DEADLINE[1 if urgent else 0])
                if data:
                    self._keep(cached, data)
                    with self.lock:
                        if self.offline_since is not None:
                            self.on_note("The natural voice answers again.")
                        self.misses, self.offline_since = 0, None
                    return cached, "edge"
                self._missed()
            with self.lock:
                gone = self.offline_since is not None
            if not urgent and not gone:
                return None, None        # a play line in another voice: better unsaid
        cached = self._cached("mms", text)
        if cached.is_file() and cached.stat().st_size > 0:
            return cached, "mms"
        if self._offline(text, cached):
            return cached, "mms"
        return None, None

    def _missed(self):
        with self.lock:
            self.misses += 1
            if self.offline_since is not None:
                self.offline_since = time.monotonic()      # try again a minute from now
            elif self.misses >= EDGE_DOWN_LINES:
                self.offline_since = time.monotonic()
                self.on_note("The natural voice does not answer (is the internet on?): the "
                             "offline voice speaks until it answers again.")
            elif not self.told_miss:
                self.told_miss = True
                self.on_note("The natural voice did not answer in time for a line. Play lines "
                             "it misses are shown but not said; goals, cards and your buttons "
                             "are then said in the offline voice.")

    @staticmethod
    def _keep(path, data):
        temporary = path.with_name(f"{path.stem}.{threading.get_ident()}.part")
        temporary.write_bytes(data)
        temporary.replace(path)

    # -- the workers -----------------------------------------------------

    def _take(self, urgent_only):
        try:
            return self.urgent.get_nowait()
        except queue.Empty:
            pass
        return (self.urgent if urgent_only else self.queue).get(timeout=0.3)

    def _work(self, urgent_only=False):
        while not self.stopping.is_set():
            try:
                _, _, queued, urgent, line = self._take(urgent_only)
            except queue.Empty:
                if not urgent_only:
                    self._make_ahead()
                continue
            # A play line that waited this long would come too late.
            if not urgent and time.monotonic() - queued > PLAY_LINE_STALE:
                continue
            with self.lock:
                self.busy += 1
            started = time.monotonic()
            try:
                path, kind = self._make(line["text"], urgent)
                if path is None or self.voice_name == "off":
                    continue
                self.folder.mkdir(parents=True, exist_ok=True)
                name = f"{line['id']}{path.suffix}"
                shutil.copyfile(path, self.folder / name)
                self.on_ready(line, name, time.monotonic() - started)
            except Exception as error:
                self.on_note(f"Speech failed for one line ({type(error).__name__}: {error}).")
            finally:
                with self.lock:
                    self.busy -= 1

    def _make_ahead(self):
        """One general line made while the voice is idle."""
        if self.voice_name != "edge" or self.offline_since is not None:
            return
        with self.lock:
            if not self.ahead or self.busy or self.making_ahead:
                return
            text = self.ahead.pop(0)
            self.making_ahead = True
        try:
            cached = self._cached("edge", text)
            if not cached.is_file():
                VOICE_CACHE.mkdir(parents=True, exist_ok=True)
                data = self._edge(text, 2, EDGE_DEADLINE[0])
                if data:
                    self._keep(cached, data)
        except Exception:
            pass
        finally:
            with self.lock:
                self.making_ahead = False


# ----------------------------------------------------------------------
# The match
# ----------------------------------------------------------------------

DEFAULTS = {
    "process_fps": 12.0,     # frames per second looked at
    "realtime": True,        # a file is played at its own speed (frames dropped if slow)
    "voice": "edge",         # edge | mms | off
    "speaker": "male",
    "people_model": "auto",  # auto | football | coco
    "image_size": 960,
    "ball_image_size": 1280,
    "reid": True,
    "penalties": True,
    "filler": True,
    "boxes": True,           # draw players and ball on the picture sent out
    "mic": "",               # ffmpeg sound input for a camera, e.g. audio=Microphone (USB)
    "start": 0.0,            # a file: start this many seconds in
    "need_players": 3,       # fewer small people than this in most frames: nothing is said (0: off)
    "wait_kickoff": False,   # set the cameras up first: nothing is said until the operator's Kick-off
    "scoreboard": True,      # goals from the score on a broadcast's scoreboard graphic
}


def same_camera(one, other):
    """Are two camera choices the same device?"""
    if (one or {}).get("kind") != (other or {}).get("kind"):
        return False
    kind = one["kind"]
    if kind == "camera":
        return int(one.get("index", 0)) == int(other.get("index", 0))
    if kind == "url":
        return one.get("url") == other.get("url")
    if kind == "phone":
        return one.get("feed") is other.get("feed")
    return one.get("path") == other.get("path")


class LiveMatch:
    precision = {}               # half precision (set when the models load on a GPU)

    def __init__(self, spec, settings, publish_json, publish_bytes, second=None, others=None):
        self.spec = spec
        # Cameras 2 and 3: shown and can go on air, not analysed.
        others = list(others or ([] if second is None else [second]))
        if len(others) > MAX_CAMERAS - 1:
            raise ValueError(f"At most {MAX_CAMERAS} cameras.")
        self.other_specs = others
        self.second_spec = others[0] if others else None   # (older callers)
        self.on_air = 1               # the camera viewers and the stream see
        self.settings = {**DEFAULTS, **{k: v for k, v in (settings or {}).items()
                                        if k in DEFAULTS and v is not None}}
        self.publish_json, self.publish_bytes = publish_json, publish_bytes
        self.id = time.strftime("%Y%m%d-%H%M%S")
        self.folder = LIVE_DIR / self.id
        self.fps = float(self.settings["process_fps"])
        self.rng = random.Random()

        self.lock = threading.Lock()
        self.say_lock = threading.RLock()   # one look or operator button at a time
        self.stopping = threading.Event()
        self.cut = False              # stopped by the operator: nothing more is said
        self.state = "starting"       # starting | running | ended | failed
        self.message = "Starting"
        # Is a match in the picture (PictureWatch)? Lines are only said while it is.
        self.watch = PictureWatch(int(self.settings["need_players"]),
                                  spec["kind"] in ("camera", "url", "phone"))
        self.picture = "ok"           # the watch's answer at the last look
        self.blind = []               # [start, end or None]: nothing said about these
        self.others = {}              # camera number -> FrameSource
        self.other_errors = {}        # camera number -> why it stopped
        self.other_stops = {}         # camera number -> Event: that camera was taken out
        self.camera_lock = threading.Lock()   # one change of cameras at a time
        # The picture shown (DISPLAY_FPS) apart from the one analysed.
        self.display_cond = threading.Condition()
        self.display_item = None
        self.display_live = False
        self.shown_at = 0.0
        self.overlay = (None, [], None, None)   # (seconds, rows, ball, size) of the newest analysed frame
        self.clock = 0.0              # seconds of match seen so far
        self.started_wall = time.time()

        # What has been seen (frame index = seconds * fps).
        self.tracks = {}
        self.ball = {}
        self.ball_detected = set()
        self.grass_top = {}           # frame -> top of the grass (share of the picture height)
        self.quick_votes = defaultdict(Counter)   # track -> kit votes before its team is decided
        self.role_votes = defaultdict(Counter)
        self.samples = deque()
        self.sample_count = Counter()
        self.teams = {}               # track id -> decision of identify_teams
        self.team_colours = {}        # team -> colour name
        self.name_votes = {}          # team -> (new kit name, fits in a row it came out)
        self.colour_overrides = {}
        self.classifier = None
        self.last_fit = None
        self.descriptors_at_fit = 0

        # Match clock: set by the operator; without it everything is play.
        self.kickoff = None
        self.second_half = None
        self.pauses = []              # [start, end or None]
        self.full_time = None
        self.shootouts = []
        self.manual_shootout = None
        self.score = {"team_a": 0, "team_b": 0}

        self.lines = []
        self.events = []
        self.recent_texts = deque(maxlen=8)
        self.intro_said = False
        self.last_filler_team = None
        self.last_filler_at = None
        self.last_goal = None         # (seconds, team) of the last goal: the filler talks about it
        # Goals from the broadcast's scoreboard (src/scoreboard.py).
        self.board = board_reader.LiveScoreboard()
        self.board_changes = []       # score changes seen and not said yet
        self.board_sides = {}         # "home"/"away" -> team, once known
        self.board_told = False
        self.board_goal = None        # the last goal from the scoreboard (the Goal button may correct it)
        self.penalty_for = None       # [seconds, team, kick seconds] after the Penalty button
        self.replay_said = None       # when the last replay line was said
        self.cue_counts = {"whistle": 0, "crowd_roar": 0}
        self.notes = []
        self.source = None
        self.sound = None
        self.speaker = None
        self.frames_done = 0
        self.rate = 0.0
        self.templates = {item["event_type"]: item["templates"] for item in json.loads(
            player_identity.DATASET.read_text(encoding="utf-8"))}

    # -- running -------------------------------------------------------

    def start(self):
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self):
        """The operator's Stop: the lines still waiting are not said."""
        self.cut = True
        self.stopping.set()
        if self.speaker is not None:
            self.speaker.drop()

    def note(self, text):
        self.notes.append(text)
        print("[live]", text)
        self.publish_json({"type": "note", "text": text})

    def _status(self, message=None, state=None):
        if state:
            self.state = state
        if message:
            self.message = message
        self.publish_json({"type": "status", "state": self.state, "message": self.message})

    def _run(self):
        analyser = None
        try:
            # The camera first: its picture is on the page while the models
            # load (commentary starts when they are ready).
            self.source = FrameSource({**self.spec, "start": self.settings["start"]},
                                      self.fps, bool(self.settings["realtime"]),
                                      on_picture=self._show)
            self.display_live = self.source.on_picture is not None
            name = self.source.describe()
            self._status(f"Opening {name}")
            self.source.start()
            if self.display_live:
                threading.Thread(target=self._display_loop, daemon=True).start()
            for number, other in enumerate(self.other_specs, start=2):
                self._start_other(number, other)
            self._start_sound()
            if not models_ready():
                self._status(f"{name} is on. Loading the models: commentary starts in a moment "
                             "(the first start after switching on the PC takes longest)")
            self._load_models_watching_the_camera()
            self.speaker = Speaker(self.settings["voice"], self.settings["speaker"],
                                   self.folder / "audio", self._spoken, self.note)
            self.speaker.start()
            self._prepare_voice()
            analyser = threading.Thread(target=self._analyse_loop, daemon=True)
            analyser.start()
            # "Live" is only said once a picture has really arrived and been looked at.
            self._status(f"Waiting for the picture from {name}")
            waiting_since = time.monotonic()

            last_stats, done_at = time.monotonic(), deque(maxlen=40)
            speed_check_at = time.monotonic() + 8.0
            failed_in_a_row = 0
            while not self.stopping.is_set():
                source = self.source          # the operator may switch camera 1
                item = source.get()
                if item is None:
                    if source.ended and source is self.source:
                        break
                    if self.state == "starting" and self.source.live and \
                            time.monotonic() - waiting_since > FIRST_PICTURE_SECONDS:
                        raise RuntimeError(
                            f"{name} opened but sent no picture in "
                            f"{FIRST_PICTURE_SECONDS:.0f} s. Is it the right camera, and is "
                            "another program using it?")
                    if time.monotonic() - last_stats >= 1.0:
                        last_stats = time.monotonic()
                        self.publish_json(self.stats())
                    continue
                try:
                    self._process(*item)
                    failed_in_a_row = 0
                except Exception as error:
                    # One picture that cannot be analysed does not end a live
                    # match; a camera whose every picture fails does.
                    failed_in_a_row += 1
                    if not source.live or failed_in_a_row >= BAD_PICTURES_IN_A_ROW:
                        raise
                    traceback.print_exc()
                    text = f"A picture could not be analysed, the match goes on ({error})."
                    if text not in self.notes:
                        self.note(text)
                    try:
                        self._start_tracks_over()
                    except Exception:
                        traceback.print_exc()
                    continue
                if self.state == "starting":
                    self._status(f"Live: {name}", "running")
                done_at.append(time.monotonic())
                if len(done_at) > 1:
                    self.rate = (len(done_at) - 1) / max(1e-6, done_at[-1] - done_at[0])
                if speed_check_at is not None and time.monotonic() > speed_check_at:
                    speed_check_at = None
                    self._check_camera_speed()
                if time.monotonic() - last_stats >= 1.0:
                    last_stats = time.monotonic()
                    self.publish_json(self.stats())
            if self.source.error:
                raise RuntimeError(self.source.error)
            if self.frames_done == 0 and not self.cut:
                raise RuntimeError(f"No picture came from {name}.")
            if self.cut:
                self._status("Stopped", "ended")
            else:
                self._flush_tracks()
                self._tick(final=True)
                self._status("The match feed ended", "ended")
        except Exception as error:
            if self.cut:                    # Stop pressed while the models were loading
                self._status("Stopped", "ended")
            else:
                traceback.print_exc()
                self._status(f"Stopped: {error}", "failed")
        finally:
            self.stopping.set()
            if self.source is not None:
                self.source.stopping.set()
            for other in list(self.others.values()):
                other.stopping.set()
            if self.sound is not None:
                self.sound.close()
            if self.speaker is not None:
                if self.cut or self.state == "failed":
                    self.speaker.drop()
                # Let the last lines be spoken before the voice goes.
                deadline = time.monotonic() + 20
                while self.speaker.backlog() and time.monotonic() < deadline:
                    time.sleep(0.2)
                self.speaker.stopping.set()
            self.save()
            self.publish_json(self.stats())

    def _load_models_watching_the_camera(self):
        """_load_models, but a camera that fails meanwhile is said at once."""
        failed = []

        def load():
            try:
                self._load_models()
            except Exception as error:
                failed.append(error)

        loader = threading.Thread(target=load, daemon=True)
        loader.start()
        while loader.is_alive():
            loader.join(0.2)
            if self.source.ended and self.source.error:
                raise RuntimeError(self.source.error)
            if self.stopping.is_set():
                raise RuntimeError("stopped while loading")
        if failed:
            raise failed[0]

    def _load_models(self):
        from ultralytics import YOLO

        import ball_tracking
        import track_players
        from detector_classes import is_football_model, people_classes
        from identity import StablePlayerTracker, overlaps_other

        warm = warm_up(bool(self.settings["reid"]))
        self.tp, self.bt, self.overlaps_other = track_players, ball_tracking, overlaps_other
        self.device = warm["device"]
        # Half precision on the GPU: the same boxes, a good deal faster.
        self.precision = gpu_precision(self.device) if warm.get("precision_ok", True) else {}
        if self.device == "cpu":
            self.note("No GPU found: running on the CPU, far slower than the match.")
        path = warm["path"]
        coco_path = ROOT / "yolo26n.pt"
        want = self.settings["people_model"]
        # The people model keeps the tracker's state, so each match gets its own.
        main = YOLO(str(path))
        self.ball_model, self.ball_id = warm["ball_model"], warm["ball_id"]
        self.coco = None
        self.probe = None
        if want == "coco" and coco_path.exists():
            main = YOLO(str(coco_path))
        elif want == "auto" and is_football_model(main) and coco_path.exists():
            # Like detector_classes.check_people_model, on the first frames.
            self.coco = YOLO(str(coco_path))
            self.probe = {"frames": 0, "ours": 0, "theirs": 0}
        self.people_model = main
        self.people_classes = people_classes(main)
        self.people_classes_fn = people_classes
        self.people_paths = (path, coco_path, is_football_model)
        self.fresh_camera = False     # camera 1 changed: the people model starts over
        self.frame_shape = None       # (height, width) of the last picture looked at
        self.id_base = self.top_id = 0    # the tracker's IDs go on from top_id when it starts over
        reid = warm["reid"] if self.settings["reid"] else None
        self.stable = StablePlayerTracker(reid=reid)
        self.stable.camera = _CameraRecorder(self.stable.camera)
        self.delay = self.stable.identity.config.pending_timeout + 2
        self.held = deque()
        self.pending_rows = defaultdict(list)
        self.selector = None
        self.scene, self.cumulative = 0, np.eye(3)[:2]
        self.to_frame = {}
        self.last_ball = None
        self.last_frame = -1
        self.sample_step = max(1, int(round(self.fps / TEAM_SAMPLE_PER_SECOND)))

    def _start_sound(self, at=0.0):
        kind = self.spec["kind"]
        if kind in ("camera", "phone"):
            mic = (self.settings["mic"] or "").strip()
            if not mic:
                self.note("No microphone chosen: whistles and the crowd are not heard, so free "
                          "kicks, fouls and goals are rarely found. Choose one under Microphone "
                          "(it is used at once, the match goes on).")
                return
            if sys.platform == "win32":
                args = ["-f", "dshow", "-i", mic if mic.startswith("audio=") else f"audio={mic}"]
            elif sys.platform == "darwin":
                args = ["-f", "avfoundation", "-i", mic]
            else:
                args = ["-f", "pulse", "-i", mic]
        else:
            args = ["-i", self.spec["url"] if kind == "url" else str(self.spec["path"])]
        self.sound = SoundTrack(args, lambda: self.clock, self.source.live,
                                at if self.source.live else float(self.settings["start"]),
                                self._sound_chunk)
        self.sound.start()

    def set_mic(self, mic):
        """The operator chose (or changed) the microphone while the match
        runs: it is listened to from now on."""
        if self.spec["kind"] not in ("camera", "phone"):
            raise ValueError("A video or stream brings its own sound.")
        mic = (mic or "").strip()
        with self.say_lock:             # not in the middle of a look at the match
            if mic == (self.settings["mic"] or "").strip() and self.sound is not None:
                return
            self.settings["mic"] = mic
            old, self.sound = self.sound, None
            if old is not None:
                old.close()
            self.cue_counts = {"whistle": 0, "crowd_roar": 0}
            if self.source is None:
                return                  # still starting: _run opens it
            self._start_sound(at=self.clock)
        if mic:
            self.note(f"Listening to {mic} from now on.")

    def set_settings(self, changes):
        """Settings the operator changes while the match runs: the voice,
        the speaker, the boxes on the picture, the players needed. The
        frames analysed per second and the players model stay as they were
        at Start (the match's frame numbers are built on them). Returns the
        names of the settings changed."""
        changed = []
        voice, speaker = changes.get("voice"), changes.get("speaker")
        if voice is not None and voice not in ("edge", "mms", "off"):
            raise ValueError("unknown voice")
        if speaker is not None and speaker not in ("male", "female"):
            raise ValueError("unknown speaker")
        if voice is not None and voice != self.settings["voice"]:
            self.settings["voice"] = voice
            changed.append("voice")
        if speaker is not None and speaker != self.settings["speaker"]:
            self.settings["speaker"] = speaker
            changed.append("speaker")
        if ("voice" in changed or "speaker" in changed) and self.speaker is not None:
            self.speaker.set_voice(self.settings["voice"], self.settings["speaker"])
            self._prepare_voice()
        if "boxes" in changes and bool(changes["boxes"]) != bool(self.settings["boxes"]):
            self.settings["boxes"] = bool(changes["boxes"])
            changed.append("boxes")
        if "need_players" in changes:
            need = int(changes["need_players"])
            if need < 0 or need > 20:
                raise ValueError("players needed: 0 to 20")
            if need != int(self.settings["need_players"]):
                self.settings["need_players"] = need
                if self.watch is not None:
                    self.watch.need = need
                changed.append("need_players")
        return changed

    def _prepare_voice(self):
        """The general lines, made ahead while the voice is idle, so that
        a filler line is spoken at once (and the online voice is free for
        the lines that matter)."""
        if self.speaker is None:
            return
        texts = (["রেফারির বাঁশি, খেলা শুরু!", "শুরু হলো দ্বিতীয়ার্ধের খেলা!"]
                 + filler.NEUTRAL + filler.AFTER_GOAL + filler.CROWD
                 + self.templates.get("replay", []) + self.templates.get("replay_goal", []))
        with self.lock:
            colours = [BENGALI_COLOUR_NAMES.get(c) for c in self.team_colours.values() if c]
        for colour in colours:
            if colour:
                texts += [t.format(team=colour) for t in
                          filler.KEEPING + filler.CHANGE + filler.AFTER_GOAL_TEAM]
        if self.shootouts or self.manual_shootout is not None:
            texts += filler.SHOOTOUT
        self.speaker.prepare(texts)
        self.speaker.prepare(self._button_lines(), first=True)

    def _button_lines(self):
        """What the operator's buttons and a goal can say next, for both
        teams: made first, so a press is answered at once."""
        with self.lock:
            colours = dict(self.team_colours)
        now = self.clock
        texts = []
        names = [player_identity.team_label(colours.get(t)) for t in ("team_a", "team_b")]
        if all(names):
            texts.append(f"খেলা শুরু! মুখোমুখি {names[0]} ও {names[1]}।")
        texts += ["রেফারির বাঁশি, শেষ হলো প্রথমার্ধের খেলা। " + self._score_text(),
                  "শেষ বাঁশি! খেলা শেষ। " + self._score_text()]
        for team in ("team_a", "team_b"):
            if not colours.get(team):
                continue
            match = self._light_match(team)
            base = {"frame": int(now * self.fps), "time": round(now, 2), "players": [],
                    "confidence": 1.0, "source": "operator", "team": team,
                    "team_colour": colours[team], "minute": self.minute(now)}
            for action, kind in OPERATOR_TEMPLATES.items():
                texts += self._texts(dict(base, type=action, template_type=kind), match)
            # The next goal of this team, with the score after it.
            score = dict(self.score)
            score[team] += 1
            goal = dict(base, type="goal", score=f"{score['team_a']}-{score['team_b']}",
                        side="home" if team == "team_a" else "away")
            for kind in ("goal_celebration", "penalty_goal"):
                texts += [t for t in self._texts(dict(goal, template_type=kind), match)
                          if "মিনিটে" not in t]
        home, away = self.board.score
        texts += self._board_goal_texts((home + 1, away)) + self._board_goal_texts((home, away + 1))
        return texts

    def _sound_chunk(self, at, data):
        self.publish_bytes(b"\x02" + struct.pack("<d", at) + data)

    # -- every frame ---------------------------------------------------

    def _probe_people_model(self, frame):
        """The football model finds nobody on close phone footage; the COCO
        model does. Decided on the first frames."""
        size = int(self.settings["image_size"])
        for model, key in ((self.people_model, "ours"), (self.coco, "theirs")):
            found = model.predict(frame, imgsz=size, conf=0.35, device=self.device,
                                  classes=self.people_classes_fn(model), verbose=False,
                                  **self.precision)[0]
            self.probe[key] += len(found.boxes)
        self.probe["frames"] += 1
        if self.probe["frames"] < 8:
            return
        if self.probe["ours"] < 0.4 * self.probe["theirs"]:
            self.people_model = self.coco
            self.people_classes = self.people_classes_fn(self.coco)
            self.id_base = self.top_id    # its tracker counts from 1 again
            self.note("The football detector finds too few players on this camera: "
                      "using the general model for people (the ball still comes from the football model).")
        self.probe = self.coco = None

    def _restart_people_model(self):
        """A new camera 1: its own tracker state, and the football or the
        general model chosen again on its first frames (the old camera's
        choice, made on a wall or a face, does not hold for a pitch)."""
        from ultralytics import YOLO

        self.fresh_camera = False
        path, coco_path, is_football_model = self.people_paths
        want = self.settings["people_model"]
        main = YOLO(str(path))
        self.coco, self.probe = None, None
        if want == "coco" and coco_path.exists():
            main = YOLO(str(coco_path))
        elif want == "auto" and is_football_model(main) and coco_path.exists():
            self.coco = YOLO(str(coco_path))
            self.probe = {"frames": 0, "ours": 0, "theirs": 0}
        self.people_model = main
        self.people_classes = self.people_classes_fn(main)

    def _start_tracks_over(self):
        """The picture is not the one before (another camera 1, or the
        phone turned and its picture changed size): the tracker and the
        camera-motion follower forget the old picture (comparing it with
        the new one would fail), the identity layer starts a new shot, and
        the ball is looked for afresh. The tracker's IDs go on from the
        highest so far, so no old ID is given to a new player."""
        predictor = getattr(self.people_model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            tracker.reset()
        self.id_base = self.top_id
        self.stable.camera.reset()
        self.selector, self.last_ball = None, None

    def _process(self, at, frame):
        index = max(self.last_frame + 1, int(round(at * self.fps)))
        self.last_frame = index
        height, width = frame.shape[:2]
        if self.fresh_camera:
            self._restart_people_model()
            self._start_tracks_over()
            self.board = board_reader.LiveScoreboard()
        elif self.frame_shape is not None and frame.shape[:2] != self.frame_shape:
            self._start_tracks_over()     # the phone was turned: a tall picture became wide, or back
        self.frame_shape = frame.shape[:2]
        if self.probe is not None:
            self._probe_people_model(frame)

        try:
            result = self._track_people(frame)
        except Exception as error:
            if not self.precision:
                raise
            # Half precision does not work here: full precision from now on.
            self.precision = {}
            self.note(f"Half precision failed ({type(error).__name__}); using full precision.")
            result = self._track_people(frame)
        detections = []
        boxes = result.boxes
        if boxes is not None and boxes.id is not None:
            for bbox, tracker_id, confidence, class_id in zip(
                    boxes.xyxy.cpu().tolist(), boxes.id.int().cpu().tolist(),
                    boxes.conf.cpu().tolist(), boxes.cls.int().cpu().tolist()):
                if not self.tp.validate_box(bbox, width, height)[0]:
                    continue
                x1, y1, x2, y2 = (int(v) for v in bbox)
                x1, x2 = max(0, min(x1, width - 1)), max(0, min(x2, width - 1))
                y1, y2 = max(0, min(y1, height - 1)), max(0, min(y2, height - 1))
                if x2 <= x1 or y2 <= y1:
                    continue
                tracker_id = int(tracker_id) + self.id_base
                self.top_id = max(self.top_id, tracker_id)
                detections.append((tracker_id, (x1, y1, x2, y2), float(confidence),
                                   self.people_model.names[int(class_id)]))

        keep, assignments, resolved = self.stable.process(
            index, frame, [d[0] for d in detections], [d[1] for d in detections],
            [d[2] for d in detections])
        warp, cut = self.stable.camera.last

        sample = self.frames_done % self.sample_step == 0
        kept_boxes = [detections[i][1] for i in keep]
        rows = []
        for position, (i, player_id) in enumerate(zip(keep, assignments)):
            tracker_id, box, _, class_name = detections[i]
            descriptor = None
            if sample and not self.overlaps_other(position, kept_boxes, 0.15):
                descriptor = extract_descriptor(frame, box)
            rows.append({"track_id": player_id, "tracker_id": tracker_id, "box": box,
                         "class": class_name, "descriptor": descriptor})
        for tracker_id, player_id in resolved.items():
            for row in self.pending_rows.pop(tracker_id, []):
                row["track_id"] = player_id if player_id is not None else -1
        for row in rows:
            if row["track_id"] is None:
                self.pending_rows[row["tracker_id"]].append(row)
        self.held.append((index, rows, sample, height))
        while self.held and self.held[0][0] < index - self.delay:
            self._commit(*self.held.popleft())

        ball = self._find_ball(index, frame, width, warp, cut)
        if self.frames_done % GRASS_EVERY == 0:
            top = grass_top(frame)
            with self.lock:
                self.grass_top[index] = top
        if self.settings["scoreboard"]:
            changes = self.board.feed(at, frame)
            if changes:
                with self.lock:
                    self.board_changes.extend(changes)
        # Every person found (also those the tracker does not keep): how tall.
        self.watch.frame(at, frame, [(d[1][3] - d[1][1]) / height for d in detections],
                         self.source.last_wall if self.source else None, ball is not None)
        self.frames_done += 1
        self.clock = at
        if self.display_live:
            self.overlay = (at, rows, ball, frame.shape[:2])   # drawn on the pictures shown next
        else:
            self._send_picture(at, frame, rows, ball)

    def _track_people(self, frame):
        return self.people_model.track(
            source=frame, tracker=str(TRACKER), persist=True,
            classes=self.people_classes, conf=self.tp.CONFIDENCE, iou=self.tp.NMS_IOU,
            imgsz=int(self.settings["image_size"]), device=self.device, verbose=False,
            **self.precision)[0]

    # -- the picture shown -----------------------------------------------

    def _show(self, at, frame):
        """From the camera's thread: the newest picture to show."""
        with self.display_cond:
            self.display_item = (at, frame)
            self.display_cond.notify()

    def _display_loop(self):
        """Sends the camera's picture to the browsers as it comes, from the
        moment the camera opens: also while the models load, and however
        slow the analysis is."""
        seen = None
        while not self.stopping.is_set():
            with self.display_cond:
                if self.display_item is seen:
                    self.display_cond.wait(0.5)
                item = self.display_item
            if item is None or item is seen:
                continue
            seen = item
            if self.cut:
                break                           # Stop: no picture after it
            at, frame = item
            boxes_at, rows, ball, size = self.overlay
            # (Boxes from a tall picture do not fit a wide one: the phone was turned.)
            if boxes_at is None or abs(at - boxes_at) > BOXES_KEEP_SECONDS or size != frame.shape[:2]:
                rows, ball = [], None
            self.shown_at = at
            try:
                self._send_picture(at, frame, rows, ball)
            except Exception as error:     # one bad picture must not stop the rest
                print("[live] a picture could not be sent:", error)

    # -- cameras 2 and 3 -----------------------------------------------

    def _start_other(self, number, spec):
        source = FrameSource(spec, OTHER_FPS, True)
        stop = threading.Event()
        self.others[number] = source
        self.other_stops[number] = stop
        self.other_errors.pop(number, None)
        threading.Thread(target=self._other_loop, args=(number, spec, source, stop),
                         daemon=True).start()

    def _stop_other(self, number):
        stop = self.other_stops.pop(number, None)
        if stop is not None:
            stop.set()
        source = self.others.pop(number, None)
        if source is not None:
            source.stopping.set()
        self.other_errors.pop(number, None)

    def _other_loop(self, number, spec, source=None, stop=None):
        """Cameras 2 and 3 are passed on to the browsers beside camera 1,
        and one of them may be on air. They are not analysed: the lines
        come from camera 1."""
        if source is None:
            source = FrameSource(spec, OTHER_FPS, True)
            self.others[number] = source
        stop = stop or threading.Event()
        name = source.describe()
        source.start()
        kind = bytes([PICTURE_KIND[number]])
        quiet = False
        while not self.stopping.is_set() and not stop.is_set():
            item = source.get()
            if item is None:
                if source.ended:
                    break
                # No pictures for a few seconds (a phone closed its camera):
                # say so, and off air, instead of a frozen picture.
                if (not quiet and source.live and source.last_wall is not None
                        and time.monotonic() - source.last_wall > QUIET_SECONDS):
                    quiet = True
                    back = ""
                    if self.on_air == number:
                        self.on_air = 1
                        back = " Camera 1 is on air."
                    limit = LOST_SECONDS[spec["kind"]]
                    self.note(f"Camera {number} ({name}) sends no pictures.{back} It comes back "
                              f"by itself if it films again within {limit:.0f} s.")
                    self.publish_json(self.stats())
                continue
            if quiet:
                quiet = False
                self.note(f"Camera {number} ({name}) is back.")
            frame = item[1]
            scale = min(1.0, OTHER_WIDTH / frame.shape[1])
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
            if ok:
                # On camera 1's clock, so the browsers show all of them equally late.
                now = self.shown_at if self.display_live else self.clock
                self.publish_bytes(kind + struct.pack("<d", now) + jpeg.tobytes())
        source.stopping.set()
        if not self.stopping.is_set() and not stop.is_set():
            self.other_errors[number] = source.error or "it stopped sending pictures"
            back = ""
            if self.on_air == number:
                self.on_air = 1
                back = " Camera 1 is on air now."
            self.note(f"Camera {number} ({name}) stopped: {self.other_errors[number]}"
                      f"{back} The match goes on with camera 1.")
            self.publish_json(self.stats())

    @staticmethod
    def _camera_rate(source):
        return round(source.rate, 1) if source is not None and source.live else None

    def _check_camera_speed(self):
        """Once, a few seconds into the match: a webcam that gives few
        pictures makes the picture slow whatever this PC does; say so and why."""
        for number, source in [(1, self.source), *sorted(self.others.items())]:
            if source is None or not source.live or source.spec["kind"] == "phone":
                continue
            rate = source.rate
            if 0 < rate < 14:
                mode = f" at {source.mode}" if source.mode else ""
                self.note(f"Camera {number} ({source.describe()}) gives only {rate:.0f} pictures "
                          f"a second{mode}, so its picture looks slow. Webcams slow down in poor "
                          "light; also try another USB port (not the same hub as another "
                          "camera) or close other programs using the camera.")

    # -- the operator changes the cameras while the match runs ----------

    def set_cameras(self, main, others, wait=8.0):
        """Camera 1 (main) and cameras 2 and 3 (others), changed during the
        match: only what changed is opened or closed, and the match clock
        goes on. A new camera 1 must send a picture first, or camera 1
        stays as it was."""
        others = list(others or [])
        if len(others) > MAX_CAMERAS - 1:
            raise ValueError(f"At most {MAX_CAMERAS} cameras.")
        with self.camera_lock:
            if self.stopping.is_set():
                raise ValueError("The match has ended.")
            if main is not None and not same_camera(main, self.spec):
                self._switch_camera_1(main, wait)
            old = list(self.other_specs)
            for number in range(2, 2 + max(len(old), len(others))):
                before = old[number - 2] if number - 2 < len(old) else None
                after = others[number - 2] if number - 2 < len(others) else None
                if before is not None and after is not None and same_camera(before, after):
                    continue
                if before is not None:
                    self._stop_other(number)
                if after is not None:
                    self._start_other(number, after)
                if self.on_air == number:
                    self.on_air = 1
            self.other_specs = others
            self.second_spec = others[0] if others else None
        self.publish_json(self.stats())

    def _switch_camera_1(self, spec, wait):
        old = self.source
        if old is None or not old.live or spec.get("kind") not in ("camera", "url", "phone"):
            raise ValueError("Camera 1 can only be changed to another camera during a live match.")
        new = FrameSource({**spec, "zero": old.zero}, self.fps, True)
        new.start()
        deadline = time.monotonic() + wait
        while new.last_wall is None and not new.ended and time.monotonic() < deadline:
            time.sleep(0.1)
        if new.last_wall is None:
            new.stopping.set()
            raise ValueError(f"{new.describe()} sent no picture: camera 1 stays "
                             f"{old.describe()}.")
        new.on_picture = self._show       # from now on its pictures are the ones shown
        self.spec, self.source = spec, new
        old.stopping.set()
        self.watch.restart()
        if hasattr(self, "people_paths"):
            self.fresh_camera = True
        self.note(f"Camera 1 is now {new.describe()}.")
        if self.state == "running":
            self._status(f"Live: {new.describe()}")

    def put_on_air(self, number):
        """The operator's choice of what viewers and the stream see."""
        try:
            number = int(number)
        except (TypeError, ValueError):
            raise ValueError("Which camera?")
        if not 1 <= number <= 1 + len(self.other_specs):
            raise ValueError(f"There is no camera {number} in this match.")
        if number in self.other_errors:
            raise ValueError(f"Camera {number} has stopped: {self.other_errors[number]}")
        self.on_air = number
        self.publish_json(self.stats())

    # -- is there a match to talk about? ---------------------------------

    def picture_state(self):
        if self.frames_done == 0:
            return "none"
        return self.watch.state(time.monotonic())

    def _watch_picture(self, now):
        """Opens and closes the stretches nothing is said about."""
        state = self.picture_state()
        if state == self.picture:
            return state
        if self.picture == "ok":
            # "empty" is only known after EMPTY seconds of it.
            back = PictureWatch.EMPTY if state == "empty" else 0.0
            self.blind.append([max(0.0, now - back), None])
        elif state == "ok":
            for stretch in self.blind:
                if stretch[1] is None:
                    stretch[1] = now
        self.picture = state
        self.publish_json(self.stats())
        return state

    def _commit(self, index, rows, sample, height):
        from identify_teams import DETECTOR_ROLES, MAX_SAMPLES_PER_PLAYER, ROLE_MAX_HEIGHT

        good = [r for r in rows if r["track_id"] is not None and r["track_id"] >= 0]
        with self.lock:
            self.tracks[index] = [(r["track_id"], r["box"]) for r in good]
            for row in good:
                box = row["box"]
                if row["class"] in DETECTOR_ROLES and box[3] - box[1] <= ROLE_MAX_HEIGHT * height:
                    self.role_votes[row["track_id"]][row["class"]] += 1
            if sample and good:
                ids, boxes, descriptors = [], [], []
                for row in good:
                    descriptor = row["descriptor"]
                    if descriptor is not None and \
                            self.sample_count[row["track_id"]] >= MAX_SAMPLES_PER_PLAYER:
                        descriptor = None
                    if descriptor is not None:
                        self.sample_count[row["track_id"]] += 1
                        self._quick_vote(row["track_id"], descriptor)
                    ids.append(row["track_id"])
                    boxes.append(row["box"])
                    descriptors.append(descriptor)
                self.samples.append((ids, boxes, descriptors))
                if len(self.samples) > MAX_TEAM_SAMPLES:
                    old_ids, _, old_descriptors = self.samples.popleft()
                    for player_id, descriptor in zip(old_ids, old_descriptors):
                        if descriptor is not None:
                            self.sample_count[player_id] -= 1

    def _quick_vote(self, track_id, descriptor):
        """A player not in the last team fit (new since, e.g. after a camera
        cut) gets a team from its kit at once, by the fitted colours, so
        the ball's team is known before the next refit (under self.lock)."""
        if self.classifier is None or track_id in self.teams:
            return
        label = self.classifier.predict(descriptor)[0]
        if label in ("team_a", "team_b"):
            self.quick_votes[track_id][label] += 1
            while len(self.quick_votes) > MAX_QUICK_VOTES:
                del self.quick_votes[next(iter(self.quick_votes))]

    def _flush_tracks(self):
        for tracker_id, player_id in self.stable.flush().items():
            for row in self.pending_rows.pop(tracker_id, []):
                row["track_id"] = player_id if player_id is not None else -1
        while self.held:
            self._commit(*self.held.popleft())

    def _find_ball(self, index, frame, width, warp, cut):
        bt = self.bt
        result = self.ball_model.predict(
            frame, classes=[self.ball_id], conf=bt.CONFIDENCE,
            imgsz=int(self.settings["ball_image_size"]), device=self.device, verbose=False,
            **self.precision)[0]
        candidates = [(*box, conf) for box, conf in zip(result.boxes.xywh.cpu().tolist(),
                                                        result.boxes.conf.cpu().tolist())]
        if self.selector is None:
            self.selector = bt.BallSelector(width)
        if cut or warp is None:
            self.scene, self.cumulative = self.scene + 1, np.eye(3)[:2]
        else:
            self.cumulative = bt.compose(self.cumulative, warp)
        self.to_frame[index] = self.cumulative
        for old in [f for f in self.to_frame if f < index - 4 * bt.MAX_GAP]:
            del self.to_frame[old]
        ball = self.selector.update(candidates, warp, cut)
        if ball is None:
            return None
        x, y, _ = ball

        def still(px, py, frame_index):
            sx, sy = bt.warp_points([[px, py]], bt.invert(self.to_frame[frame_index]))[0]
            return float(sx), float(sy)

        with self.lock:
            last = self.last_ball
            if last and last[3] == self.scene and 1 < index - last[0] <= bt.MAX_GAP + 1:
                gap = index - last[0]
                for between in sorted(f for f in self.to_frame if last[0] < f < index):
                    share = (between - last[0]) / gap
                    bx, by = last[1] + share * (x - last[1]), last[2] + share * (y - last[2])
                    self.ball[between] = (bx, by, *still(bx, by, between), self.scene)
            self.ball[index] = (float(x), float(y), *still(x, y, index), self.scene)
            self.ball_detected.add(index)
        self.last_ball = (index, float(x), float(y), self.scene)
        return float(x), float(y)

    COLOUR_BGR = {
        "red": (40, 40, 230), "orange": (0, 140, 255), "yellow": (0, 220, 255),
        "green": (60, 170, 60), "sky blue": (235, 190, 110), "blue": (220, 90, 30),
        "purple": (170, 60, 150), "pink": (180, 120, 255), "white": (245, 245, 245),
        "grey": (150, 150, 150), "black": (30, 30, 30),
    }

    def _send_picture(self, at, frame, rows, ball):
        scale = min(1.0, STREAM_WIDTH / frame.shape[1])
        picture = frame if scale == 1.0 else cv2.resize(
            frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        if self.settings["boxes"]:
            if scale == 1.0:
                picture = picture.copy()
            for row in rows:
                info = self.teams.get(row["track_id"]) or {}
                colour = self.COLOUR_BGR.get(info.get("team_colour"), (200, 200, 200))
                x1, y1, x2, y2 = (int(v * scale) for v in row["box"])
                cv2.rectangle(picture, (x1, y1), (x2, y2), (0, 0, 0), 3)
                cv2.rectangle(picture, (x1, y1), (x2, y2), colour, 1)
                if info.get("role") == "referee":
                    cv2.putText(picture, "REF", (x1, max(12, y1 - 4)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
            if ball is not None:
                centre = (int(ball[0] * scale), int(ball[1] * scale))
                cv2.circle(picture, centre, 9, (0, 0, 0), 3)
                cv2.circle(picture, centre, 9, (0, 255, 255), 1)
        ok, jpeg = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, STREAM_QUALITY])
        if ok:
            self.publish_bytes(b"\x01" + struct.pack("<d", at) + jpeg.tobytes())

    # -- match clock ---------------------------------------------------

    def silent(self, seconds):
        """Nothing is said before kick-off, in a break or after full time."""
        if self.kickoff is not None and seconds < self.kickoff:
            return True
        if self.full_time is not None and seconds >= self.full_time:
            return True
        return any(start <= seconds and (end is None or seconds <= end)
                   for start, end in self.pauses + self.blind)

    def in_shootout(self, seconds):
        return any(start <= seconds <= end for start, end in self.shootouts)

    def minute(self, seconds):
        if self.second_half is not None and seconds >= self.second_half:
            return 45 + int((seconds - self.second_half) // 60) + 1
        start = self.kickoff if self.kickoff is not None else float(self.settings["start"])
        return int(max(0.0, seconds - start) // 60) + 1

    def waiting(self):
        """Cameras set up, match not kicked off: nothing is said yet."""
        return bool(self.settings["wait_kickoff"]) and self.kickoff is None

    def phase(self):
        now = self.clock
        if self.waiting():
            return "before"
        if self.picture != "ok":
            return "hold"
        if self.full_time is not None and now >= self.full_time:
            return "full_time"
        if self.kickoff is not None and now < self.kickoff:
            return "before"
        if any(start <= now and (end is None or now <= end) for start, end in self.pauses):
            return "break"
        if self.in_shootout(now):
            return "shootout"
        return "play"

    # -- teams ---------------------------------------------------------

    def _refit_teams(self, now):
        from identify_teams import MIN_ROLE_VOTES, ROLE_SHARE, identify_teams
        from team_identification import MIN_SAMPLES, TEAM_LABELS

        with self.lock:
            samples = list(self.samples)
            votes = {tid: Counter(v) for tid, v in self.role_votes.items()}
        count = sum(1 for _, _, ds in samples for d in ds if d is not None)
        if count < max(MIN_SAMPLES, FIRST_FIT_SAMPLES if self.classifier is None else 0):
            return
        if self.last_fit is not None and (now - self.last_fit < TEAM_REFIT_SECONDS
                                          or count == self.descriptors_at_fit):
            return
        roles = {}
        for track_id, counts in votes.items():
            role, most = counts.most_common(1)[0]
            if most >= MIN_ROLE_VOTES and most >= ROLE_SHARE * sum(counts.values()):
                roles[track_id] = role
        try:
            classifier, decisions = identify_teams(samples, roles)
        except ValueError:
            return
        # k-means names its two groups in any order: keep "team_a" the
        # team it was at the last fit.
        if self.classifier is not None:
            old, new = self.classifier.centres, classifier.centres
            same = np.linalg.norm(old[0] - new[0]) + np.linalg.norm(old[1] - new[1])
            swapped = np.linalg.norm(old[0] - new[1]) + np.linalg.norm(old[1] - new[0])
            if swapped < same:
                a, b = TEAM_LABELS
                flip = {a: b, b: a}
                classifier.centres = new[::-1].copy()
                classifier.colours = {flip[t]: c for t, c in classifier.colours.items()}
                for decision in decisions.values():
                    if decision["team"] in flip:
                        decision["team"] = flip[decision["team"]]
        colours = {**self._steady_names(classifier.colours), **self.colour_overrides}
        for decision in decisions.values():
            if decision["role"] == "player" and decision["team"] in colours:
                decision["team_colour"] = colours[decision["team"]]
                decision["team_colour_bn"] = BENGALI_COLOUR_NAMES.get(colours[decision["team"]])
        with self.lock:
            before = dict(self.team_colours)
            self.classifier = classifier
            self.teams.update(decisions)
            for track_id in decisions:
                self.quick_votes.pop(track_id, None)
            self.team_colours = {t: c for t, c in colours.items() if c}
            # Players no longer in view keep their team: and its name of now.
            for decision in self.teams.values():
                colour = self.team_colours.get(decision.get("team"))
                if colour and decision.get("role") == "player":
                    decision["team_colour"] = colour
                    decision["team_colour_bn"] = BENGALI_COLOUR_NAMES.get(colour)
            changed = self.team_colours != before
        self.last_fit, self.descriptors_at_fit = now, count
        if changed:
            self._prepare_voice()

    def _steady_names(self, found):
        """The kit names to use after a refit. A team keeps the name it has
        (camera colours drift: the same orange kit comes out red or orange
        from one fit to the next, a white one sky blue): a new name only
        when it came out NAME_CHANGE_FITS fits in a row and is not a near
        colour of the old one."""
        names = {}
        for team, colour in found.items():
            old = self.team_colours.get(team)
            if old is None or colour is None or colour == old:
                self.name_votes.pop(team, None)
                names[team] = colour or old
                continue
            if frozenset((old, colour)) in NEAR_COLOURS:
                self.name_votes.pop(team, None)
                names[team] = old
                continue
            candidate, times = self.name_votes.get(team, (None, 0))
            times = times + 1 if candidate == colour else 1
            self.name_votes[team] = (colour, times)
            if times >= NAME_CHANGE_FITS:
                self.name_votes.pop(team, None)
                names[team] = colour
            else:
                names[team] = old
        values = [c for c in names.values() if c]
        if len(values) == 2 and values[0] == values[1]:
            return dict(found)          # both would be called the same: the fresh names
        return names

    def set_colour(self, team, colour):
        if colour not in BENGALI_COLOUR_NAMES or team not in ("team_a", "team_b"):
            raise ValueError("unknown team or colour")
        with self.lock:
            self.colour_overrides[team] = colour
            self.team_colours[team] = colour
            for decision in self.teams.values():
                if decision.get("team") == team and decision.get("role") == "player":
                    decision["team_colour"] = colour
                    decision["team_colour_bn"] = BENGALI_COLOUR_NAMES[colour]
        self._prepare_voice()

    # -- every TICK ----------------------------------------------------

    def _analyse_loop(self):
        while not self.stopping.wait(TICK):
            try:
                self._tick()
            except Exception as error:
                traceback.print_exc()
                self.note(f"One look at the match failed ({type(error).__name__}: {error}).")

    def _snapshot(self, now):
        first = int(max(0.0, now - WINDOW) * self.fps)
        with self.lock:
            # Old frames are dropped so a full match stays small in memory.
            for store in (self.tracks, self.ball, self.grass_top):
                for frame in [f for f in store if f < first]:
                    del store[frame]
            self.ball_detected = {f for f in self.ball_detected if f >= first}
            teams = {tid: dict(d) for tid, d in self.teams.items()}
            for tid, votes in self.quick_votes.items():
                if tid in teams or not votes:
                    continue
                label, count = votes.most_common(1)[0]
                if count >= QUICK_VOTES and count >= 0.75 * sum(votes.values()):
                    teams[tid] = {"team": label, "role": "player", "quick": True,
                                  "team_colour": self.team_colours.get(label)}
            match = rules.MatchData(
                fps=self.fps, tracks=dict(self.tracks),
                teams=teams,
                ball=dict(self.ball), team_colours=dict(self.team_colours),
                ball_detected=set(self.ball_detected))
        return match, first / self.fps

    def _tick(self, final=False):
        with self.say_lock:
            self._look(final)

    def _look(self, final):
        now = self.clock
        # A change of the score is said whatever the camera shows just then
        # (the broadcast cuts to the crowd after a goal).
        self._board_goals(now)
        if self._watch_picture(now) != "ok" or self.frames_done == 0 or self.cut:
            return                      # no match in the picture: nothing is said
        if self.waiting():
            return                      # cameras set up, not kicked off yet
        self._refit_teams(now)
        match, window_start = self._snapshot(now)
        cues = []
        if self.sound is not None:
            if self.sound.error and self.sound.error not in self.notes:
                self.note(self.sound.error)
            cues = self.sound.cues(now)
            for kind in self.cue_counts:
                self.cue_counts[kind] = sum(c["type"] == kind for c in cues)
            cues = [c for c in cues if c["time"] >= window_start]

        def make(frame, kind, players, confidence, source):
            return rules._event(match, frame, kind, players, confidence, source, 0)

        events = rules.events_from_rules(match, 0, None)
        # How fast the players move, second by second: penalties, a
        # shootout and set pieces are told from their waiting.
        speed = penalty_kicks.player_speed(match)
        # A wait that reaches the newest tracks is still going on: the
        # kick has not been taken yet.
        known_until = len(speed) - 1 - penalty_kicks.STILL_BRIDGE_SECONDS - 1
        if self.settings["penalties"]:
            events += self._set_pieces(match, speed, known_until, make)
        if self.sound is not None and self.sound.samples:
            # A still ball is a free kick only if the referee blew: a wrong
            # "free kick!" is worse than saying nothing.
            whistles = [c["time"] for c in cues if c["type"] == "whistle"]
            events = [e for e in events if e["type"] not in audio_events.NEEDS_WHISTLE or any(
                e["time"] + audio_events.NEEDS_WHISTLE[e["type"]][0] <= w
                <= e["time"] + audio_events.NEEDS_WHISTLE[e["type"]][1] for w in whistles)]
        penalties = []
        if self.settings["penalties"]:
            def no_kick(seconds):
                return self.silent(seconds) or seconds > known_until

            kicks, shootouts = penalty_kicks.find(match, cues, no_kick)
            if self.manual_shootout is not None:
                # The operator said it is a shootout: every long wait ends in a kick.
                kicks = [(at, "shootout_kick") for at, _ in kicks]
                kicks += [(end, "shootout_kick")
                          for _, end in penalty_kicks.still_stretches(
                              speed, shortest=penalty_kicks.QUICK_WAIT_SECONDS, bridge=0)
                          if self.manual_shootout <= end <= known_until
                          and all(abs(end - at) > 5 for at, _ in kicks)]
            penalties = [make(int(s * self.fps), kind, [], 0.7, "stillness") for s, kind in kicks]
            penalties += [make(int(start * self.fps), "shootout_start", [], 0.7, "stillness")
                          for start, _ in shootouts]
            for start, end in shootouts:
                known = next((s for s in self.shootouts if s[0] <= end and start <= s[1]), None)
                if known:
                    known[0], known[1] = min(known[0], start), max(known[1], end)
                else:
                    self.shootouts.append([start, end])

        def quiet(seconds):
            return self.silent(seconds) or self.in_shootout(seconds)

        if cues:
            goals = [g for g in audio_events.goals_from_sound(match, cues, make)
                     if not quiet(g["time"])]
            if goals:
                after = rules.AFTER_GOAL_SECONDS
                events = [e for e in events if not any(
                    0 <= e["time"] - g["time"] <= after for g in goals)] + goals
        events = [e for e in rules.add_play_events(match, events, 0, getattr(self, "frame_shape", None))
                  if e["type"] != "match_intro"]
        if cues:
            # (the penalties count as said, so a kick's roar is not a second line)
            events += audio_events.events_from_sound(
                match, events + penalties, cues, rules.find_touches(match), make)
        events = rules.add_possession_spells(match, sorted(events, key=lambda e: e["frame"]), 0)
        events = [e for e in events if not quiet(e["time"])] + penalties

        if not self.intro_said and len(match.team_colours) >= 2 and not self.silent(now):
            intro = make(int(now * self.fps), "match_intro", [], 1.0, "teams")
            teams = sorted(match.team_colours)[:2]
            intro.update(team=teams[0], opponent=teams[1],
                         team_colour=match.team_colours[teams[0]],
                         opponent_colour=match.team_colours[teams[1]])
            self.intro_said = True
            self._say(intro, match, now)

        for event in sorted(events, key=lambda e: e["time"]):
            kind, at = event["type"], event["time"]
            settle = 0.0 if final else SETTLE.get(kind, DEFAULT_SETTLE)
            if at > now - settle:
                continue
            if now - at > SETTLE.get(kind, DEFAULT_SETTLE) + MAX_LATE.get(kind, DEFAULT_MAX_LATE):
                continue
            if window_start > 0 and at < window_start + WINDOW_EDGE and kind != "shootout_start":
                continue
            if self.settings["wait_kickoff"] and self.kickoff is not None and at < self.kickoff:
                continue                # before the kick-off: the cameras were being set up
            same = SAME_EVENT.get(kind, DEFAULT_SAME_EVENT)
            if any(e["type"] == kind and abs(e["time"] - at) <= same for e in self.events):
                continue
            if kind in PLAY_TYPES:
                if any(abs(l["time"] - at) < PLAY_GAP for l in self.lines):
                    continue
                if self.lines and now - self.lines[-1]["said_at"] < PLAY_GAP:
                    continue
            if kind in ("penalty_kick", "freekick", "throw_in") and self.last_goal is not None \
                    and self.last_goal[0] >= at - 2.0:
                continue                # the goal that came from it was said already
            if kind in RESTARTS and self.last_goal is not None \
                    and 0 <= at - self.last_goal[0] <= SET_PIECE_AFTER_GOAL_SECONDS:
                continue                # after a goal: celebration, replays, then the kick-off
            if self._in_replay(at, now):
                continue                # the broadcast shows a moment again
            if kind == "goal":
                self._count_goal(event)
            self._say(event, match, now)

        if self._replay_line(now):
            return
        if self.settings["filler"] and not final:
            self._fill_silence(match, now)

    def _replays(self, now):
        """[start, end] of the stretches the scoreboard was out of view
        long enough to be a replay (end: now while it goes on)."""
        found = []
        for start, end in list(self.board.hidden):
            end = now if end is None else end
            if REPLAY_SECONDS <= end - start <= REPLAY_LONGEST:
                found.append((start, end))
        return found

    def _in_replay(self, seconds, now):
        return any(start - 0.5 <= seconds <= end + 0.5 for start, end in self._replays(now))

    def _replay_line(self, now):
        """A replay began (the scoreboard went out of view): said once.
        True while it goes on (no filler line over it)."""
        if not self.board.found or not self.board.hidden:
            return False
        start, end = self.board.hidden[-1]
        if end is not None or now - start < REPLAY_SECONDS or now - start > REPLAY_LONGEST:
            return False
        if self.replay_said is not None and self.replay_said >= start:
            return True                 # said already; no filler over the replay either
        self.replay_said = now
        if self.lines and now - self.lines[-1]["said_at"] < 2.0:
            return True                 # something was just said: no replay line on top of it
        goal = self.last_goal is not None and 0 <= start - self.last_goal[0] <= REPLAY_AFTER_GOAL
        event = {"frame": int(now * self.fps), "time": round(now, 2), "type": "replay",
                 "template_type": "replay_goal" if goal else "replay", "players": [],
                 "confidence": 0.8, "source": "scoreboard"}
        self._say(event, self._light_match(), now)
        return True

    def _set_pieces(self, match, speed, known_until, make):
        """Free kicks from the picture alone: everybody stood still, then
        play went on (penalty_kicks.set_pieces). Not in or near a
        shootout, and not as the players wait for the kick-off after a
        goal."""
        def quiet(seconds):
            return (self.silent(seconds) or seconds > known_until
                    or any(start - SET_PIECE_SHOOTOUT_SECONDS <= seconds <= end
                           for start, end in self.shootouts)
                    or (self.last_goal is not None
                        and 0 <= seconds - self.last_goal[0] <= SET_PIECE_AFTER_GOAL_SECONDS))

        found = []
        for seconds in penalty_kicks.set_pieces(speed, quiet):
            penalty = self.penalty_for
            if penalty is not None and 0 <= seconds - penalty[0] <= PENALTY_SECONDS and (
                    penalty[2] is None or abs(seconds - penalty[2]) <= 3.0):
                # The operator gave a penalty: the next wait-then-kick is it.
                penalty[2] = seconds
                event = make(int(seconds * self.fps), "penalty_kick", [], 0.6, "stillness")
                event["team"], event["team_colour"] = penalty[1], match.team_colours.get(penalty[1])
                found.append(event)
                continue
            kind, team = self._restart_kind(match, seconds)
            if kind == "throw_in":
                event = make(int(seconds * self.fps), "throw_in", [], 0.4, "stillness")
                event["template_type"] = "throw_in_restart"
            else:
                event = make(int(seconds * self.fps), "freekick", [], 0.4, "stillness")
                # A player went down just before play stopped: a foul.
                fouled = any(e["type"] == "player_down"
                             and 0 <= seconds - e["time"] <= FOUL_BEFORE_RESTART_SECONDS
                             for e in self.events)
                event["template_type"] = "foul_restart" if fouled else "freekick_restart"
            if team and match.team_colours.get(team):
                event["team"], event["team_colour"] = team, match.team_colours[team]
            found.append(event)
        return found

    def _restart_kind(self, match, seconds):
        """How play restarted after everybody stood still: ("throw_in",
        team) when the ball was at a touchline (wide shot: at the top of
        the grass, or the bottom of the picture), else ("freekick", team).
        team: the team of the player at the ball as play went on, or None."""
        fps = self.fps
        height = float((getattr(self, "frame_shape", None) or (720, 1280))[0])
        first = int((seconds - RESTART_LOOK_BEFORE) * fps)
        last = int((seconds + RESTART_LOOK_AFTER) * fps)
        with self.lock:
            tops = dict(self.grass_top)
        near = seen = 0
        votes = Counter()
        for frame in range(first, last + 1):
            if frame not in match.ball_detected or frame not in match.ball:
                continue
            x, y = match.ball[frame][:2]
            players = match.players(frame)
            heights = [(b[3] - b[1]) / height for _, b in players]
            if heights and float(np.median(heights)) > WIDE_SHOT_HEIGHT:
                continue                 # a close-up: the picture's edge is not the touchline
            top = next((tops[f] for f in sorted(tops, key=lambda f: abs(f - frame))
                        if abs(f - frame) <= 3 * GRASS_EVERY), None)
            if top is None:
                continue
            seen += 1
            share = y / height
            if share <= top + THROW_IN_EDGE or share >= 1.0 - THROW_IN_EDGE:
                near += 1
            holder = rules.ball_holder(match, frame)
            if holder is not None and match.team(holder) in ("team_a", "team_b"):
                votes[match.team(holder)] += 1
        kind = "throw_in" if seen >= 2 and near >= THROW_IN_SHARE * seen else "freekick"
        team = None
        if votes:
            team, count = votes.most_common(1)[0]
            if count < 0.7 * sum(votes.values()):
                team = None
        return kind, team

    def _count_goal(self, event):
        team = event.get("team")
        self.last_goal = (event["time"], team)
        if team in self.score:
            self.score[team] += 1
            event["score"] = f"{self.score['team_a']}-{self.score['team_b']}"
            event["side"] = "home" if team == "team_a" else "away"
        self._prepare_voice()            # the next goal's score sentence

    # -- the scoreboard --------------------------------------------------

    def _board_goals(self, now):
        with self.lock:
            changes, self.board_changes = self.board_changes, []
        if self.board.found and not self.board_told:
            self.board_told = True
            self.note("Scoreboard found on the picture: goals are counted from its score. "
                      "If a goal goes to the wrong team, press Goal for the right one.")
        for change in changes:
            if self.cut or self.waiting():
                continue                # not kicked off yet: nothing is said
            self._board_goal(change, now)

    def _board_goal(self, change, now):
        """One change of the score on the scoreboard: a goal. Not counted
        again when the Goal button (or the crowd) gave it just before. The
        board's sides are only known once the operator's Goal, a penalty
        or the board's colours tie one to a team; until then the line names
        no team and says the score as the board shows it."""
        side, at = change["side"], change["time"]
        earlier = next((e for e in reversed(self.events) if e["type"] == "goal"
                        and e.get("board") is None and e.get("team") in self.score
                        and 0 <= at - e["time"] <= BOARD_LINK_SECONDS), None)
        if earlier is not None:
            earlier["board"] = side
            self._learn_side(side, earlier["team"])
            return
        match, _ = self._snapshot(now)
        team, sure = self._board_team(change, match)
        event = {"frame": int(at * self.fps), "time": round(at, 2), "type": "goal",
                 "players": [], "confidence": 0.95 if sure else 0.7, "source": "scoreboard",
                 "board": side, "team_sure": sure}
        if team:
            event.update(team=team, team_colour=match.team_colours.get(team))
        penalty = self.penalty_for
        from_penalty = (penalty is not None and team == penalty[1]
                        and 0 <= at - penalty[0] <= PENALTY_SECONDS)
        if from_penalty:
            self.penalty_for = None
        self._count_goal(event)
        self.board_goal = event
        text = None
        if team and sure:
            event["template_type"] = "penalty_goal" if from_penalty else "goal_celebration"
        else:
            text = self._pick(self._board_goal_texts(change["score"]))
        self._say(event, self._light_match(), now, text)

    def _board_goal_texts(self, score):
        ending = (f" স্কোরবোর্ডে এখন {player_identity.bengali_number(score[0])}-"
                  f"{player_identity.bengali_number(score[1])}।")
        return [t + ending for t in self.templates.get("goal_board", [])]

    def _board_team(self, change, match):
        """(team, sure) for the side of the board that changed."""
        side = change["side"]
        if side in self.board_sides:
            return self.board_sides[side], True
        penalty = self.penalty_for
        if penalty is not None and 0 <= change["time"] - penalty[0] <= PENALTY_SECONDS:
            self._learn_side(side, penalty[1])
            return penalty[1], True
        mapping = rules.scoring_teams(match, [change])
        if mapping.get(side) in self.score:
            self._learn_side(side, mapping[side])
            return mapping[side], True
        # A guess: the team given a corner or a free kick just before, or
        # the team on the ball.
        buttons = [e for e in self.events if e.get("source") == "operator"
                   and e["type"] in ("corner_kick", "freekick") and e.get("team") in self.score
                   and 0 <= change["time"] - e["time"] <= BUTTON_TEAM_SECONDS]
        if buttons:
            return buttons[-1]["team"], False
        # Nothing to go by: the board's left side is taken to be the first
        # team (the Goal button corrects it).
        return (self._ball_team_near(match, change["time"], seconds=20.0)
                or ("team_a" if side == "home" else "team_b")), False

    def _learn_side(self, side, team):
        if team not in ("team_a", "team_b"):
            return
        other_side = "away" if side == "home" else "home"
        self.board_sides = {side: team,
                            other_side: "team_b" if team == "team_a" else "team_a"}

    def _board_goal_fixed(self, event, now):
        """The operator pressed Goal soon after a goal from the scoreboard:
        the same goal. Its team is now known (and moved if it was given to
        the other one). The line to say ("" for none), or None when there
        was no such goal."""
        recent = self.board_goal
        if recent is None or recent.get("confirmed") or \
                not 0 <= now - recent["time"] <= BOARD_LINK_SECONDS:
            return None
        team = event["team"]
        recent["confirmed"] = True
        self._learn_side(recent["board"], team)
        event["board"] = recent["board"]
        name = self._team_words(team)
        if recent.get("team") == team:
            event["type"] = "goal_confirmed"
            if recent.get("team_sure"):
                self.note("That goal was already counted from the scoreboard.")
                return ""
            return f"{name}ের গোল! " + self._score_text()
        old = recent.get("team")
        if old in self.score and self.score[old] > 0:
            self.score[old] -= 1
        self.score[team] += 1
        recent["team"] = team
        event["type"] = "goal_fixed"
        self.last_goal = (recent["time"], team)
        self._prepare_voice()
        return f"গোলটি করেছে {name}! " + self._score_text()

    def _team_words(self, team):
        """"লাল জার্সির দল", or the first/second team before kits are known."""
        with self.lock:
            colour = self.team_colours.get(team)
        if colour:
            return player_identity.team_label(colour)
        return "প্রথম দল" if team == "team_a" else "দ্বিতীয় দল"

    def _ball_team_near(self, match, now, seconds=None):
        """The team on the ball in the last few seconds, from the player
        nearest the ball in each frame it was seen (looser than a touch,
        which needs the ball at one player's feet): None when unclear."""
        votes = Counter()
        first = int((now - (seconds or filler.LOOK_BACK)) * self.fps)
        last = int(now * self.fps)
        for frame in match.ball_detected:
            if frame < first or frame > last or frame not in match.ball:
                continue
            bx, by = match.ball[frame][:2]
            best = None
            for tid, box in match.players(frame):
                team = match.team(tid)
                if team not in ("team_a", "team_b"):
                    continue
                tall = max(box[3] - box[1], 1)
                distance = np.hypot(bx - (box[0] + box[2]) / 2, by - box[3]) / tall
                if distance <= NEAR_BALL_HEIGHTS and (best is None or distance < best[0]):
                    best = (distance, team)
            if best:
                votes[best[1]] += 1
        if sum(votes.values()) < max(3, NEAR_BALL_SECONDS * self.fps):
            return None
        team, count = votes.most_common(1)[0]
        return team if count >= NEAR_BALL_SHARE * sum(votes.values()) else None

    def _fill_silence(self, match, now):
        """fill_commentary.py, live: a short line when nothing was said
        for a while. What it is about follows the moment: the shootout,
        the minute after a goal, the crowd when the camera shows the
        stands, the team on the ball; a general line only when nothing
        is known, and those less often (NEUTRAL_SILENCE)."""
        if self.silent(now) or (self.kickoff is None and not self.lines and now < 5):
            return
        last = self.lines[-1]["said_at"] if self.lines else float(self.settings["start"])
        shootout = self.in_shootout(now)
        if not shootout and any(now > end for _, end in self.shootouts):
            return                      # after the shootout: the match is over
        if now - last < (filler.SHOOTOUT_EVERY if shootout else filler.MAX_SILENCE):
            return
        recent = [l["text"] for l in self.lines[-filler.RECENT_LINES:]]
        colours = {t: BENGALI_COLOUR_NAMES.get(c) for t, c in (match.team_colours or {}).items()}
        team = None
        if shootout:
            text = filler.pick(filler.SHOOTOUT, recent, self.rng)
        elif self.last_goal is not None and now - self.last_goal[0] <= filler.AFTER_GOAL_SECONDS:
            text = filler.after_goal_line(self.last_goal[1], colours, recent, self.rng)
        elif self.watch.crowd_in_view():
            text = filler.pick(filler.CROWD, recent, self.rng)
        else:
            touches = sorted(play_reliable(match), key=lambda t: t.start)
            touch_team = filler.ball_team(touches, self.fps, now)[0]
            team = touch_team or self._ball_team_near(match, now)
            if team and colours.get(team):
                # "Won the ball!" only when the touches show it and the
                # other team had the ball just before; else a calmer line.
                won = (touch_team is not None and self.last_filler_team not in (None, team)
                       and self.last_filler_at is not None
                       and now - self.last_filler_at <= CHANGE_LINE_SECONDS)
                options = filler.CHANGE if won else filler.KEEPING
                self.last_filler_team, self.last_filler_at = team, now
                text = filler.pick(options, recent, self.rng, team=colours[team])
            else:
                team = None
                if now - last < NEUTRAL_SILENCE:
                    return
                text = filler.pick(filler.NEUTRAL, recent, self.rng)
        event = {"frame": int(now * self.fps), "time": round(now - 1.0, 2), "type": "filler",
                 "players": [], "confidence": 0.5, "source": "filler"}
        if team:
            event["team"] = team
        self._say(event, match, now, text)

    # -- lines ---------------------------------------------------------

    def _say(self, event, match, now, text=None):
        event["minute"] = self.minute(event["time"])
        if text is None:
            text = self._pick(self._texts(event, match))
        self.events.append(event)
        if not text:
            return
        self.recent_texts.append(text)
        line = {
            "id": len(self.lines) + 1,
            "time": event["time"],            # the moment in the match feed
            "said_at": round(now, 2),         # when the system knew
            "delay": round(now - event["time"], 1),
            "minute": event["minute"],
            "type": event["type"],
            "source": event.get("source"),
            "team": event.get("team"),
            "text": text,
            "audio": None,
            "score": dict(self.score),
        }
        self.lines.append(line)
        self.publish_json({"type": "line", "line": line})
        low = event["type"] in PLAY_TYPES or event["type"] == "replay"
        if self.speaker is not None and not (low and self.speaker.backlog() >= SPEECH_BACKLOG):
            self.speaker.say(line, urgent=not low)

    def _texts(self, event, match):
        """Every line the templates give for this event (one per template)."""
        kind = event.get("template_type", event["type"])
        event.setdefault("minute", self.minute(event["time"]))
        texts = []
        for template in self.templates.get(kind, []):
            text = player_identity.commentary([event], {}, match.teams, {kind: [template]},
                                              self.rng)[0][1]
            if text and text not in texts:
                texts.append(text)
        if not texts and event.get("team") in ("team_a", "team_b") and not event.get("team_colour"):
            # A button pressed before the kits are known: "the first team".
            slots = {"team": self._team_words(event["team"]),
                     "minute": player_identity.bengali_number(event["minute"])}
            for template in self.templates.get(kind, []):
                try:
                    text = player_identity._bengali_joins(template.format(**slots))
                except (KeyError, IndexError):
                    continue
                if text not in texts:
                    texts.append(text)
        return texts

    def _pick(self, texts):
        """One of the lines, not one said lately; one whose voice is made
        already when there is one (it is said at once)."""
        fresh = [t for t in texts if t not in self.recent_texts] or list(texts)
        if not fresh:
            return None
        ready = [t for t in fresh if self.speaker is not None and self.speaker.ready(t)]
        return self.rng.choice(ready or fresh)

    def _light_match(self, team=None):
        """The match as the templates need it for a team-level line."""
        with self.lock:
            teams = {tid: dict(d) for tid, d in self.teams.items()}
            colours = dict(self.team_colours)
        if colours.get(team):
            # "a player in orange", also when nobody of that team is tracked yet.
            teams[-1] = {"team": team, "role": "player", "team_colour": colours[team]}
        return rules.MatchData(fps=self.fps, tracks={}, teams=teams, ball={},
                               team_colours=colours, ball_detected=set())

    def _spoken(self, line, name, took):
        line["audio"] = f"/live/{self.id}/audio/{name}"
        line["voice_seconds"] = round(took, 2)
        self.publish_json({"type": "audio", "id": line["id"], "url": line["audio"],
                           "time": line["time"]})

    # -- operator ------------------------------------------------------

    def operator(self, action, team=None):
        """What the person at the camera tells the system: the match clock
        and the things one camera cannot see."""
        with self.say_lock:
            self._operator(action, team)
        self.publish_json(self.stats())

    def _operator(self, action, team):
        now = self.clock
        state = self.picture_state()
        if action not in ("pause", "resume", "undo_goal") and state in ("none", "blank", "frozen"):
            raise ValueError(HOLD[state].replace("commentary is on hold", "nothing is said"))
        match = self._light_match(team)
        colours = match.team_colours
        event = {"frame": int(now * self.fps), "time": round(now, 2), "players": [],
                 "confidence": 1.0, "source": "operator"}
        text = None
        if action == "kickoff":
            if self.kickoff is not None:
                # Kick-off again: a new match (or the first one after trying
                # the buttons). The clock, the halves and the score start over.
                self.second_half = self.full_time = self.manual_shootout = None
                self.pauses, self.shootouts = [], []
                self.score = {"team_a": 0, "team_b": 0}
                self.last_goal = None
                self.note("Kick-off again: the match clock and the score start over.")
            self.kickoff, self.intro_said = now, True
            self.pauses = [p for p in self.pauses if p[1] is not None and p[1] < now]
            self.watch.relax()
            event["type"] = "kickoff"
            names = [f"{BENGALI_COLOUR_NAMES.get(c, c)} জার্সির দল" for c in
                     (colours.get("team_a"), colours.get("team_b")) if c]
            text = (f"খেলা শুরু! মুখোমুখি {names[0]} ও {names[1]}।" if len(names) == 2
                    else "রেফারির বাঁশি, খেলা শুরু!")
        elif action == "half_time":
            self.pauses.append([now, None])
            event["type"] = "half_time"
            text = "রেফারির বাঁশি, শেষ হলো প্রথমার্ধের খেলা। " + self._score_text()
        elif action == "second_half":
            for pause in self.pauses:
                if pause[1] is None:
                    pause[1] = now
            self.second_half = now
            event["type"] = "second_half"
            text = "শুরু হলো দ্বিতীয়ার্ধের খেলা!"
        elif action == "pause":
            self.pauses.append([now, None])
            event["type"] = "pause"
        elif action == "resume":
            for pause in self.pauses:
                if pause[1] is None:
                    pause[1] = now
            event["type"] = "resume"
        elif action == "shootout":
            self.manual_shootout = now
            self.shootouts.append([now, float("inf")])
            event["type"] = "shootout_start"
        elif action == "full_time":
            self.full_time = now
            event["type"] = "full_time"
            text = "শেষ বাঁশি! খেলা শেষ। " + self._score_text()
        elif action in ("goal", "yellow_card", "red_card", "corner_kick", "freekick", "penalty"):
            if team not in ("team_a", "team_b"):
                raise ValueError("this needs a team")
            event.update(type=action, team=team, team_colour=colours.get(team))
            if action == "goal":
                # Counted already from the scoreboard a moment ago? Then this
                # only tells (or corrects) whose goal it was.
                text = self._board_goal_fixed(event, now)
                if text is None:
                    event["template_type"] = "goal_celebration"
                    self._count_goal(event)
            else:
                event["template_type"] = OPERATOR_TEMPLATES[action]
                if action == "penalty":
                    self.penalty_for = [now, team, None]
        elif action == "undo_goal":
            taken_back = team in self.score and self.score[team] > 0
            if taken_back:
                self.score[team] -= 1
            event.update(type="undo_goal", team=team)
            self.last_goal = None
            self._prepare_voice()
            # Said only when there was a goal to take back.
            text = ("গোলটি বাতিল হলো! " + self._score_text()) if taken_back else ""
        else:
            raise ValueError(f"unknown action {action!r}")
        self._say(event, match, now, text)

    def _score_text(self):
        return f"স্কোর {player_identity.bengali_number(self.score['team_a'])}-" \
               f"{player_identity.bengali_number(self.score['team_b'])}।"

    # -- out -----------------------------------------------------------

    def stats(self):
        now = self.clock
        with self.lock:
            recent = [f for f in self.tracks if f >= (now - 3) * self.fps]
            people = (sum(len(self.tracks[f]) for f in recent) / len(recent)) if recent else 0
            span = int(10 * self.fps)
            first = int(now * self.fps) - span
            ball_share = sum(1 for f in self.ball_detected if f >= first) / max(1, span)
            teams = {}
            for team in ("team_a", "team_b"):
                colour = self.team_colours.get(team)
                teams[team] = {"colour": colour,
                               "colour_bn": BENGALI_COLOUR_NAMES.get(colour),
                               "players": sum(1 for d in self.teams.values()
                                              if d.get("team") == team)}
        return {
            "type": "stats", "session": self.id, "state": self.state, "message": self.message,
            "clock": round(now, 1), "minute": self.minute(now), "phase": self.phase(),
            "rate": round(self.rate, 1), "target_rate": self.fps,
            "dropped": self.source.dropped if self.source else 0,
            "duration": self.source.duration if self.source else None,
            "players": round(people, 1), "ball_share": round(min(1.0, ball_share), 2),
            "whistles": self.cue_counts["whistle"], "roars": self.cue_counts["crowd_roar"],
            "sound": bool(self.sound is not None and self.sound.samples),
            "teams": teams, "score": dict(self.score), "lines": len(self.lines),
            "speech_waiting": self.speaker.backlog() if self.speaker else 0,
            "source": self.source.describe() if self.source else "",
            "live_source": bool(self.source and self.source.live),
            "realtime": bool(self.settings["realtime"]),
            # Why nothing is said just now ("" while a match is in the picture).
            "picture": self.picture,
            "hold": (HOLD["kickoff"] if self.state == "running" and self.waiting()
                     else HOLD.get(self.picture, "") if self.state == "running"
                     else self.message if self.state == "starting" and self.source else ""),
            "waiting_kickoff": self.waiting(),
            "models_ready": models_ready(),
            # Stopped by hand or broken: the browsers drop what they still held back.
            "cut": self.cut or self.state == "failed",
            "cameras": [{"number": 1, "name": self.source.describe() if self.source else "",
                         "error": None, "fps": self._camera_rate(self.source)}] + [
                {"number": number,
                 "name": (self.others[number].describe() if number in self.others
                          else spec.get("label", "")),
                 "error": self.other_errors.get(number),
                 "fps": self._camera_rate(self.others.get(number))}
                for number, spec in enumerate(self.other_specs, start=2)],
            "on_air": self.on_air,
        }

    def hello(self):
        """Everything a browser that joins late needs."""
        return {"type": "hello", "stats": self.stats(), "lines": self.lines[-60:],
                "notes": self.notes[-10:], "settings": self.settings}

    def save(self):
        """outputs/live/<start time>/: the lines (as <name>_commentary.json
        of the offline scripts, plus when each was known) and the events."""
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            (self.folder / "commentary.json").write_text(
                json.dumps(self.lines, ensure_ascii=False, indent=2), encoding="utf-8")
            (self.folder / "events.json").write_text(
                json.dumps(self.events, ensure_ascii=False, indent=2), encoding="utf-8")
            delays = [l["delay"] for l in self.lines if l["source"] not in ("operator", "filler")]
            summary = {
                "session": self.id, "source": self.source.describe() if self.source else None,
                "settings": self.settings, "seconds": round(self.clock, 1),
                "frames": self.frames_done,
                "dropped": self.source.dropped if self.source else 0,
                "lines": len(self.lines), "score": self.score,
                "median_delay_seconds": float(np.median(delays)) if delays else None,
                "notes": self.notes,
            }
            (self.folder / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as error:
            print("[live] could not save the session:", error)


def grass_top(frame):
    """Where the grass begins from the top of the picture, as a share of
    its height (the far touchline in a wide shot), or None when the
    picture shows little grass."""
    small = cv2.resize(frame, (64, 36), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    green = ((hsv[..., 0] >= 30) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 40)
             & (hsv[..., 2] >= 40)).astype(np.float32)
    if green.mean() < 0.25:
        return None
    # A row is grass from where it and the three below are mostly green.
    rows = np.convolve(green.mean(axis=1), np.ones(4) / 4, mode="valid")
    found = np.nonzero(rows >= 0.6)[0]
    return None if not len(found) else float(found[0]) / small.shape[0]


def play_reliable(match):
    import play_events

    return play_events.reliable(match, rules.find_touches(match))
