"""
Goals from the broadcast scoreboard.

The score graphic in the corner of a broadcast is the most reliable goal
signal there is: it changes from 0-0 to 1-0 a few seconds after the goal
and stays that way. This module

1. finds the scoreboard: the part of the top of the frame that looks the
   same in most frames (it stays while the picture behind it changes);
2. finds the two score digits in it: the tall, narrow, bright shapes
   nearest its middle;
3. watches each digit; when one changes shape and stays changed for a
   couple of seconds (while the rest of the scoreboard is unchanged, so
   it is not a replay wipe or a graphic covering it), that side scored.

Digits are not read, only their changes are counted, starting from
--start-score (default 0-0). The left digit is the home team. The main
colour of each half of the board (badge, colour stripe) is reported too,
so a side can be matched to a team's shirt colour.

Usage:
    python src/scoreboard.py --video data/videos/test1.mp4
"""

import project_cache  # noqa: F401  keeps downloads/caches in <project>/.cache
import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from appearance import HUE_NAMES

# Frames sampled to find the scoreboard.
LOCATE_STEP = 25
LOCATE_SAMPLES = 200
# Only the top of the frame is searched.
TOP_FRACTION = 0.25
# A pixel is part of the scoreboard if it is this close to its median
# colour in at least STATIC_SHARE of the sampled frames.
STATIC_TOLERANCE = 20
STATIC_SHARE = 0.6
MIN_BOARD_AREA = 0.002  # of the frame

# Score digits: bright, tall (share of board height) and narrow.
DIGIT_BRIGHTNESS = 170
DIGIT_MIN_HEIGHT = 0.3
DIGIT_MAX_ASPECT = 0.85

# Watching the score.
WATCH_STEP = 5
# The board counts as visible if it differs this little (mean absolute
# difference, digits left out) from its usual look.
BOARD_MAX_DIFFERENCE = 25.0
# A digit changed if its shape overlaps the previous one less than this.
SAME_DIGIT_IOU = 0.6
# ... for this long without going back.
CHANGE_SECONDS = 2.0
SIGNATURE_SIZE = (16, 24)


def locate_scoreboard(video_path):
    """Return (median board image, (x, y, w, h)) or (None, None)."""
    capture = cv2.VideoCapture(str(video_path))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    samples = []
    # All samples are held in memory: a full match gets LOCATE_SAMPLES
    # spread over it, not one per second (that took over 10 GB for 20 min).
    for index in range(0, max(total, 1), max(LOCATE_STEP, total // LOCATE_SAMPLES)):
        capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, frame = capture.read()
        if not ok:
            break
        samples.append(frame[: int(frame.shape[0] * TOP_FRACTION)].copy())
    capture.release()
    if len(samples) < 5:
        return None, None

    stack = np.array(samples)
    median = np.median(stack, axis=0)
    close = np.mean([np.abs(sample - median).max(axis=-1) < STATIC_TOLERANCE
                     for sample in stack], axis=0)
    mask = (close >= STATIC_SHARE).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        return None, None
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = stats[best]
    frame_area = stack.shape[1] * stack.shape[2] / TOP_FRACTION
    if area < MIN_BOARD_AREA * frame_area:
        return None, None
    board = median[y:y + h, x:x + w].astype(np.uint8)
    return board, (int(x), int(y), int(w), int(h))


def find_digits(board):
    """Boxes (x, y, w, h) of the two score digits in a board image, left
    first, or None."""
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    bright = (gray >= DIGIT_BRIGHTNESS).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(bright)
    height, width = gray.shape
    candidates = []
    for x, y, w, h, area in stats[1:count]:
        if h < DIGIT_MIN_HEIGHT * height or w > DIGIT_MAX_ASPECT * h:
            continue
        if x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue  # part of the board edge or a badge background
        candidates.append((int(x), int(y), int(w), int(h)))
    if len(candidates) < 2:
        return None
    centre = width / 2.0
    left = [c for c in candidates if c[0] + c[2] / 2.0 < centre]
    right = [c for c in candidates if c[0] + c[2] / 2.0 >= centre]
    if not left or not right:
        return None
    # The score sits around the middle of the board.
    left = max(left, key=lambda c: c[0])
    right = min(right, key=lambda c: c[0])
    return [_pad(left, height, width), _pad(right, height, width)]


def side_colours(board, digits):
    """Main colour name of the left and right half of the board, from its
    strongly coloured pixels (badges, colour stripes), digits left out."""
    hsv = cv2.cvtColor(board, cv2.COLOR_BGR2HSV)
    keep = (hsv[..., 1] >= 80) & (hsv[..., 2] >= 50)
    for x, y, w, h in digits:
        keep[y:y + h, x:x + w] = False
    middle = board.shape[1] // 2
    names = []
    for part, mask in ((hsv[:, :middle], keep[:, :middle]),
                       (hsv[:, middle:], keep[:, middle:])):
        hues = part[..., 0][mask]
        if len(hues) == 0:
            names.append(None)
            continue
        counts = {}
        for hue in hues:
            name = next(n for upper, n in HUE_NAMES if hue < upper)
            counts[name] = counts.get(name, 0) + 1
        names.append(max(counts, key=counts.get))
    return names


def _pad(box, height, width):
    # Room for a wider digit than the one in the median image ("1" -> "2").
    x, y, w, h = box
    grow = max(2, int(0.35 * h)) - w // 2 if w < 0.5 * h else 2
    x0, x1 = max(0, x - grow), min(width, x + w + grow)
    y0, y1 = max(0, y - 2), min(height, y + h + 2)
    return (x0, y0, x1 - x0, y1 - y0)


def _signature(board, box):
    x, y, w, h = box
    gray = cv2.cvtColor(board[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
    shape = cv2.resize(gray, SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    return shape >= DIGIT_BRIGHTNESS


def _iou(a, b):
    union = np.logical_or(a, b).sum()
    return 1.0 if union == 0 else np.logical_and(a, b).sum() / union


def _board_visible(board, usual, digits):
    difference = np.abs(board.astype(np.int16) - usual.astype(np.int16))
    keep = np.ones(board.shape[:2], dtype=bool)
    for x, y, w, h in digits:
        keep[y:y + h, x:x + w] = False
    return float(difference[keep].mean()) <= BOARD_MAX_DIFFERENCE


def find_score_changes(video_path, start_score=(0, 0)):
    """Return [{"frame", "time", "side", "side_colour", "score"}] for each
    score change.

    side is "home" (left digit) or "away" (right digit), side_colour the
    main colour of that half of the board; score is the score after the
    change.
    """
    usual, box = locate_scoreboard(video_path)
    if usual is None:
        return []
    digits = find_digits(usual)
    if digits is None:
        return []
    colours = side_colours(usual, digits)
    x, y, w, h = box

    capture = cv2.VideoCapture(str(video_path))
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    needed = max(1, int(round(CHANGE_SECONDS * fps / WATCH_STEP)))
    reference = [None, None]
    candidate = [None, None]  # (first frame, signature, hits)
    score = list(start_score)
    changes = []
    index = -1
    while True:
        ok = capture.grab()
        if not ok:
            break
        index += 1
        if index % WATCH_STEP:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            break
        board = frame[y:y + h, x:x + w]
        if board.shape[:2] != usual.shape[:2]:
            break
        if not _board_visible(board, usual, digits):
            candidate = [None, None]
            continue
        for side in (0, 1):
            signature = _signature(board, digits[side])
            if reference[side] is None:
                reference[side] = signature
                continue
            if _iou(signature, reference[side]) >= SAME_DIGIT_IOU:
                candidate[side] = None
                continue
            if candidate[side] is None or _iou(
                signature, candidate[side][1]
            ) < SAME_DIGIT_IOU:
                candidate[side] = (index, signature, 1)
                continue
            first, _, hits = candidate[side]
            candidate[side] = (first, signature, hits + 1)
            if hits + 1 >= needed:
                reference[side] = signature
                candidate[side] = None
                score[side] += 1
                changes.append({
                    "frame": first,
                    "time": round(first / fps, 2),
                    "side": ("home", "away")[side],
                    "side_colour": colours[side],
                    "score": f"{score[0]}-{score[1]}",
                })
    capture.release()
    return changes


# ----------------------------------------------------------------------
# Live: one picture at a time
# ----------------------------------------------------------------------
# The live app cannot look at a whole video first, and a broadcast's sky
# can stay the same as long as the score graphic does (Phulbari v
# Dinajpur: a white sky over the whole top of the picture, so the static
# part above was one big block). The live search therefore looks for
# edges that stay: the letters and digits of the graphic keep their edges
# at the same pixels while the camera pans; a flat sky has no edges and
# the stand's edges move with the camera. A camera that does not move at
# all (a phone on a tripod at a local match) keeps every edge: then no
# board is searched for, so no "goal" can come from a fence post.

LIVE_BAND = 0.3             # top share of the picture searched
LIVE_WIDTH = 1280           # wider pictures are made this wide first
LIVE_SAMPLE_SECONDS = 1.0
LIVE_EDGE_SAMPLES = 60      # a minute of edges
LIVE_PICTURES = 30          # pictures kept (every 2nd sample) for the board's usual look
LIVE_FIRST_SEARCH = 20      # samples before the first search
LIVE_SEARCH_SECONDS = 15.0
STAY_SHARE = 0.6            # an edge at a pixel in this share of the samples stays
STILL_CAMERA = 0.35         # this share of the other edges stays too: the camera does not move
LIVE_WATCH_SECONDS = 0.25
LIVE_LOST_SECONDS = 180.0   # the board not seen this long: searched for again
DIGIT_STABLE_SHARE = 0.85   # a score digit looks the same in this share of the pictures kept
SAME_SIDE_AGAIN_SECONDS = 60.0   # a side changing again this soon is a clock, not a score
PAIR_GAP = (0.35, 3.0)      # room between the two score digits, in digit heights
LIVE_SAME_PIXEL = 40        # a pixel of the graphic this close to its usual colour is as usual
LIVE_VISIBLE_SHARE = 0.6    # ... and the graphic is in view when this share of them is


def find_score_pair(board):
    """The two score digits of a board image: {"digits": [left, right]
    boxes, "threshold", "bright"} or None.

    Digits are tall, narrow shapes (bright on dark or dark on bright) of
    about the same height and line, with some room between them (a dash,
    a colon or a gap; the digits of one number touch); the score sits
    nearest the middle of the board, and at 0-0 both look the same."""
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    if height < 10 or width < 30:
        return None
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    best = None
    # White digits can touch an orange bracket at the board's own
    # threshold: a stricter one parts them.
    shortest = max(8, 0.15 * height)
    for bright, threshold in ((True, otsu), (True, (otsu + 255) / 2.0),
                              (False, otsu), (False, otsu / 2.0)):
        mask = (gray > threshold) if bright else (gray <= threshold)
        shapes = _glyphs(mask, shortest)
        # A bracket or a letter seen at the board's own threshold still
        # stands between two shapes that the stricter one shows alone.
        loose = (gray > otsu) if bright else (gray <= otsu)
        between = shapes + _glyphs(loose, shortest)
        for a in shapes:
            for b in shapes:
                if b[0] <= a[0]:
                    continue
                tall = max(a[3], b[3])
                if abs(a[3] - b[3]) > 0.25 * tall:
                    continue
                if abs((a[1] + a[3] / 2) - (b[1] + b[3] / 2)) > 0.25 * tall:
                    continue
                gap = b[0] - (a[0] + a[2])
                if not PAIR_GAP[0] * tall <= gap <= PAIR_GAP[1] * tall:
                    continue
                if any(a[0] + a[2] <= c[0] + 1 and c[0] + c[2] <= b[0] + 1
                       and abs((c[1] + c[3] / 2) - (a[1] + a[3] / 2)) <= 0.5 * tall
                       and c[3] >= 0.6 * tall for c in between if c not in (a, b)):
                    continue                 # a letter between them: a word, not a score
                # A dash or a colon between them: "1-0", "1:0".
                top = min(a[1], b[1])
                rows = np.flatnonzero(mask[top:top + tall, a[0] + a[2]:b[0]].any(axis=1))
                parted = bool(len(rows)) and rows[-1] - rows[0] + 1 < 0.6 * tall \
                    and abs((rows[0] + rows[-1]) / 2.0 - tall / 2.0) <= 0.3 * tall
                centre = (a[0] + b[0] + b[2]) / 2.0
                left = _pad(a, height, width)
                right = _pad(b, height, width)
                same = _iou(_threshold_signature(gray, left, threshold, bright),
                            _threshold_signature(gray, right, threshold, bright))
                # Most boards: light digits, a dash or colon between them, the
                # score in the middle.
                off = abs(centre - width / 2.0) / width
                cost = off - 0.05 * same - 0.3 * parted + (0.0 if bright else 0.05)
                # Without a dash only light digits that look alike (0-0, 1-1)
                # near the middle: two letters of a word look like a score too.
                if not parted and not (bright and same >= 0.8 and off <= 0.1):
                    continue
                if best is None or cost < best[0]:
                    best = (cost, {"digits": [left, right], "threshold": float(threshold),
                                   "bright": bright, "cost": cost})
    return best[1] if best else None


def _glyphs(mask, shortest):
    """Boxes (x, y, w, h) of the letter- and digit-like shapes in a mask:
    tall and narrow, not touching its edge. Shapes that blur into each
    other ("0-" of "0-0") are parted where only a thin line joins them."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    height, width = mask.shape
    found = []
    for i in range(1, count):
        x, y, w, h, _ = (int(v) for v in stats[i])
        if h < shortest or x == 0 or y == 0 or x + w >= width or y + h >= height:
            continue
        if w <= 0.9 * h:
            found.append((x, y, w, h))
            continue
        part = labels[y:y + h, x:x + w] == i
        solid = part.sum(axis=0) > 0.15 * h
        start = None
        for column in range(w + 1):
            if column < w and solid[column]:
                start = column if start is None else start
                continue
            if start is not None:
                rows = np.flatnonzero(part[:, start:column].any(axis=1))
                found.append((x + start, y + int(rows[0]), column - start,
                              int(rows[-1] - rows[0] + 1)))
                start = None
    return [b for b in found if b[3] >= shortest and 0.08 * b[3] <= b[2] <= 0.9 * b[3]]


def _threshold_signature(gray, box, threshold, bright):
    x, y, w, h = box
    shape = cv2.resize(gray[y:y + h, x:x + w], SIGNATURE_SIZE, interpolation=cv2.INTER_AREA)
    return (shape > threshold) if bright else (shape <= threshold)


class LiveScoreboard:
    """Score changes from pictures fed one at a time (the live app).

    feed(seconds, picture) returns the changes confirmed by that picture:
    [{"time", "side": "home"/"away", "score": (home, away), "side_colour"}].
    Scores are counted from 0-0 at the start (digits are not read)."""

    def __init__(self):
        self.edges = deque(maxlen=LIVE_EDGE_SAMPLES)
        self.pictures = deque(maxlen=LIVE_PICTURES)
        self.shape = None
        self.samples = 0
        self.last_sample = None
        self.last_search = None
        self.last_watch = None
        self.board = None            # {"box", "usual", "digits", "threshold", "bright", "colours"}
        self.reference = [None, None]
        self.candidate = [None, None]   # [first seen, signature, looks]
        self.last_seen = None
        self.last_change = [None, None]
        self.score = [0, 0]
        self.still_camera = False
        self.rejected = []           # boxes that turned out to be a clock
        self.hidden = []             # [start, end or None]: the graphic out of view (a replay)

    @property
    def found(self):
        return self.board is not None

    def feed(self, at, frame):
        band = self._band(frame)
        if band.shape != self.shape:
            self.__init__()          # a new picture size: a new camera
            self.shape = band.shape
        if self.last_sample is None or at - self.last_sample >= LIVE_SAMPLE_SECONDS:
            self._sample(at, band)
        if self.board is None:
            if (self.samples >= LIVE_FIRST_SEARCH and len(self.pictures) >= 5 and (
                    self.last_search is None or at - self.last_search >= LIVE_SEARCH_SECONDS)):
                self.last_search = at
                self._search(at)
            return []
        if self.last_watch is not None and at - self.last_watch < LIVE_WATCH_SECONDS:
            return []
        self.last_watch = at
        return self._watch(at, band)

    # -- finding the board ----------------------------------------------

    @staticmethod
    def _band(frame):
        height, width = frame.shape[:2]
        band = frame[: max(1, int(height * LIVE_BAND))]
        if width > LIVE_WIDTH:
            size = (LIVE_WIDTH, max(1, int(round(band.shape[0] * LIVE_WIDTH / width))))
            band = cv2.resize(band, size, interpolation=cv2.INTER_AREA)
        return band

    def _sample(self, at, band):
        self.last_sample = at
        gray = cv2.cvtColor(band, cv2.COLOR_BGR2GRAY)
        self.edges.append(np.packbits(cv2.Canny(gray, 60, 160) > 0))
        if self.samples % 2 == 0:
            self.pictures.append(band.copy())
        self.samples += 1

    def _search(self, at):
        height, width = self.shape[:2]
        share = np.zeros(height * width, dtype=np.float32)
        for packed in self.edges:
            share += np.unpackbits(packed, count=height * width)
        share = (share / len(self.edges)).reshape(height, width)
        stays = share >= STAY_SHARE
        if stays.sum() < 50:
            return
        # Long straight edges that stay (black bars above and below the
        # picture, a frame round it) would join the board to them: left out.
        marks = stays.astype(np.uint8)
        lines = (cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((1, 61), np.uint8))
                 | cv2.morphologyEx(marks, cv2.MORPH_OPEN, np.ones((31, 1), np.uint8)))
        merged = cv2.dilate(marks & (1 - lines),
                            cv2.getStructuringElement(cv2.MORPH_RECT, (31, 7)))
        count, _, stats, _ = cv2.connectedComponentsWithStats(merged)
        found = []
        for x, y, w, h, _ in stats[1:count]:
            if w < 0.04 * width or h < 10 or w > 0.8 * width or h > 0.8 * height:
                continue
            x0, y0 = max(0, x - 4), max(0, y - 4)
            box = (int(x0), int(y0), int(min(width, x + w + 4) - x0),
                   int(min(height, y + h + 4) - y0))
            if any(_overlap(box, r) > 0.5 for r in self.rejected):
                continue
            # The line holding the score on its own if it can be, so that
            # less of what is around the graphic is watched.
            for part in _rows(stays, box) + [box]:
                board = self._read_board(part, stays)
                if board is not None:
                    found.append(board)
                    break
        # A camera that does not move keeps its edges everywhere.
        elsewhere = np.ones((height, width), dtype=bool)
        for board in found:
            x, y, w, h = board["box"]
            elsewhere[y:y + h, x:x + w] = False
        edges_elsewhere = float(share[elsewhere].sum())
        self.still_camera = (edges_elsewhere > 0
                             and stays[elsewhere].sum() / edges_elsewhere > STILL_CAMERA)
        if self.still_camera or not found:
            return
        board = min(found, key=lambda b: b["cost"])
        self.board = board
        self.reference = [board["signatures"][0], board["signatures"][1]]
        self.candidate = [None, None]
        self.last_seen = at

    def _read_board(self, box, stays):
        x, y, w, h = box
        stack = np.array([p[y:y + h, x:x + w] for p in self.pictures])
        usual = np.median(stack, axis=0).astype(np.uint8)
        pair = find_score_pair(usual)
        if pair is None:
            return None
        board = dict(pair, box=box, usual=usual)
        board["colours"] = side_colours(usual, pair["digits"])
        # The graphic's own pixels: those that keep their colour (the box
        # also holds some sky or stand around it, which changes).
        same = np.abs(stack.astype(np.int16) - usual.astype(np.int16)).max(axis=-1)
        static = (same < STATIC_TOLERANCE).mean(axis=0) >= STATIC_SHARE
        # ... and on the graphic: where its edges are, gaps between them
        # closed (not the sky above it, which may stay the same for a while).
        region = cv2.morphologyEx(stays[y:y + h, x:x + w].astype(np.uint8), cv2.MORPH_CLOSE,
                                  np.ones((15, 15), np.uint8))
        region = cv2.dilate(region, np.ones((5, 5), np.uint8)) > 0
        board["keep"] = static & region if (static & region).sum() >= 200 else static
        for x0, y0, w0, h0 in pair["digits"]:
            board["keep"][y0:y0 + h0, x0:x0 + w0] = False
        if board["keep"].sum() < 50:
            return None
        signatures = [self._signature(usual, board, side) for side in (0, 1)]
        # Score digits stay the same for minutes; a clock's do not.
        seen = steady = 0
        for picture in stack:
            if not _graphic_visible(picture, board):
                continue
            seen += 1
            steady += all(_iou(self._signature(picture, board, side), signatures[side])
                          >= SAME_DIGIT_IOU for side in (0, 1))
        if seen < max(3, 0.3 * len(stack)) or steady < DIGIT_STABLE_SHARE * seen:
            return None
        board["signatures"] = signatures
        return board

    @staticmethod
    def _signature(image, board, side):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return _threshold_signature(gray, board["digits"][side], board["threshold"],
                                    board["bright"])

    # -- watching the score ---------------------------------------------

    def _watch(self, at, band):
        board = self.board
        x, y, w, h = board["box"]
        picture = band[y:y + h, x:x + w]
        if picture.shape[:2] != board["usual"].shape[:2]:
            return []
        if not _graphic_visible(picture, board):
            self.candidate = [None, None]
            if not self.hidden or self.hidden[-1][1] is not None:
                self.hidden.append([at, None])
                del self.hidden[:-200]
            if at - self.last_seen > LIVE_LOST_SECONDS:
                self.board = None    # gone (another graphic?): looked for again
                self.hidden[-1][1] = at
            return []
        if self.hidden and self.hidden[-1][1] is None:
            self.hidden[-1][1] = at
        self.last_seen = at
        changes = []
        for side in (0, 1):
            signature = self._signature(picture, board, side)
            if _iou(signature, self.reference[side]) >= SAME_DIGIT_IOU:
                self.candidate[side] = None
                continue
            candidate = self.candidate[side]
            if candidate is None or _iou(signature, candidate[1]) < SAME_DIGIT_IOU:
                self.candidate[side] = [at, signature, 1]
                continue
            candidate[1], candidate[2] = signature, candidate[2] + 1
            if at - candidate[0] < CHANGE_SECONDS or candidate[2] < 3:
                continue
            self.reference[side] = signature
            self.candidate[side] = None
            last = self.last_change[side]
            self.last_change[side] = at
            if last is not None and at - last < SAME_SIDE_AGAIN_SECONDS:
                # It keeps changing: a clock or a timer, not the score.
                self.rejected.append(board["box"])
                self.board = None
                return []
            self.score[side] += 1
            changes.append({"time": round(candidate[0], 2), "side": ("home", "away")[side],
                            "score": tuple(self.score), "side_colour": board["colours"][side]})
        return changes


def _rows(stays, box):
    """A graphic of two or more lines (score above, league name below):
    each line on its own, as (x, y, w, h)."""
    x, y, w, h = box
    filled = stays[y:y + h, x:x + w].any(axis=1)
    rows, start = [], None
    for row in range(h + 1):
        if row < h and filled[row]:
            start = row if start is None else start
        elif start is not None:
            if row - start >= 10:
                top, bottom = max(0, start - 3), min(h, row + 3)
                rows.append((x, y + top, w, bottom - top))
            start = None
    return rows if len(rows) > 1 else []


def _graphic_visible(picture, board):
    """Most of the graphic's pixels look as usual. Some may not: a "1ST
    HALF" that became "2ND HALF", or sky that was in the box while it
    stayed the same."""
    difference = np.abs(picture.astype(np.int16) - board["usual"].astype(np.int16)).max(axis=-1)
    return float((difference[board["keep"]] < LIVE_SAME_PIXEL).mean()) >= LIVE_VISIBLE_SHARE


def _overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    w = min(ax + aw, bx + bw) - max(ax, bx)
    h = min(ay + ah, by + bh) - max(ay, by)
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / float(min(aw * ah, bw * bh))


def parse_score(text):
    home, away = text.split("-")
    return int(home), int(away)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--start-score", default="0-0",
                        help="score at the start of the video, e.g. 1-0")
    args = parser.parse_args()

    board, box = locate_scoreboard(args.video)
    print("Scoreboard:", box or "not found")
    digits = find_digits(board) if board is not None else None
    if digits:
        home, away = side_colours(board, digits)
        print(f"Home side colour: {home}, away side colour: {away}")
    for change in find_score_changes(args.video, parse_score(args.start_score)):
        minutes, seconds = divmod(change["time"], 60)
        print(f"{int(minutes)}:{seconds:04.1f}  goal for {change['side']}"
              f"  -> {change['score']}")


if __name__ == "__main__":
    main()
