"""
Until Then – Virtuoso bot (Audition Day / piano minigame) – Linux version
=========================================================================
For Arch, in an X11 session (e.g. Openbox).

One-time setup
--------------
  sudo pacman -S python-numpy python-evdev
  python -m venv --system-site-packages ~/.venvs/utbot
  ~/.venvs/utbot/bin/pip install mss

  echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' \\
      | sudo tee /etc/udev/rules.d/99-uinput.rules
  echo uinput | sudo tee /etc/modules-load.d/uinput.conf
  sudo usermod -aG input $USER
  → log out and back in once

Start:   ~/.venvs/utbot/bin/python virtuoso_bot.py            (Audition)
         ~/.venvs/utbot/bin/python virtuoso_bot.py klavier     (The Missing Piece: white piano)

How it works (v4 – independent of the background)
-------------------------------------------------
The notes are almost pure white and colourless. The bot recognises them by
their absolute brightness – NO LONGER by comparing against a reference image –
and only accepts things as notes that MOVE UPWARDS. Bright but static
background elements (lettering, a shirt …) and camera cuts are therefore
ignored. The position of the note tip is measured to the pixel and the key is
pressed with millisecond accuracy.

v5.2 – "The Missing Piece" (white piano):
The piano lid reaches into lanes 3 and 4 at the top and looks like a note / a hold bar.
That is why there is the KLAVIER scene: it measures further down (near line y=400, far line y=540),
where both test screenshots show no note-bright pixels while idle. Start with the argument "klavier".
(The attempt to "learn" the lid pixel by pixel did not work in the game and is disabled
via SCENES[...]["static"].)

v5.3: Hold ends after an unnoticed camera cut: (1) a second cut detector (≥3 of 4 lanes
change their measurement windows at the same time), (2) the FAR end is accepted as a witness for up
to 1 s and wins if NEAR arrives >150 ms later (in the log: release up to 0.5 s too late → MISS).

Hotkeys (global)
----------------
  F8   bot on/off (can be switched on at any time)
  F5   switch scene:  AUDITION (default)  ↔  ZIMMER (dark practice room)
  F6   timing 5 ms EARLIER      F7   timing 5 ms LATER
  F3   right lane 5 ms EARLIER  F4   right lane 5 ms LATER (extra offset for → only)
  F9   debug screenshot (debug.png) with the measurement windows drawn in
       (runs in the background; still better not to press it mid-song)
  Ctrl+C in the terminal: quit

Every run writes virtuoso_log.csv (detected notes, key presses,
camera cuts) – useful for troubleshooting.
"""

import os
import select
import statistics
import sys
import threading
import time
from collections import deque

import numpy as np

# ─────────────────────────── CONFIGURATION ────────────────────────────
MONITOR = 1          # mss monitor number
X_SHIFT = 0          # shift if the boxes in debug.png are misaligned
Y_SHIFT = 0

LANES_X = [595, 741, 887, 1033]   # centre of the target arrows: left, down, up, right
RECEPTOR_TOP = 69                 # top edge of the target arrows (y)
RECEPTOR_CENTER = 127             # centre of the target arrows (y)
NOTE_HEIGHT = 116                 # height of an arrow in px

LINE_NEAR = 290      # measurement line close to the target (below the PERFECT/MISS text)
LINE_FAR_MAX = 420   # second measurement line further down (for the speed), per scene see below
BOX_HALF_W = 8       # measurement window per line: 17 px wide …
BOX_HALF_H = 32      # … 65 px high (large enough even though the game only runs at 60 FPS
                     # and the notes jump 30+ px per frame)

# What counts as a "note pixel" – per scene (F5 switches).
# Measured on 4 Audition screenshots:
#   notes:  ~205–250 bright (darker on the left due to the vignette), saturation ≤ 15,
#           never bluish (blue at most a few points above red/green)
#   hold bar: opaque neutral grey ~200 → counts like a note
#   "AUDITIONS" lettering: ≤ 205, but purple (blue 8–20 above red/green) → excluded
#   purple stripes / fog: ≤ ~170 or saturation ≥ 35 → excluded
SCENES = {
    # lines >116 px apart → one arrow never covers both at the same time
    "AUDITION": {"min_bright": 180, "max_sat": 18, "max_blue": 8, "far": 420,
                 "bar_gray": (150, 200, 10)},
    # practice room: whole scene darkened, notes only ~150–210
    # (in the room the bright laptop sits behind the right lane from y≈413)
    "ZIMMER": {"min_bright": 145, "max_sat": 30, "max_blue": 255, "far": 390,
               "bar_gray": None},
    # "The Missing Piece": white piano (lid) reaches into lanes 3+4 at the top (y ≈ 240–370).
    # The bot does not measure there at all but further down (idle test on two debug.png:
    # y 368–432 and 508–572 are free of note-bright pixels in all four lanes).
    "KLAVIER": {"min_bright": 180, "max_sat": 18, "max_blue": 8, "far": 540, "near": 400,
                "bar_gray": (150, 200, 10)},
}
ROW_FILLED = 0.5          # a row is filled if ≥ 50 % of its pixels are note pixels
MAX_ROW_GAP = 2           # this many empty rows inside an arrow are ignored

# Hold bar (semi-transparent, often not "white enough"): counts as present
# as long as the centre is brighter/less coloured than right before the note arrived.
BAR_DIFF = 22
BAR_SAT_DROP = 25

# Static background (e.g. white piano / lid reaching into the playfield):
# A pixel that stays "note-bright" unchanged for longer than STATIC_S while no note is
# running on the lane counts as background. It then only counts as a note if it gets
# STATIC_DELTA brighter than its learned resting value. Relearned after camera cuts.
STATIC_S = 0.6
STATIC_STABLE = 8         # max. brightness change between two frames
STATIC_DELTA = 14
STATIC_BAR_DELTA = 4      # hold bar in front of static background: min. deviation from the resting value
STATIC_OFF = -9999

LANE_CUT_DIFF = 30          # second cut detector: window pixels count as changed from this difference …
LANE_CUT_FRACTION = 0.30    # … if on average over NEAR+FAR this fraction of a lane has changed …
LANE_CUT_MIN_LANES = 3      # … and this happens in at least this many lanes at the same time
CUT_PIXEL_DIFF = 40       # a pixel counts as "changed" from this brightness difference …
CUT_FRACTION = 0.5        # … and from this fraction of changed pixels it is a camera cut

TIMING_OFFSET_MS = 0      # + = later, − = earlier (live with F6/F7) → enter the value you found here
LANE_OFFSET_MS = [0, 0, 0, 0]   # extra offset per lane (left, down, up, right), live: F3/F4 = right
TAP_HOLD_S = 0.040        # normal note: key is held this long
RELEASE_GAP_S = 0.018     # min. pause between release and next press (same lane)
ABS_MIN_HOLD_S = 0.012
MAX_HOLD_S = 8.0
PAIR_WINDOW_S = 2.0
SPEED_SAMPLES = 150         # average over this many recent measurements
SPEED_TOLERANCE = 0.12    # deviation at which a note gets its own speed
SPEED_MAX_JUMP = 1.8      # larger jumps count as measurement errors
SPEED_TRIM = 0.15          # trimmed mean: discard this fraction at the bottom/top
PRIOR_SAMPLES = 4         # the start value counts as this many measurements and then fades
DEFAULT_SPP = 0.000727      # start value (s/px) until the first notes are measured
# Read the judgement (PERFECT/GREAT text below the arrows) and write it to the log
JUDGE_LOG = True
JUDGE_TOP, JUDGE_H = 222, 36         # y range of the judgement text (game coordinates)
JUDGE_HALF_W, JUDGE_DX = 62, 5      # half width / offset to the lane centre
JUDGE_DELAYS_S = (0.09, 0.22)       # read this long after the press
REL_AGREE_S = 0.006       # FAR and NEAR release estimates disagree from this difference
HOLD_CAP_KLAVIER_S = 4.5
HOLD_CAP_MARGIN_S = 0.40      # emergency brake: hold longer than median of recent hold lengths + this → release
HOLD_CAP_MIN_SAMPLES = 4
FAR_TAIL_MAX_AGE_S = 1.0      # max. age of the FAR end when the NEAR end arrives (after a cut NEAR often comes much later)
LATE_NEAR_S = 0.15            # if NEAR is this much later than FAR (and no hold-length history decides) → FAR
PAIR_AVG_MAX_DIFF_S = 0.012   # both estimates must be this close, otherwise NEAR only
# ───────────────────────────────────────────────────────────────────────


class LineState:
    def __init__(self):
        self.on = False
        self.d_prev = None        # depth (filled rows from the bottom) in the last frame
        self.t_prev = 0.0
        self.snap = None          # background of the window centre shortly before the note
        self.bg_mid = None        # last seen background of the centre (without note)
        self.hold = False         # hold bar confirmed
        self.blind = False        # cut during a hold note → hold until the end arrow
        self.seen_end = False
        self.last_white = False   # was there a white arrow in the centre in the last frame?

    def release(self):
        self.on = self.hold = self.blind = self.seen_end = False


class Detector:
    """Pure logic without OS dependencies (and therefore testable)."""

    def __init__(self, lanes_x, y0, x0, scene="AUDITION"):
        self.lanes_x = lanes_x
        self.y0, self.x0 = y0, x0
        self.offset_ms = TIMING_OFFSET_MS
        self.lane_off_ms = list(LANE_OFFSET_MS)
        self.last_cut_t = None
        self.scene = scene
        self.hold_hist = deque(maxlen=12)                 # recently confirmed hold lengths (s)
        self.prior_active = True                          # use the start value for the speed
        self.spp_samples = deque(maxlen=SPEED_SAMPLES)    # seconds per pixel
        self.pending_speed = deque(maxlen=3)
        self.speed_changes = 0
        self.log = []                                     # for virtuoso_log.csv
        self.cuts = 0
        self.static = {}                                  # (line, lane) → learned static background
        self.reset()

    def reset(self):
        n = len(self.lanes_x)
        self.st = {"near": [LineState() for _ in range(n)],
                   "far": [LineState() for _ in range(n)]}
        self.far_hits = [deque() for _ in range(n)]       # (t, tip_y)
        self.far_tails = [deque(maxlen=4) for _ in range(n)]  # (t, tail_y) end of the bar at FAR
        self.queue = [deque() for _ in range(n)]          # [down_t, up_t|None, pressed?]
        self.prev_mn = None
        self.last_cut_t = None
        self.static = {}

    def sec_per_px(self):
        """Scroll speed (s/px): trimmed mean over many measurements.
        Individual measurements scatter by ±5 % (timestamp noise) and partly "snap"
        to a few values – a median then jumps between those values.
        At the beginning a start value helps, which fades after a few notes."""
        n = len(self.spp_samples)
        if not n:
            return DEFAULT_SPP
        xs = sorted(self.spp_samples)
        k = int(n * SPEED_TRIM)
        core = xs[k:n - k] or xs
        total, cnt = sum(core), len(core)
        if self.prior_active and n < PRIOR_SAMPLES:
            w = PRIOR_SAMPLES - n
            total += w * DEFAULT_SPP
            cnt += w
        return total / cnt

    def _slices(self, lane, line_y):
        cx = self.lanes_x[lane] - self.x0
        cy = line_y - self.y0
        return (slice(cy - BOX_HALF_H, cy + BOX_HALF_H + 1),
                slice(cx - BOX_HALF_W, cx + BOX_HALF_W + 1))

    def _line(self, mn, sat, blue, lane, which, line_y, t, cut, far_holding=False):
        s = self.st[which][lane]
        sl = self._slices(lane, line_y)
        m, sa = mn[sl], sat[sl]
        cfg = SCENES[self.scene]
        base = (m >= cfg["min_bright"]) & (sa <= cfg["max_sat"]) & (blue[sl] <= cfg["max_blue"])
        hit = self._static_filter((which, lane), m, base, s.on, t, cut) if cfg.get("static") else base
        rows = hit.mean(axis=1) >= ROW_FILLED
        c = BOX_HALF_H
        mid = slice(c - 1, c + 2)

        # count filled rows from the bottom; 1–2 empty rows (anti-aliasing,
        # narrow arrow tip) are bridged, real gaps are not
        d, gap = 0, 0
        for i, r in enumerate(rows[::-1]):
            if r:
                d, gap = i + 1, 0
            else:
                gap += 1
                if gap > MAX_ROW_GAP:
                    break
        if d and not rows[-1]:
            d = 0          # bottom row empty → nothing is coming in from below

        result = []
        if cut:
            # after a cut the old background is worthless
            s.d_prev = None
            s.bg_mid = None
            if s.on:
                if s.hold:
                    # hold until the end arrow has passed (if it was in the centre
                    # just now, it already counts as seen)
                    s.blind = True
                    s.seen_end = s.last_white or bool(rows[mid].any())
                else:
                    s.snap = None                       # determine again
            s.last_white = bool(rows[mid].any())
            if not s.on and not s.last_white and d == 0:
                s.bg_mid = (m[mid].copy(), sa[mid].copy())   # new background
            return result

        if not s.on:
            # tip reaches the line AND moves (not static background)
            if (d >= c and rows[mid].sum() >= 2
                    and s.d_prev is not None and d > s.d_prev):
                s.on = True
                s.snap = s.bg_mid      # None if unknown since a cut
                result.append(("tip", self._tip_y(s, d, len(rows), line_y, t)))
        else:
            white_mid = rows[mid].any()
            ended = False
            n = len(rows)
            above = np.where(rows[:n - d])[0] if d < n else np.array([], int)
            if (not (s.hold or s.blind) and d >= c and len(above) and not rows[n - d - 1]
                    and s.d_prev is not None and s.d_prev < c and d > s.d_prev):
                # new note right behind the previous one (gap only a few px):
                # the previous one is already above the line, the new tip has reached it
                result.append(("tail", line_y - BOX_HALF_H + above.max()))
                result.append(("tip", self._tip_y(s, d, n, line_y, t)))
                s.hold = s.seen_end = False
            elif s.blind:
                # after a cut in a hold note: wait until the end arrow has passed
                if white_mid:
                    s.seen_end = True
                elif s.seen_end:
                    ended = True
            elif not white_mid:
                bg_rule = cfg["bar_gray"]
                gray_bar = False
                if bg_rule:
                    lo, hi, ms = bg_rule
                    g = (m[mid] >= lo) & (m[mid] <= hi) & (sa[mid] <= ms)
                    if cfg.get("static") and (which, lane) in self.static:
                        ref = self.static[(which, lane)]["ref"][mid]
                        known = ref != STATIC_OFF
                        # in front of known static background: bar = pixel deviates from the resting value
                        g = np.where(known, np.abs(m[mid].astype(np.int16) - ref) >= STATIC_BAR_DELTA, g)
                    gray_bar = g.mean(axis=1).max() >= ROW_FILLED
                if gray_bar:
                    s.hold = True          # clearly the grey hold bar
                elif s.snap is None:
                    if far_holding:
                        # background unknown, but a bar is visibly there
                        s.hold = s.blind = True
                        s.seen_end = False
                    else:
                        s.snap = (m[mid].copy(), sa[mid].copy())   # the next frame decides
                else:
                    # no white arrow any more – hold bar?
                    bm, bs = s.snap
                    cm, cs = m[mid].astype(np.int16), sa[mid].astype(np.int16)
                    bar = ((cm - bm > BAR_DIFF) & ((cs < 40) | (cs < bs - BAR_SAT_DROP)))
                    if bar.mean(axis=1).max() >= ROW_FILLED:
                        s.hold = True
                    else:
                        ended = True
            if ended:
                s.release()
                above = np.where(rows[:c])[0]
                tail_y = (line_y - BOX_HALF_H + above.max()) if len(above) else line_y - BOX_HALF_H
                result.append(("tail", tail_y))
        if not s.on and not rows[mid].any() and d == 0:
            s.bg_mid = (m[mid].copy(), sa[mid].copy())
        if s.d_prev != d:
            s.t_prev = t          # time of the last change (≈ new game frame)
        s.d_prev = d
        s.last_white = bool(rows[mid].any())
        return result

    def _static_filter(self, key, m, base, active, t, cut):
        """Masks out statically bright background pixels (see STATIC_*)."""
        st = self.static.get(key)
        if st is None or st["ref"].shape != m.shape or cut:
            st = {"ref": np.full(m.shape, STATIC_OFF, np.int16), "cnt": np.zeros(m.shape),
                  "prev": m.astype(np.int16), "t": t, "n": 0}
            self.static[key] = st
            return base
        hit = base & (m >= st["ref"] + STATIC_DELTA)
        dt = min(t - st["t"], 0.1)
        st["t"] = t
        mi = m.astype(np.int16)
        unchanged = np.abs(mi - st["prev"]) <= STATIC_STABLE
        st["prev"] = mi
        if not active:
            st["cnt"] = np.where(base & unchanged, st["cnt"] + dt, 0.0)
            learn = (st["cnt"] >= STATIC_S) & (st["ref"] == STATIC_OFF)
            st["ref"] = np.where(learn, mi, st["ref"])
            forget = (~base) & (st["ref"] != STATIC_OFF)
            if forget.any():
                st["ref"][forget] = STATIC_OFF
            n = int((st["ref"] != STATIC_OFF).sum())
            if abs(n - st["n"]) >= 10:
                st["n"] = n
                self.log.append((t, key[1], "statisch_" + key[0], n, ""))
        return hit

    def _tip_y(self, s, d, n, line_y, t):
        tip_y = line_y + BOX_HALF_H - d + 1
        if d == n:
            # tip already above the window → extrapolate from the last measurement
            spp = self.sec_per_px()
            if s.d_prev and spp:
                prev_tip = line_y + BOX_HALF_H - s.d_prev + 1
                tip_y = min(tip_y, prev_tip - (t - s.t_prev) / spp)
        return tip_y

    def process(self, rgb, t):
        rgb = rgb.astype(np.int16)
        mn = rgb.min(axis=2)
        sat = rgb.max(axis=2) - mn
        blue = rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1])
        cut = (self.prev_mn is not None
               and (np.abs(mn - self.prev_mn) > CUT_PIXEL_DIFF).mean() > CUT_FRACTION)
        if not cut and self.prev_mn is not None:
            cfg = SCENES[self.scene]
            ch = np.abs(mn - self.prev_mn) > LANE_CUT_DIFF
            n_lanes = 0
            for lane in range(len(self.lanes_x)):
                fr = []
                for ly in (cfg.get("near", LINE_NEAR), cfg["far"]):
                    sl = self._slices(lane, ly)
                    fr.append(ch[sl].mean())
                if sum(fr) / len(fr) > LANE_CUT_FRACTION:
                    n_lanes += 1
            cut = n_lanes >= LANE_CUT_MIN_LANES
        self.prev_mn = mn
        if cut:
            self.cuts += 1
            self.log.append((t, -1, "cut", "", ""))
            self.last_cut_t = t
        for lane in range(len(self.lanes_x)):
            # ── FAR: time + position of the tip (for the speed) ──
            for kind, y in self._line(mn, sat, blue, lane, "far", SCENES[self.scene]["far"], t, cut):
                if kind == "tip":
                    self.far_hits[lane].append((t, y))
                else:
                    self.far_tails[lane].append((t, y))
                    self.log.append((t, lane, "tail_far", y, ""))
                    self._far_provisional(lane, t, y)
            while self.far_hits[lane] and t - self.far_hits[lane][0][0] > PAIR_WINDOW_S:
                self.far_hits[lane].popleft()

            # ── NEAR: press / release ──
            f = self.st["far"][lane]
            evs = self._line(mn, sat, blue, lane, "near", SCENES[self.scene].get("near", LINE_NEAR), t, cut,
                             far_holding=f.on and (f.hold or f.blind))
            off = (self.offset_ms + self.lane_off_ms[lane]) / 1000
            for kind, y in evs:
                self._handle(lane, kind, y, t, off)

    def _far_provisional(self, lane, t, y):
        """End of the bar seen at FAR → schedule the release provisionally right away (instead of waiting
        for NEAR; after cuts / with a bright background NEAR sometimes only arrives seconds later).
        NEAR refines the value later, as long as the key is still pressed."""
        q = self.queue[lane]
        if not q:
            return
        n = q[-1]
        if n[1] is not None:
            return
        off = (self.offset_ms + self.lane_off_ms[lane]) / 1000
        down_t = n[0] - off
        spp = n[3] or self.sec_per_px()
        if not spp or t < down_t + 0.15:
            return                          # does not belong to this hold note
        est_f = t + spp * ((y - NOTE_HEIGHT / 2) - RECEPTOR_CENTER)
        if est_f - down_t < 0.3:
            return                          # short note, no hold
        n[1] = max(est_f + off, n[0] + TAP_HOLD_S)
        if len(n) == 4:
            n.append("vorlaeufig")
        self.log.append((t, lane, "vorlaeufig", est_f - down_t, ""))

    def _handle(self, lane, kind, y, t, off):
        q = self.queue[lane]
        if kind == "tip":
            spp, pair = self._speed_sample(lane, t, y)
            down_t = t + (spp * (y - RECEPTOR_TOP) if spp else 0)
            if spp and pair:
                # second, independent estimate from the FAR line → halves the measurement noise
                alt = pair[0] + spp * (pair[1] - RECEPTOR_TOP)
                if abs(alt - down_t) < PAIR_AVG_MAX_DIFF_S:
                    down_t = (down_t + alt) / 2
            down_t += off
            if q:
                prev = q[-1]
                if prev[1] is None or prev[1] > down_t - RELEASE_GAP_S:
                    prev[1] = max(prev[0] + ABS_MIN_HOLD_S, down_t - RELEASE_GAP_S)
            q.append([down_t, None, False, spp])
            self.log.append((t, lane, "tip", y, spp))
        else:
            if q and (q[-1][1] is None or (len(q[-1]) > 4 and q[-1][1] > t)):
                spp = q[-1][3] or self.sec_per_px() or 0
                up_t = self._release_time(lane, q[-1][0] - off, t, y, spp) + off
                q[-1][1] = max(up_t, q[-1][0] + TAP_HOLD_S)

    def _release_time(self, lane, down_t, t, y, spp):
        """When should the key be released? From two measurements (end of the
        bar at the NEAR and at the FAR window). Agreeing → mean (less noise);
        disagreeing → the one that matches the previous hold lengths."""
        est_n = t + spp * ((y - NOTE_HEIGHT / 2) - RECEPTOR_CENTER)
        self.log.append((t, lane, "tail_near", y, est_n))
        far = None
        for tf, yf in reversed(self.far_tails[lane]):
            if 0.03 < t - tf < FAR_TAIL_MAX_AGE_S and tf > down_t:
                far = (tf, yf)
                break
        self.far_tails[lane].clear()
        if far is None or not spp:
            return est_n
        est_f = far[0] + spp * ((far[1] - NOTE_HEIGHT / 2) - RECEPTOR_CENTER)
        if est_n - down_t < 0.12 and est_f - down_t < 0.12:
            return est_n                  # short note, only the minimum hold time matters
        if abs(est_n - est_f) <= REL_AGREE_S:
            chosen = (est_n + est_f) / 2
        else:
            hist = self.hold_hist
            dn = min((abs(est_n - down_t - h) for h in hist), default=None)
            df = min((abs(est_f - down_t - h) for h in hist), default=None)
            if dn is not None and abs(dn - df) > 0.004:
                chosen = est_n if dn < df else est_f
            elif self.last_cut_t is not None and far[0] < self.last_cut_t <= t:
                chosen = est_f            # FAR came before the cut → cleaner
            elif est_n - est_f > LATE_NEAR_S:
                chosen = est_f            # NEAR came much later (after an unnoticed cut) → FAR wins
            else:
                chosen = est_n
            self.log.append((t, lane, "tail_uneinig", est_n - est_f, chosen))
        if chosen - down_t > 0.12:
            self.hold_hist.append(chosen - down_t)
        return chosen

    def _speed_sample(self, lane, t, y):
        """Returns (s/px, FAR measurement point).

        The scroll speed is constant within a song; individual measurements
        only fluctuate due to timestamp noise (±4 ms). That is why the
        average of the recent measurements always counts. If a note deviates by
        more than 12 %, it is ignored as an outlier. If two notes in a row confirm
        the new tempo, their own measurement is used; after three the speed is replaced.
        """
        spp = self.sec_per_px()
        hits = self.far_hits[lane]
        cand = [(tf, yf) for tf, yf in hits if yf > y and t > tf]
        if not cand:
            hits.clear()
            return spp, None
        if spp:
            tf, yf = min(cand, key=lambda h: abs((t - h[0]) / (h[1] - y) - spp))
        else:
            tf, yf = cand[0]
        while hits and hits[0][0] <= tf:
            hits.popleft()
        if self.last_cut_t is not None and tf < self.last_cut_t <= t:
            return spp, None              # measurement spans a camera cut → unreliable
        sample = (t - tf) / (yf - y)

        if not spp or len(self.spp_samples) < 3:
            self.spp_samples.append(sample)
            return self.sec_per_px(), None
        ratio = sample / spp
        if abs(ratio - 1) <= SPEED_TOLERANCE:
            self.pending_speed.clear()
            self.spp_samples.append(sample)
            return self.sec_per_px(), (tf, yf)
        if not (1 / SPEED_MAX_JUMP <= ratio <= SPEED_MAX_JUMP):
            return spp, None              # implausible (wrongly paired) → ignore
        # clear deviation: only believe it once several notes confirm it
        self.pending_speed.append(sample)
        if (len(self.pending_speed) >= 3
                and max(self.pending_speed) / min(self.pending_speed) < 1 + SPEED_TOLERANCE / 2):
            self.spp_samples.clear()
            self.spp_samples.extend(self.pending_speed)
            self.prior_active = False
            self.pending_speed.clear()
            self.speed_changes += 1
            return self.sec_per_px(), None
        if (len(self.pending_speed) >= 2
                and max(self.pending_speed) / min(self.pending_speed) < 1 + SPEED_TOLERANCE / 2):
            return sample, None           # two notes in a row confirm the new tempo
        return spp, None                  # single outlier (e.g. after a cut) → average

    def hold_cap(self):
        """Longest plausible hold duration. The piano scene has a real ~3.2 s note at the end,
        so only a coarse emergency brake (4.5 s) instead of a median-based one; otherwise MAX_HOLD_S."""
        return min(MAX_HOLD_S, HOLD_CAP_KLAVIER_S) if self.scene == "KLAVIER" else MAX_HOLD_S

    def next_due(self):
        times = []
        for q in self.queue:
            if q:
                n = q[0]
                x = n[0] if not n[2] else n[1]
                if x is not None:
                    times.append(x)
        return min(times) if times else None

    def due_events(self, t):
        out = []
        for lane, q in enumerate(self.queue):
            while q:
                note = q[0]
                if not note[2]:
                    if t < note[0]:
                        break
                    note[2] = True
                    out.append((lane, "down"))
                    continue
                if note[1] is None:
                    if t - note[0] > self.hold_cap():
                        note[1] = t
                        self.log.append((t, lane, "notbremse", "", ""))
                    else:
                        break
                if t < note[1]:
                    break
                out.append((lane, "up"))
                q.popleft()
                break
        return out


# ─────────────────────────── Linux part ───────────────────────────────
def main():
    import mss
    import mss.tools
    import evdev
    from evdev import UInput, ecodes as e

    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        print("⚠  Wayland session detected – if debug.png is black, use an X11 session.\n")

    key_codes = [e.KEY_LEFT, e.KEY_DOWN, e.KEY_UP, e.KEY_RIGHT]
    try:
        ui = UInput({e.EV_KEY: key_codes}, name="virtuoso-bot")
    except (PermissionError, evdev.uinput.UInputError) as err:
        sys.exit(f"No access to /dev/uinput ({err}). Do the setup described at the top of the script.")
    time.sleep(1.0)

    keyboards = []
    for path in evdev.list_devices():
        try:
            d = evdev.InputDevice(path)
        except PermissionError:
            continue
        caps = d.capabilities().get(e.EV_KEY, [])
        if e.KEY_F8 in caps and e.KEY_A in caps and d.name != "virtuoso-bot":
            keyboards.append(d)
    if not keyboards:
        sys.exit("No readable keyboard – are you in the 'input' group (logged in again)?")

    def send(lane, down):
        ui.write(e.EV_KEY, key_codes[lane], 1 if down else 0)
        ui.syn()

    def release_all():
        for lane in range(4):
            send(lane, False)

    with mss.mss() as sct:
        mon = sct.monitors[MONITOR]
        ox, oy = mon["left"] + X_SHIFT, mon["top"] + Y_SHIFT
        pad = BOX_HALF_W + 4
        start = "AUDITION"
        for a in sys.argv[1:]:
            if a.upper() in SCENES:
                start = a.upper()
        near0 = SCENES[start].get("near", LINE_NEAR)
        far0 = max(SCENES[start]["far"], LINE_FAR_MAX) if start != "KLAVIER" else SCENES[start]["far"]
        top = near0 - BOX_HALF_H - 4
        region = {"left": ox + min(LANES_X) - pad, "top": oy + top,
                  "width": max(LANES_X) - min(LANES_X) + 2 * pad,
                  "height": far0 - near0 + 2 * BOX_HALF_H + 9}
        # F5 only switches between scenes that fit into the same capture region
        cycle = [n for n, c in SCENES.items() if (c.get("near", LINE_NEAR) == near0)] if start != "KLAVIER" else ["KLAVIER"]
        det = Detector(LANES_X, y0=top, x0=min(LANES_X) - pad, scene=start)

        def grab(r):
            return np.asarray(sct.grab(r))[:, :, 2::-1]   # BGRA → RGB

        def debug_png():
            """Runs entirely in a background thread so the bot does not miss any frames
            (full-screen grab + PNG encoding would otherwise take ~0.3–0.4 s)."""
            scene = det.scene
            far_y = SCENES[scene]["far"]
            near_y = SCENES[scene].get("near", LINE_NEAR)

            def work():
                try:
                    full = {"left": ox + 440, "top": oy, "width": 2560, "height": 1440}
                    with mss.mss() as s2:
                        img = np.asarray(s2.grab(full))[:, :, 2::-1].copy()
                    red = (255, 0, 0)
                    for x in LANES_X:
                        x0, x1 = x - 440 - BOX_HALF_W - 1, x - 440 + BOX_HALF_W + 1
                        for ly in (near_y, far_y):
                            y0, y1 = ly - BOX_HALF_H - 1, ly + BOX_HALF_H + 1
                            img[y0, x0:x1 + 1] = red
                            img[y1, x0:x1 + 1] = red
                            img[y0:y1 + 1, x0] = red
                            img[y0:y1 + 1, x1] = red
                    mss.tools.to_png(img.tobytes(), (2560, 1440), level=1, output="debug.png")
                    hint = "  ⚠ image is black → use an X11 session!" if img.max() < 10 else ""
                    print(f"\n📸 debug.png saved{hint}")
                except Exception as exc:
                    print(f"\n📸 debug.png failed: {exc}")

            threading.Thread(target=work, daemon=True).start()

        logf = open("virtuoso_log.csv", "w", buffering=1)
        logf.write("zeit_s;spur;ereignis;tip_y;s_pro_px\n")
        t0 = time.perf_counter()

        def flush_log():
            for (lt, ln, ev, y, spp) in det.log:
                if ev == "urteil":
                    ys = "%d/%d/%d" % tuple(round(c) for c in y)     # colour of the brightest pixels (R/G/B)
                    ss = str(spp)                                      # number of bright text pixels
                elif ev.startswith("tail"):
                    # y = end position (if disagreeing: difference NEAR−FAR in ms),
                    # last column = planned release in ms from now
                    ys = (f"{y * 1000:.1f}" if ev == "tail_uneinig" else f"{y:.1f}") if y != "" else ""
                    ss = f"{(spp - lt) * 1000:.1f}" if spp not in ("", None) else ""
                else:
                    ys = f"{y:.1f}" if y != "" else ""
                    ss = f"{spp * 1000:.4f}" if spp not in ("", None) else ""
                logf.write(f"{lt - t0:.4f};{ln};{ev};{ys};{ss}\n")
            det.log.clear()

        enabled = False
        presses = 0
        judge_pending = []        # (read time, lane)
        frame_time, last_frame = 0.005, time.perf_counter()
        last_status = 0.0
        print("Ready.  F8 = start/stop, F5 = scene, F6/F7 = timing, F9 = debug.png, Ctrl+C = quit")
        print(f"Scene: {det.scene}\n")

        try:
            while True:
                ready, _, _ = select.select(keyboards, [], [], 0 if enabled else 0.01)
                for dev in ready:
                    try:
                        events = list(dev.read())
                    except (BlockingIOError, OSError):
                        continue
                    for ev in events:
                        if ev.type != e.EV_KEY or ev.value != 1:
                            continue
                        if ev.code == e.KEY_F8:
                            enabled = not enabled
                            release_all()
                            det.reset()
                            print("\n▶ Bot ON" if enabled else "\n■ Bot OFF")
                        elif ev.code == e.KEY_F5:
                            i = cycle.index(det.scene) if det.scene in cycle else -1
                            det.scene = cycle[(i + 1) % len(cycle)]
                            print(f"\nScene: {det.scene}")
                        elif ev.code == e.KEY_F6:
                            det.offset_ms -= 5
                        elif ev.code == e.KEY_F7:
                            det.offset_ms += 5
                        elif ev.code == e.KEY_F3:
                            det.lane_off_ms[3] -= 5
                        elif ev.code == e.KEY_F4:
                            det.lane_off_ms[3] += 5
                        elif ev.code == e.KEY_F9:
                            debug_png()

                if not enabled:
                    continue

                frame = grab(region)
                t = time.perf_counter()
                det.process(frame, t)

                while True:
                    now = time.perf_counter()
                    for lane, kind in det.due_events(now):
                        send(lane, kind == "down")
                        presses += kind == "down"
                        det.log.append((now, lane, kind, "", ""))
                        if JUDGE_LOG and kind == "down":
                            for dly in JUDGE_DELAYS_S:
                                judge_pending.append((now + dly, lane))
                    nxt = det.next_due()
                    if nxt is None or nxt - now > frame_time * 1.2:
                        break
                    while time.perf_counter() < nxt:
                        pass
                if judge_pending:
                    now = time.perf_counter()
                    nxt = det.next_due()
                    if nxt is None or nxt - now > 0.015:      # only read when nothing time-critical is due
                        for i, (rt, jl) in enumerate(judge_pending):
                            if rt <= now:
                                judge_pending.pop(i)
                                jr = {"left": ox + LANES_X[jl] + JUDGE_DX - JUDGE_HALF_W, "top": oy + JUDGE_TOP,
                                      "width": 2 * JUDGE_HALF_W, "height": JUDGE_H}
                                jimg = grab(jr).astype(np.int16)
                                jmx = jimg.max(axis=2)
                                sel = jmx >= max(150, int(np.percentile(jmx, 93)))
                                nb = int(sel.sum())
                                col = tuple(float(jimg[:, :, k][sel].mean()) for k in range(3)) if nb else (0.0, 0.0, 0.0)
                                det.log.append((now, jl, "urteil", col, nb))
                                break
                if len(judge_pending) > 40:
                    del judge_pending[:-40]
                frame_time = 0.9 * frame_time + 0.1 * (time.perf_counter() - last_frame)
                last_frame = time.perf_counter()

                if t - last_status > 0.5:
                    flush_log()
                    spp = det.sec_per_px()
                    speed = f"{1 / spp:.0f} px/s" if spp else "–"
                    print(f"\r{det.scene:8s} | Offset {det.offset_ms:+4d} ms (→ {det.lane_off_ms[3]:+d}) | Speed {speed:>9} | "
                          f"Frame {frame_time * 1000:4.1f} ms | Cuts {det.cuts:3d} | Tempo changes {det.speed_changes} | "
                          f"Presses {presses:4d}   ", end="", flush=True)
                    last_status = t
        except KeyboardInterrupt:
            print("\nQuit.")
        finally:
            release_all()
            ui.close()
            flush_log()
            logf.close()


if __name__ == "__main__":
    main()
