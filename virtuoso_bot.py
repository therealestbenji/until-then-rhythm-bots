"""
Until Then – Virtuoso-Bot (Audition Day / Klavier-Minispiel) – LINUX-Version
============================================================================
Für Arch, in einer X11-Session (z. B. Openbox).

Einmalige Einrichtung
---------------------
  sudo pacman -S python-numpy python-evdev
  python -m venv --system-site-packages ~/.venvs/utbot
  ~/.venvs/utbot/bin/pip install mss

  echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' \\
      | sudo tee /etc/udev/rules.d/99-uinput.rules
  echo uinput | sudo tee /etc/modules-load.d/uinput.conf
  sudo usermod -aG input $USER
  → einmal ab- und wieder anmelden

Start:   ~/.venvs/utbot/bin/python virtuoso_bot.py            (Audition)
         ~/.venvs/utbot/bin/python virtuoso_bot.py klavier     (The Missing Piece: weißes Klavier)

Funktionsweise (v4 – unabhängig vom Hintergrund)
-----------------------------------------------
Die Noten sind fast reinweiß und farblos.  Der Bot erkennt sie an ihrer
absoluten Helligkeit – NICHT mehr per Vergleich mit einem Referenzbild –
und nimmt nur Dinge als Note, die sich nach OBEN BEWEGEN.  Helles, aber
stillstehendes Zeug im Hintergrund (Schriftzug, Hemd …) und Kamera-
schnitte werden dadurch ignoriert.  Die Position der Notenspitze wird
pixelgenau gemessen, die Taste millisekundengenau gedrückt.

v5.2 – "The Missing Piece" (weißes Klavier):
Der Klavierdeckel ragt oben in die Spuren 3 und 4 und sieht aus wie eine Note / ein Halte-Balken.
Darum gibt es die Szene KLAVIER: Sie misst weiter unten (Nah-Linie y=400, Fern-Linie y=540), wo in
beiden Test-Screenshots keine notenhellen Pixel im Leerlauf liegen. Start mit dem Argument "klavier".
(Der Versuch, den Deckel pixelweise zu "lernen", hat im Spiel nicht funktioniert und ist per
SCENES[...]["static"] ausgeschaltet.)

v5.3: Halte-Enden nach unbemerktem Kameraschnitt: (1) zweiter Schnitt-Detektor (≥3 von 4 Spuren
ändern ihre Messfenster gleichzeitig), (2) FAR-Ende wird bis 1 s lange als Zeuge akzeptiert und gewinnt,
wenn NEAR >150 ms später kommt (im Log: Loslassen bis 0,5 s zu spät → MISS).

Hotkeys (global)
----------------
  F8   Bot an/aus (kann jederzeit eingeschaltet werden)
  F5   Szene umschalten:  AUDITION (Standard)  ↔  ZIMMER (dunkle Übungsszene)
  F6   Timing 5 ms FRÜHER      F7   Timing 5 ms SPÄTER
  F3   rechte Spur 5 ms FRÜHER F4   rechte Spur 5 ms SPÄTER (Zusatz-Offset nur für →)
  F9   Debug-Screenshot (debug.png) mit eingezeichneten Messfenstern
       (läuft im Hintergrund; trotzdem lieber nicht mitten im Lied drücken)
  Strg+C im Terminal: beenden

Jeder Lauf schreibt virtuoso_log.csv (erkannte Noten, Tastendrücke,
Kameraschnitte) – bei Problemen einfach mitschicken.
"""

import os
import select
import statistics
import sys
import threading
import time
from collections import deque

import numpy as np

# ─────────────────────────── KONFIGURATION ────────────────────────────
MONITOR = 1          # mss-Monitornummer
X_SHIFT = 0          # Verschiebung, falls die Kästchen in debug.png danebensitzen
Y_SHIFT = 0

LANES_X = [595, 741, 887, 1033]   # Mitte der Ziel-Pfeile: links, unten, oben, rechts
RECEPTOR_TOP = 69                 # Oberkante der Ziel-Pfeile (y)
RECEPTOR_CENTER = 127             # Mitte der Ziel-Pfeile (y)
NOTE_HEIGHT = 116                 # Höhe eines Pfeils in px

LINE_NEAR = 290      # Messlinie nahe am Ziel (unter der PERFECT/MISS-Schrift)
LINE_FAR_MAX = 420   # zweite Messlinie weiter unten (für die Geschwindigkeit), je Szene s. u.
BOX_HALF_W = 8       # Messfenster je Linie: 17 px breit …
BOX_HALF_H = 32      # … 65 px hoch (groß genug, auch wenn das Spiel nur 60 FPS hat
                     # und die Noten 30+ px pro Frame springen)

# Was als "Notenpixel" zählt – je Szene (F5 schaltet um).
# Gemessen an 4 Audition-Screenshots:
#   Noten:  ~205–250 hell (links durch die Vignette dunkler), Sättigung ≤ 15,
#           nie blaustichig (Blau höchstens ein paar Punkte über Rot/Grün)
#   Halte-Balken: deckendes Neutralgrau ~200 → zählt wie eine Note
#   Schriftzug "AUDITIONS": ≤ 205, aber lila (Blau 8–20 über Rot/Grün) → fällt raus
#   lila Streifen / Nebel: ≤ ~170 oder Sättigung ≥ 35 → fällt raus
SCENES = {
    # Linien >116 px auseinander → ein Pfeil verdeckt nie beide gleichzeitig
    "AUDITION": {"min_bright": 180, "max_sat": 18, "max_blue": 8, "far": 420,
                 "bar_gray": (150, 200, 10)},
    # Übungszimmer: ganze Szene abgedunkelt, Noten nur ~150–210
    # (im Zimmer liegt ab y≈413 der helle Laptop hinter der rechten Spur)
    "ZIMMER": {"min_bright": 145, "max_sat": 30, "max_blue": 255, "far": 390,
               "bar_gray": None},
    # "The Missing Piece": weißes Klavier (Deckel) ragt oben in die Spuren 3+4 (y ≈ 240–370).
    # Dort misst der Bot gar nicht, sondern weiter unten (Leerlauf-Test an zwei debug.png:
    # y 368–432 und 508–572 sind in allen vier Spuren frei von notenhellen Pixeln).
    "KLAVIER": {"min_bright": 180, "max_sat": 18, "max_blue": 8, "far": 540, "near": 400,
                "bar_gray": (150, 200, 10)},
}
ROW_FILLED = 0.5          # Zeile belegt, wenn ≥ 50 % ihrer Pixel Notenpixel sind
MAX_ROW_GAP = 2           # so viele leere Zeilen innerhalb eines Pfeils werden ignoriert

# Halte-Balken (halbtransparent, oft nicht "weiß genug"): gilt als vorhanden,
# solange die Mitte heller/farbloser ist als direkt bevor die Note kam.
BAR_DIFF = 22
BAR_SAT_DROP = 25

# Statischer Hintergrund (z. B. weißes Klavier / Deckel, das ins Spielfeld ragt):
# Ein Pixel, das länger als STATIC_S unverändert "notenhell" ist, während auf der Spur gerade
# keine Note läuft, gilt als Hintergrund. Es zählt dann nur noch als Note, wenn es um
# STATIC_DELTA heller wird als sein gelernter Ruhewert. Nach Kameraschnitten wird neu gelernt.
STATIC_S = 0.6
STATIC_STABLE = 8         # so wenig darf sich die Helligkeit zwischen zwei Frames ändern
STATIC_DELTA = 14
STATIC_BAR_DELTA = 4      # Halte-Balken vor statischem Hintergrund: mind. so viel Abweichung vom Ruhewert
STATIC_OFF = -9999

LANE_CUT_DIFF = 30          # zweiter Schnitt-Detektor: Messfenster-Pixel gelten ab dieser Änderung als verändert …
LANE_CUT_FRACTION = 0.30    # … wenn im Mittel von NAH+FERN so viel Anteil einer Spur verändert ist …
LANE_CUT_MIN_LANES = 3      # … und das in mindestens so vielen Spuren gleichzeitig passiert
CUT_PIXEL_DIFF = 40       # Pixel gilt als "verändert" ab dieser Helligkeitsänderung …
CUT_FRACTION = 0.5        # … und ab diesem Anteil veränderter Pixel ist es ein Kameraschnitt

TIMING_OFFSET_MS = 0      # + = später, − = früher (live mit F6/F7) → gefundenen Wert hier eintragen
LANE_OFFSET_MS = [0, 0, 0, 0]   # Zusatz-Offset je Spur (links, unten, oben, rechts), live: F3/F4 = rechts
TAP_HOLD_S = 0.040        # normale Note: so lange wird die Taste gehalten
RELEASE_GAP_S = 0.018     # min. Pause zwischen Loslassen und nächstem Drücken (gleiche Spur)
ABS_MIN_HOLD_S = 0.012
MAX_HOLD_S = 8.0
PAIR_WINDOW_S = 2.0
SPEED_SAMPLES = 150         # Mittelwert über so viele letzte Messungen
SPEED_TOLERANCE = 0.12    # Abweichung, ab der eine Note ihre eigene Geschwindigkeit bekommt
SPEED_MAX_JUMP = 1.8      # größere Sprünge gelten als Messfehler
SPEED_TRIM = 0.15          # getrimmter Mittelwert: so viel Anteil unten/oben verwerfen
PRIOR_SAMPLES = 4         # Startwert zählt wie so viele Messungen und verblasst dann
DEFAULT_SPP = 0.000727      # Startwert (s/px), bis die ersten Noten gemessen sind
# Wertung (PERFECT/GREAT-Text unter den Pfeilen) mitlesen und ins Log schreiben
JUDGE_LOG = True
JUDGE_TOP, JUDGE_H = 222, 36         # y-Bereich des Wertungstextes (Spielkoordinaten)
JUDGE_HALF_W, JUDGE_DX = 62, 5      # halbe Breite / Versatz zur Spurmitte
JUDGE_DELAYS_S = (0.09, 0.22)       # so lange nach dem Drücken wird gelesen
REL_AGREE_S = 0.006       # FAR- und NEAR-Loslass-Schätzung gelten ab dieser Abweichung als uneinig
HOLD_CAP_KLAVIER_S = 4.5
HOLD_CAP_MARGIN_S = 0.40      # Notbremse: Halte-Note länger als Median der letzten Haltelängen + so viel → loslassen
HOLD_CAP_MIN_SAMPLES = 4
FAR_TAIL_MAX_AGE_S = 1.0      # so alt darf das FAR-Ende beim NEAR-Ende sein (nach Schnitt kommt NEAR oft viel später)
LATE_NEAR_S = 0.15            # liegt NEAR so viel später als FAR (und keine Haltelängen-Historie entscheidet) → FAR
PAIR_AVG_MAX_DIFF_S = 0.012   # beide Schätzungen müssen so nah beieinander liegen, sonst nur NEAR
# ───────────────────────────────────────────────────────────────────────


class LineState:
    def __init__(self):
        self.on = False
        self.d_prev = None        # Tiefe (belegte Zeilen von unten) im letzten Frame
        self.t_prev = 0.0
        self.snap = None          # Hintergrund der Fenstermitte kurz vor der Note
        self.bg_mid = None        # zuletzt gesehener Hintergrund der Mitte (ohne Note)
        self.hold = False         # Halte-Balken bestätigt
        self.blind = False        # Schnitt während Halte-Note → bis Endpfeil halten
        self.seen_end = False
        self.last_white = False   # war im letzten Frame ein weißer Pfeil in der Mitte?

    def release(self):
        self.on = self.hold = self.blind = self.seen_end = False


class Detector:
    """Reine Logik ohne OS-Abhängigkeit (dadurch testbar)."""

    def __init__(self, lanes_x, y0, x0, scene="AUDITION"):
        self.lanes_x = lanes_x
        self.y0, self.x0 = y0, x0
        self.offset_ms = TIMING_OFFSET_MS
        self.lane_off_ms = list(LANE_OFFSET_MS)
        self.last_cut_t = None
        self.scene = scene
        self.hold_hist = deque(maxlen=12)                 # zuletzt bestätigte Haltelängen (s)
        self.prior_active = True                          # Startwert für Geschwindigkeit nutzen
        self.spp_samples = deque(maxlen=SPEED_SAMPLES)    # Sekunden pro Pixel
        self.pending_speed = deque(maxlen=3)
        self.speed_changes = 0
        self.log = []                                     # für virtuoso_log.csv
        self.cuts = 0
        self.static = {}                                  # (Linie, Spur) → gelernter statischer Hintergrund
        self.reset()

    def reset(self):
        n = len(self.lanes_x)
        self.st = {"near": [LineState() for _ in range(n)],
                   "far": [LineState() for _ in range(n)]}
        self.far_hits = [deque() for _ in range(n)]       # (t, tip_y)
        self.far_tails = [deque(maxlen=4) for _ in range(n)]  # (t, tail_y) Ende des Balkens am FAR
        self.queue = [deque() for _ in range(n)]          # [down_t, up_t|None, gedrückt?]
        self.prev_mn = None
        self.last_cut_t = None
        self.static = {}

    def sec_per_px(self):
        """Scroll-Geschwindigkeit (s/px): getrimmter Mittelwert über viele Messungen.
        Einzelmessungen streuen um ±5 % (Zeitstempel-Rauschen) und sind teils auf
        wenige Werte "eingerastet" – ein Median springt dann zwischen diesen Werten.
        Am Anfang hilft ein Startwert, der nach ein paar Noten verblasst."""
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

        # belegte Zeilen von unten zählen; 1–2 leere Zeilen (Kantenglättung,
        # schmale Pfeilspitze) werden überbrückt, echte Lücken nicht
        d, gap = 0, 0
        for i, r in enumerate(rows[::-1]):
            if r:
                d, gap = i + 1, 0
            else:
                gap += 1
                if gap > MAX_ROW_GAP:
                    break
        if d and not rows[-1]:
            d = 0          # unterste Zeile leer → nichts kommt von unten herein

        result = []
        if cut:
            # Nach einem Schnitt ist der alte Hintergrund wertlos
            s.d_prev = None
            s.bg_mid = None
            if s.on:
                if s.hold:
                    # Halten bis der Endpfeil vorbei ist (war er gerade in der Mitte,
                    # zählt er schon als gesehen)
                    s.blind = True
                    s.seen_end = s.last_white or bool(rows[mid].any())
                else:
                    s.snap = None                       # neu bestimmen
            s.last_white = bool(rows[mid].any())
            if not s.on and not s.last_white and d == 0:
                s.bg_mid = (m[mid].copy(), sa[mid].copy())   # neuer Hintergrund
            return result

        if not s.on:
            # Spitze erreicht die Linie UND bewegt sich (nicht statischer Hintergrund)
            if (d >= c and rows[mid].sum() >= 2
                    and s.d_prev is not None and d > s.d_prev):
                s.on = True
                s.snap = s.bg_mid      # None, falls seit einem Schnitt unbekannt
                result.append(("tip", self._tip_y(s, d, len(rows), line_y, t)))
        else:
            white_mid = rows[mid].any()
            ended = False
            n = len(rows)
            above = np.where(rows[:n - d])[0] if d < n else np.array([], int)
            if (not (s.hold or s.blind) and d >= c and len(above) and not rows[n - d - 1]
                    and s.d_prev is not None and s.d_prev < c and d > s.d_prev):
                # Neue Note direkt hinter der vorigen (Lücke nur wenige px):
                # vorige ist schon über der Linie, neue Spitze hat sie erreicht
                result.append(("tail", line_y - BOX_HALF_H + above.max()))
                result.append(("tip", self._tip_y(s, d, n, line_y, t)))
                s.hold = s.seen_end = False
            elif s.blind:
                # nach Schnitt in Halte-Note: warten, bis der Endpfeil durch ist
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
                        # Vor bekanntem statischem Hintergrund: Balken = Pixel weicht vom Ruhewert ab
                        g = np.where(known, np.abs(m[mid].astype(np.int16) - ref) >= STATIC_BAR_DELTA, g)
                    gray_bar = g.mean(axis=1).max() >= ROW_FILLED
                if gray_bar:
                    s.hold = True          # eindeutig der graue Halte-Balken
                elif s.snap is None:
                    if far_holding:
                        # Hintergrund unbekannt, aber es ist sichtbar ein Balken da
                        s.hold = s.blind = True
                        s.seen_end = False
                    else:
                        s.snap = (m[mid].copy(), sa[mid].copy())   # nächster Frame entscheidet
                else:
                    # kein weißer Pfeil mehr – Halte-Balken?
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
            s.t_prev = t          # Zeitpunkt der letzten Änderung (≈ neuer Spiel-Frame)
        s.d_prev = d
        s.last_white = bool(rows[mid].any())
        return result

    def _static_filter(self, key, m, base, active, t, cut):
        """Blendet statisch helle Hintergrundpixel aus (siehe STATIC_*)."""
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
            # Spitze schon über dem Fenster → aus letzter Messung hochrechnen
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
            # ── FAR: Zeit + Position der Spitze (für die Geschwindigkeit) ──
            for kind, y in self._line(mn, sat, blue, lane, "far", SCENES[self.scene]["far"], t, cut):
                if kind == "tip":
                    self.far_hits[lane].append((t, y))
                else:
                    self.far_tails[lane].append((t, y))
                    self.log.append((t, lane, "tail_far", y, ""))
                    self._far_provisional(lane, t, y)
            while self.far_hits[lane] and t - self.far_hits[lane][0][0] > PAIR_WINDOW_S:
                self.far_hits[lane].popleft()

            # ── NEAR: drücken / loslassen ──
            f = self.st["far"][lane]
            evs = self._line(mn, sat, blue, lane, "near", SCENES[self.scene].get("near", LINE_NEAR), t, cut,
                             far_holding=f.on and (f.hold or f.blind))
            off = (self.offset_ms + self.lane_off_ms[lane]) / 1000
            for kind, y in evs:
                self._handle(lane, kind, y, t, off)

    def _far_provisional(self, lane, t, y):
        """Balkenende am FAR gesehen → Loslassen sofort vorläufig planen (statt auf NEAR zu warten;
        NEAR kommt bei Schnitten / hellem Hintergrund manchmal erst Sekunden später).
        NEAR verfeinert den Wert später, solange die Taste noch gedrückt ist."""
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
            return                          # gehört nicht zu dieser Halte-Note
        est_f = t + spp * ((y - NOTE_HEIGHT / 2) - RECEPTOR_CENTER)
        if est_f - down_t < 0.3:
            return                          # kurze Note, kein Halten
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
                # zweite, unabhängige Schätzung von der FAR-Linie → Messrauschen halbieren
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
        """Wann soll die Taste losgelassen werden?  Aus zwei Messungen (Ende des
        Balkens am NEAR- und am FAR-Fenster). Einig → Mittelwert (weniger Rauschen);
        uneinig → die, die zu den bisherigen Haltelängen passt."""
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
            return est_n                  # kurze Note, es zählt nur die Mindest-Haltezeit
        if abs(est_n - est_f) <= REL_AGREE_S:
            chosen = (est_n + est_f) / 2
        else:
            hist = self.hold_hist
            dn = min((abs(est_n - down_t - h) for h in hist), default=None)
            df = min((abs(est_f - down_t - h) for h in hist), default=None)
            if dn is not None and abs(dn - df) > 0.004:
                chosen = est_n if dn < df else est_f
            elif self.last_cut_t is not None and far[0] < self.last_cut_t <= t:
                chosen = est_f            # FAR kam vor dem Schnitt → sauberer
            elif est_n - est_f > LATE_NEAR_S:
                chosen = est_f            # NEAR kam deutlich später (nach unbemerktem Schnitt) → FAR gilt
            else:
                chosen = est_n
            self.log.append((t, lane, "tail_uneinig", est_n - est_f, chosen))
        if chosen - down_t > 0.12:
            self.hold_hist.append(chosen - down_t)
        return chosen

    def _speed_sample(self, lane, t, y):
        """Gibt (s/px, FAR-Messpunkt) zurück.

        Die Scroll-Geschwindigkeit ist im Lied konstant; einzelne Messungen
        schwanken nur durch Zeitstempel-Rauschen (±4 ms). Darum zählt immer der
        Median der letzten Messungen. Weicht eine Note um mehr als 12 % ab,
        wird das als Ausreißer ignoriert. Bestätigen zwei Noten in Folge das neue
        Tempo, gilt ihre eigene Messung; nach drei wird die Geschwindigkeit ersetzt.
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
            return spp, None              # Messung geht über einen Kameraschnitt → unzuverlässig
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
            return spp, None              # unplausibel (falsch gepaart) → ignorieren
        # deutliche Abweichung: erst glauben, wenn mehrere Noten es bestätigen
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
            return sample, None           # zwei Noten in Folge bestätigen das neue Tempo
        return spp, None                  # einzelner Ausreißer (z. B. nach Schnitt) → Median

    def hold_cap(self):
        """Längste plausible Haltedauer. In der Klavier-Szene gibt es am Ende eine echte ~3,2-s-Note,
        deshalb nur eine grobe Notbremse (4,5 s) statt Median-basiert; sonst MAX_HOLD_S."""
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


# ─────────────────────────── Linux-Teil ───────────────────────────────
def main():
    import mss
    import mss.tools
    import evdev
    from evdev import UInput, ecodes as e

    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        print("⚠  Wayland-Session erkannt – falls debug.png schwarz ist, X11-Session nutzen.\n")

    key_codes = [e.KEY_LEFT, e.KEY_DOWN, e.KEY_UP, e.KEY_RIGHT]
    try:
        ui = UInput({e.EV_KEY: key_codes}, name="virtuoso-bot")
    except (PermissionError, evdev.uinput.UInputError) as err:
        sys.exit(f"Kein Zugriff auf /dev/uinput ({err}). Einrichtung oben im Skript durchführen.")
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
        sys.exit("Keine Tastatur lesbar – bist du in der Gruppe 'input' (neu angemeldet)?")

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
        # F5 wechselt nur zwischen Szenen, die in denselben Ausschnitt passen
        cycle = [n for n, c in SCENES.items() if (c.get("near", LINE_NEAR) == near0)] if start != "KLAVIER" else ["KLAVIER"]
        det = Detector(LANES_X, y0=top, x0=min(LANES_X) - pad, scene=start)

        def grab(r):
            return np.asarray(sct.grab(r))[:, :, 2::-1]   # BGRA → RGB

        def debug_png():
            """Läuft komplett im Hintergrund-Thread, damit der Bot keine Frames verpasst
            (Vollbild-Grab + PNG-Kodierung dauern sonst ~0,3–0,4 s)."""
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
                    hint = "  ⚠ Bild ist schwarz → X11-Session nutzen!" if img.max() < 10 else ""
                    print(f"\n📸 debug.png gespeichert{hint}")
                except Exception as exc:
                    print(f"\n📸 debug.png fehlgeschlagen: {exc}")

            threading.Thread(target=work, daemon=True).start()

        logf = open("virtuoso_log.csv", "w", buffering=1)
        logf.write("zeit_s;spur;ereignis;tip_y;s_pro_px\n")
        t0 = time.perf_counter()

        def flush_log():
            for (lt, ln, ev, y, spp) in det.log:
                if ev == "urteil":
                    ys = "%d/%d/%d" % tuple(round(c) for c in y)     # Farbe der hellsten Pixel (R/G/B)
                    ss = str(spp)                                      # Anzahl heller Textpixel
                elif ev.startswith("tail"):
                    # y = Enden-Position (bei uneinig: Differenz NEAR−FAR in ms),
                    # letzte Spalte = geplantes Loslassen in ms ab jetzt
                    ys = (f"{y * 1000:.1f}" if ev == "tail_uneinig" else f"{y:.1f}") if y != "" else ""
                    ss = f"{(spp - lt) * 1000:.1f}" if spp not in ("", None) else ""
                else:
                    ys = f"{y:.1f}" if y != "" else ""
                    ss = f"{spp * 1000:.4f}" if spp not in ("", None) else ""
                logf.write(f"{lt - t0:.4f};{ln};{ev};{ys};{ss}\n")
            det.log.clear()

        enabled = False
        presses = 0
        judge_pending = []        # (Lesezeit, Spur)
        frame_time, last_frame = 0.005, time.perf_counter()
        last_status = 0.0
        print("Bereit.  F8 = Start/Stopp, F5 = Szene, F6/F7 = Timing, F9 = debug.png, Strg+C = Ende")
        print(f"Szene: {det.scene}\n")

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
                            print("\n▶ Bot AN" if enabled else "\n■ Bot AUS")
                        elif ev.code == e.KEY_F5:
                            i = cycle.index(det.scene) if det.scene in cycle else -1
                            det.scene = cycle[(i + 1) % len(cycle)]
                            print(f"\nSzene: {det.scene}")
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
                    if nxt is None or nxt - now > 0.015:      # nur lesen, wenn nichts Zeitkritisches ansteht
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
                          f"Frame {frame_time * 1000:4.1f} ms | Schnitte {det.cuts:3d} | Tempowechsel {det.speed_changes} | "
                          f"Anschläge {presses:4d}   ", end="", flush=True)
                    last_status = t
        except KeyboardInterrupt:
            print("\nBeendet.")
        finally:
            release_all()
            ui.close()
            flush_log()
            logf.close()


if __name__ == "__main__":
    main()
