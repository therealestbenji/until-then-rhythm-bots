#!/usr/bin/env python3
"""
Until Then – achievement "Basta Driver, Sweet Lover" (jeepney ride, 2nd run)
Version 3: bot with a beat clock. It reads Cathy's arm (red sleeve) from the screen, derives
the game's beat from it and presses the space bar on the beat.

What your log (v2) showed:
  * The beat is a constant ~1.0172 s (slow AND fast phase). Slow = one arm cycle
    over 2 beats (2.034 s), fast = one arm cycle per beat. In between ~11 s pause without the arm.
  * The image jumps in 16.7 ms steps → individual arm events scatter by ±6 ms.
    v2 reacted to every single event. v3 averages over many events
    (regression) and presses on the smoothed beat clock, possibly even shortly BEFORE the event.
  * Jitter events at the phase change (u_on/u_off 15 ms apart) are filtered out.
  * In the slow phase v2 only pressed every 2nd beat (only at the end of the arm going up).
    v3 presses EVERY beat by default (like the fixed-beat bot, where according to the community extra
    presses cost nothing). With mode "zyklus" it presses only once per arm cycle.

v6: grid anchored firmly at the minigame start (first d_on), default delay -20 ms. Reason (4 logs, 270 presses):
the earlier the press relative to this grid, the fewer coins drop (remainder -25..-15 ms: 3 of 67 drops;
-10..-5: 58 %; from 0: ~80 %). The arm events on screen, in contrast, drift by up to 20 ms from run to run.
v5 (default = takt + final=u): a run with U presses only (zyklus) dropped every coin at the start,
but was flawless in the last slow phase and from about 82 s on. The takt run (v3) was good until the
final phase; there only presses on the arm-down beat (U) helped. Hence: every beat in phases 1+2,
only U in the final phase. Mode/final are no longer stored in the config (only the delay).

v4 (mode "zyklus", now only for testing): the bot ONLY presses if Cathy raised her arm ½ beat earlier
(= coin handed to Mark) – i.e. exactly once per pass at the "arm goes down" moment, in all three
phases, without extra presses. Reason (from your 2 logs): in the final phase the coin dropped both with
presses on both beats (v3) and with only the reach-out beat (v3.1, where the main press was missing).
The presses themselves were always within a few ms of the arm change – timing was not the issue.
With mode "takt" (call: ... takt) it presses on every beat like v3.

Final phase (v3.1, only active in mode "takt"): your v3 run was flawless up to ~103 s (slow → fast). In the last
slow phase (from 103 s, after the fast one) one coin dropped per arm cycle. The bot now detects this
phase (fast phase seen, afterwards the arm goes to rest after "down" instead of up again) and
presses only on ONE of the two beats per cycle there:  final=d (default) or final=u.
Call:  python3 jeepney_bot.py final=u

Setup as for the Virtuoso bot:  sudo pacman -S python-numpy python-evdev python-mss
(X11 session, user in group 'input', access to /dev/uinput)

Procedure:
  1. Load chapter 2 / jeepney ride, pause at the start of the minigame.
  2. python3 jeepney_bot.py        (optional: takt|zyklus  delay_ms)
  3. F8 (bot on), resume the game. The bot needs 2 arm beats to lock in, then it presses.
  4. If a coin drops → press F10 immediately (marks the moment in the log).
  5. Afterwards check jeepney_arm_log.csv.

Keys:  F8 on/off · F3/F4 delay −/+ 5 ms (Shift: 1 ms) · F6 mode takt/zyklus
       F10 mark "coin dropped" · F9 debug.png · Ctrl+C quit
Delay: time relative to the smoothed beat (beat = moment the arm change happens in the
game). Negative = earlier, positive = later.  Stored in jeepney_arm_config.json.
"""
import json
import os
import select
import sys
import threading
import time

import numpy as np

# ─────────────────────────── CONFIGURATION ────────────────────────────
MONITOR = 1
GAME_X0, GAME_Y0 = 440, 0          # top-left corner of the game image on the screen
U_BOX = (1480, 480, 1600, 640)     # arm up  (x0, y0, x1, y1 in game coordinates)
D_BOX = (1520, 770, 1640, 860)     # arm reached forward
U_HI, U_LO = 6000, 1500            # thresholds: number of red pixels on / off
D_HI, D_LO = 3000, 800
BEAT_S = 60.0 / 59.0               # 59 BPM = 1.016949 s. Your log: 1.0172 ± 0.0003 (both tempos);
                                   # the community gives 1.016949 as a working value.
PHASE_N = 12                       # average the phase over this many recent beat markers (only if ANKER_T0 = False)
ANKER_T0 = True                    # anchor the beat grid firmly at the minigame start (first d_on) instead of following the screen events
D_ON_BIAS_S = 0.0073               # d_on markers arrive on average 7 ms later than the u_off beats (from the log)
GATE_UON_S = 0.15                  # time window for the u_on gate in mode "zyklus"
GATE_S = 0.045                     # an event must be this close to the beat clock
MIN_PHASE_S = 0.30                 # the arm must have been in one pose for at least this long (jitter filter)
STALE_BEATS = 1.6                  # no more events → stop pressing
HOLD_S = 0.030
MAX_DAUER_S = 240.0
KEY_NAME = "KEY_SPACE"
DEFAULT_MODE = "takt"              # "takt" = every beat (slow + fast phase), "zyklus" = only after Cathy's arm-up
DEFAULT_DELAY_MS = -20.0           # negative = press earlier, relative to the start grid
DEFAULT_FINAL = "u"                # behaviour in the LAST slow phase (after the fast phase):
                                   # "d" = press only on the reach-out beat (arm comes forward from rest)
                                   # "u" = only on the arm-down beat · "takt" = every beat (like v3, coins dropped there)
                                   # "ab" = test: alternate u / d per cycle

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "jeepney_arm_config.json")
LOG = os.path.join(HERE, "jeepney_arm_log.csv")

REG = (min(U_BOX[0], D_BOX[0]), min(U_BOX[1], D_BOX[1]),
       max(U_BOX[2], D_BOX[2]), max(U_BOX[3], D_BOX[3]))


def red_mask(img):
    return (img[:, :, 0] > 200) & (img[:, :, 1] < 80) & (img[:, :, 2] < 60)


class ArmTracker:
    """Arm up (U) / reached forward (D) with hysteresis. update() → (events, red_U, red_D)."""

    def __init__(self):
        self.u = False
        self.d = False

    def update(self, region):
        m = red_mask(region)
        un = int(m[U_BOX[1] - REG[1]:U_BOX[3] - REG[1], U_BOX[0] - REG[0]:U_BOX[2] - REG[0]].sum())
        dn = int(m[D_BOX[1] - REG[1]:D_BOX[3] - REG[1], D_BOX[0] - REG[0]:D_BOX[2] - REG[0]].sum())
        ev = []
        if not self.u and un >= U_HI:
            self.u = True
            ev.append("u_on")
        elif self.u and un <= U_LO:
            self.u = False
            ev.append("u_off")
        if not self.d and dn >= D_HI:
            self.d = True
            ev.append("d_on")
        elif self.d and dn <= D_LO:
            self.d = False
            ev.append("d_off")
        return ev, un, dn


class BeatClock:
    """Beat clock: t(k) = phi + k*T, estimated by regression from the arm events."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phi = None
        self.T = BEAT_S
        self.pts = []          # (k, t)
        self.rej = []          # rejected times (for re-locking)
        self.last_marker_t = -1e9
        self.anchor = None

    @property
    def locked(self):
        """Locked = at least 2 points, at least one of them a u_off (more accurate than d_on)."""
        return (self.phi is not None and len(self.pts) >= 2
                and any(p[2] == "u_off" for p in self.pts))

    def time_of(self, k):
        return self.phi + k * self.T

    def k_of(self, t):
        return int(round((t - self.phi) / self.T))

    def _refit(self):
        """Beat T is fixed (59 BPM); only the phase is estimated robustly (trimmed mean)."""
        if ANKER_T0 and self.anchor is not None:
            self.phi = self.anchor          # grid stays fixed at the start
            return
        pts = self.pts[-PHASE_N:]
        uo = [p for p in pts if p[2] == "u_off"]
        if len(uo) >= 1:                      # u_off are more accurate → use only those
            pts = uo
        res = np.sort(np.array([p[1] - p[0] * self.T for p in pts]))
        if len(res) >= 5:
            res = res[1:-1]                   # drop the largest and smallest outlier
        self.phi = float(np.mean(res))

    def add(self, t_raw, kind):
        """New beat marker. Returns 'neu' | 'ok' | 'abgelehnt' | 'neu_eingerastet'
        (new | ok | rejected | re-locked)."""
        t = t_raw - (D_ON_BIAS_S if kind == "d_on" else 0.0)
        if self.phi is None:
            self.phi, self.pts, self.last_marker_t = t, [(0, t, kind)], t_raw
            if ANKER_T0 and kind == "d_on":
                self.anchor = self.phi = t_raw      # unshifted first d_on = start grid
            return "neu"
        k = self.k_of(t)
        err = t - self.time_of(k)
        if abs(err) <= GATE_S and (k != self.pts[-1][0] or t_raw - self.last_marker_t > 0.5):
            self.pts.append((k, t, kind))
            self.rej.clear()
            self.last_marker_t = t_raw
            self._refit()
            return "ok"
        # rejected – does the marker match earlier rejected ones? Then reset the phase.
        for (r, rk) in self.rej:
            d = t - r
            if 0.3 < d < 4 * self.T and abs(d - round(d / self.T) * self.T) < 0.04:
                self.phi = r
                self.anchor = None
                self.pts = [(0, r, rk), (int(round(d / self.T)), t, kind)]
                self._refit()
                self.rej.clear()
                self.last_marker_t = t_raw
                return "neu_eingerastet"
        self.rej = (self.rej + [(t, kind)])[-3:]
        return "abgelehnt"


class Controller:
    """Pure logic (no hardware): events in, press times out. Testable."""

    def __init__(self, mode, delay_ms, final_mode="takt"):
        self.mode = mode
        self.delay_ms = delay_ms
        self.final_mode = final_mode
        self.fast_seen = False      # fast phase (1 arm cycle per beat) was seen
        self.final_slow = False     # last slow phase has started
        self.final_k0 = 0           # beat index of the u_off shortly before the last slow phase began
        self.u_up = False
        self.u_on_times = []        # raw u_on times (for the "zyklus" gate)
        self.clock = BeatClock()
        self.next_k = None
        self.u_on_t = -1e9
        self.d_off_t = -1e9
        self.u_off_raw_t = -1e9
        self.uoff_ks = []          # beat indices of the u_off markers
        self.n_press = 0

    def cycle_len(self):
        if len(self.uoff_ks) >= 2:
            d = [b - a for a, b in zip(self.uoff_ks[-4:], self.uoff_ks[-3:])] or \
                [self.uoff_ks[-1] - self.uoff_ks[-2]]
            d = [x for x in d if x > 0]
            if d:
                return max(1, min(2, int(round(float(np.median(d))))))
        return 1

    def on_event(self, t, name):
        """Returns (marker_kind, status) or None."""
        kind = None
        if name == "u_on":
            self.u_on_t = t
            self.u_up = True
            self.u_on_times = (self.u_on_times + [t])[-12:]
        elif name == "d_off":
            self.d_off_t = t
            # arm goes to rest after u_off (instead of straight up again) → slow cycle begins
            if (self.fast_seen and not self.final_slow and not self.u_up
                    and t - self.u_off_raw_t < 0.6 and self.uoff_ks):
                self.final_slow = True
                self.final_k0 = self.uoff_ks[-1]
        elif name == "u_off":
            self.u_off_raw_t = t
            self.u_up = False
            if t - self.u_on_t >= MIN_PHASE_S:
                kind = "u_off"
        elif name == "d_on":
            # only if the arm comes from rest (not at the same time as u_off)
            if t - self.u_off_raw_t > 0.1 and t - self.d_off_t >= MIN_PHASE_S:
                kind = "d_on"
        if kind is None:
            return None
        if t - self.clock.last_marker_t < 0.3 and self.clock.phi is not None:
            return (kind, "doppelt")
        if self.clock.phi is not None and t - self.clock.last_marker_t > STALE_BEATS * self.clock.T:
            self.clock.reset()
            self.next_k = None
            self.uoff_ks.clear()
            self.fast_seen = False
            self.final_slow = False
        st = self.clock.add(t, kind)
        if st in ("neu", "neu_eingerastet"):
            self.next_k = None
            self.uoff_ks.clear()
            self.final_slow = False
        if kind == "u_off" and self.clock.phi is not None and st != "abgelehnt":
            self.uoff_ks.append(self.clock.k_of(t))
            ks = self.uoff_ks
            if not self.fast_seen and len(ks) >= 7 and all(b - a == 1 for a, b in zip(ks[-7:], ks[-6:])):
                self.fast_seen = True
        return (kind, st)

    def variant_of(self, k):
        """In the last slow phase: 'U' (arm-down beat) or 'D' (reach-out beat) – or None = don't press."""
        beat = "U" if (k - self.final_k0) % 2 == 0 else "D"
        fm = self.final_mode
        if fm == "takt":
            return beat
        if fm == "u":
            return beat if beat == "U" else None
        if fm == "d":
            return beat if beat == "D" else None
        cyc = (k - self.final_k0 - 1) // 2          # ab: cycle 0 = U, 1 = D, 2 = U ...
        want = "U" if cyc % 2 == 0 else "D"
        return beat if beat == want else None

    def due(self, now):
        """Returns (k, planned_time) if a press is due now, otherwise None."""
        c = self.clock
        if not c.locked or now - c.last_marker_t > STALE_BEATS * c.T:
            self.next_k = None
            return None
        d = self.delay_ms / 1000.0
        if self.next_k is None:
            # earliest beat whose press time is not more than 40 ms in the past
            k = c.k_of(now - d) - 1
            while c.time_of(k) + d < now - 0.04:
                k += 1
            self.next_k = k
        while True:
            tp = c.time_of(self.next_k) + d
            if now - tp > 0.06:                # missed → skip
                self.next_k += 1
                continue
            break
        if now < tp:
            return None
        k = self.next_k
        self.next_k += 1
        if self.mode == "zyklus":
            # only press if Cathy raised her arm ~½ beat earlier (= coin handed to Mark)
            b = c.time_of(k)
            lo, hi = b - 0.5 * c.T - GATE_UON_S, b - 0.5 * c.T + GATE_UON_S
            if not any(lo <= u <= hi for u in self.u_on_times):
                return None
        elif self.final_slow:
            if self.variant_of(k) is None:
                return None
        self.n_press += 1
        return k, tp


def load_cfg():
    d = {"mode": DEFAULT_MODE, "delay_ms": DEFAULT_DELAY_MS, "final": DEFAULT_FINAL}
    try:
        with open(CFG) as f:
            d["delay_ms"] = float(json.load(f).get("delay_ms", DEFAULT_DELAY_MS))   # only the delay is persisted
    except (OSError, ValueError, AttributeError):
        pass
    return d


def main():
    import mss
    import mss.tools
    import evdev
    from evdev import UInput, ecodes as e

    cfg = load_cfg()
    for a in sys.argv[1:]:
        if a in ("takt", "zyklus"):
            cfg["mode"] = a
        elif a.startswith("final="):
            cfg["final"] = a.split("=", 1)[1]
            if cfg["final"] not in ("ab", "u", "d", "takt"):
                sys.exit("final= must be ab, u, d or takt.")
        else:
            try:
                cfg["delay_ms"] = float(a)
            except ValueError:
                sys.exit("Usage: python3 ... [takt|zyklus] [final=ab|u|d|takt] [delay_ms]")
    key = getattr(e, KEY_NAME)
    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        print("⚠  Wayland session detected – if the image is black, use an X11 session.\n")
    try:
        ui = UInput({e.EV_KEY: [key]}, name="jeepney-arm-bot")
    except (PermissionError, evdev.uinput.UInputError) as err:
        sys.exit(f"No access to /dev/uinput ({err}). Setup as for the Virtuoso bot.")
    time.sleep(1.0)
    keyboards = []
    for path in evdev.list_devices():
        try:
            d = evdev.InputDevice(path)
        except PermissionError:
            continue
        caps = d.capabilities().get(e.EV_KEY, [])
        if e.KEY_F8 in caps and e.KEY_A in caps and not d.name.endswith("-bot"):
            keyboards.append(d)
    if not keyboards:
        sys.exit("No readable keyboard – are you in the 'input' group (logged in again)?")
    fds = {d.fd: d for d in keyboards}

    logf = open(LOG, "w", buffering=1)
    logf.write("zeit_s;ereignis;rot_oben;rot_vor;info\n")
    t_log0 = time.perf_counter()
    tracker = ArmTracker()
    ctl = Controller(cfg["mode"], cfg["delay_ms"], cfg.get("final", DEFAULT_FINAL))
    enabled = False
    started = 0.0
    release_at = None
    shift_down = False

    def status(extra=""):
        c = ctl.clock
        lock = f"beat {c.T:.4f} s" if c.locked else "searching beat"
        ph = "final phase" if ctl.final_slow else ("fast seen" if ctl.fast_seen else "")
        print(f"\r[{'ON ' if enabled else 'off'}] {ctl.mode}/final={ctl.final_mode} {ph}  delay {ctl.delay_ms:+.0f} ms  "
              f"{lock}  presses {ctl.n_press}  {extra}      ", end="", flush=True)

    def debug_png():
        def work():
            try:
                with mss.mss() as s2:
                    mon = s2.monitors[MONITOR]
                    full = {"left": mon["left"] + GAME_X0, "top": mon["top"] + GAME_Y0,
                            "width": 2560, "height": 1440}
                    img = np.asarray(s2.grab(full))[:, :, 2::-1].copy()
                for (x0, y0, x1, y1) in (U_BOX, D_BOX):
                    img[y0, x0:x1] = (255, 0, 0); img[y1, x0:x1] = (255, 0, 0)
                    img[y0:y1, x0] = (255, 0, 0); img[y0:y1, x1] = (255, 0, 0)
                mss.tools.to_png(img.tobytes(), (2560, 1440), level=1, output=os.path.join(HERE, "debug.png"))
                print("\n📸 debug.png saved" + ("  ⚠ black → use X11!" if img.max() < 10 else ""))
            except Exception as exc:
                print(f"\n📸 debug.png failed: {exc}")
        threading.Thread(target=work, daemon=True).start()

    print("Ready.  F8 = on/off, F3/F4 = delay, F6 = mode, F10 = coin dropped, F9 = debug.png")
    status()
    with mss.mss() as sct:
        mon = sct.monitors[MONITOR]
        region = {"left": mon["left"] + GAME_X0 + REG[0], "top": mon["top"] + GAME_Y0 + REG[1],
                  "width": REG[2] - REG[0], "height": REG[3] - REG[1]}
        try:
            while True:
                r, _, _ = select.select(list(fds), [], [], 0)
                for fd in r:
                    for ev in fds[fd].read():
                        if ev.type != e.EV_KEY:
                            continue
                        if ev.code in (e.KEY_LEFTSHIFT, e.KEY_RIGHTSHIFT):
                            shift_down = ev.value != 0
                            continue
                        if ev.value != 1:
                            continue
                        now = time.perf_counter()
                        if ev.code == e.KEY_F8:
                            enabled = not enabled
                            started = now
                            ctl.clock.reset(); ctl.next_k = None; ctl.uoff_ks.clear()
                            ctl.fast_seen = False; ctl.final_slow = False
                            print("\nBot ON – resume the game." if enabled else "\nBot OFF.")
                        elif ev.code == e.KEY_F3:
                            ctl.delay_ms -= 1 if shift_down else 5
                        elif ev.code == e.KEY_F4:
                            ctl.delay_ms += 1 if shift_down else 5
                        elif ev.code == e.KEY_F6:
                            ctl.mode = "zyklus" if ctl.mode == "takt" else "takt"
                        elif ev.code == e.KEY_F10:
                            logf.write(f"{now - t_log0:.4f};MUENZE_GEFALLEN;;;\n")
                            print("\n✗ Coin dropped – marked.")
                        elif ev.code == e.KEY_F9:
                            debug_png()
                        status()

                t_a = time.perf_counter()
                img = np.asarray(sct.grab(region))[:, :, 2::-1]
                t_frame = (t_a + time.perf_counter()) / 2
                events, un, dn = tracker.update(img)
                for evn in events:
                    logf.write(f"{t_frame - t_log0:.4f};{evn};{un};{dn};\n")
                    if enabled:
                        res = ctl.on_event(t_frame, evn)
                        if res and res[1] != "doppelt":
                            c = ctl.clock
                            logf.write(f"{t_frame - t_log0:.4f};marker_{res[0]};;;{res[1]} T={c.T:.5f}\n")

                now = time.perf_counter()
                if release_at is not None and now >= release_at:
                    ui.write(e.EV_KEY, key, 0); ui.syn()
                    release_at = None
                if enabled:
                    got = ctl.due(now)
                    if got is not None:
                        k, tp = got
                        ui.write(e.EV_KEY, key, 1); ui.syn()
                        release_at = now + HOLD_S
                        logf.write(f"{now - t_log0:.4f};druck;;;k={k} verspaetung_ms={(now - tp) * 1000:.1f} "
                                   f"delay_ms={ctl.delay_ms:+.0f} modus={ctl.mode}"
                                   + (f" ENDPHASE={ctl.variant_of(k)}/{ctl.final_mode}" if ctl.final_slow else "") + "\n")
                        status()
                    if now - started > MAX_DAUER_S:
                        enabled = False
                        print("\nMax duration reached – off.")
                        status()
        except KeyboardInterrupt:
            pass
        finally:
            if release_at is not None:
                ui.write(e.EV_KEY, key, 0); ui.syn()
            logf.close()
            try:
                with open(CFG, "w") as f:
                    json.dump({"mode": ctl.mode, "delay_ms": ctl.delay_ms, "final": ctl.final_mode}, f, indent=2)
            except OSError:
                pass
            ui.close()
            print("\nDone. Log: jeepney_arm_log.csv")


if __name__ == "__main__":
    main()
