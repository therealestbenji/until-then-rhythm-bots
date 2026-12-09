#!/usr/bin/env python3
"""
Until Then – Achievement "Basta Driver, Sweet Lover" (Jeepney-Fahrt, 2. Durchgang)
Version 3: Bot mit Taktuhr. Er liest Cathys Arm (roter Ärmel) vom Bildschirm, rechnet daraus
den Spieltakt aus und drückt die Leertaste auf dem Takt.

Was dein Log (v2) gezeigt hat:
  * Der Takt ist konstant ~1,0172 s (langsame UND schnelle Phase). Langsam = ein Armzyklus
    über 2 Takte (2,034 s), schnell = ein Armzyklus pro Takt. Dazwischen ~11 s Pause ohne Arm.
  * Das Bild springt in 16,7-ms-Schritten → einzelne Arm-Ereignisse streuen um ±6 ms.
    v2 hat auf jedes einzelne Ereignis reagiert. v3 mittelt über viele Ereignisse
    (Regression) und drückt auf der geglätteten Taktuhr, auch kurz VOR dem Ereignis möglich.
  * Zappel-Ereignisse beim Phasenwechsel (u_on/u_off im 15-ms-Abstand) werden herausgefiltert.
  * In der langsamen Phase hat v2 nur jeden 2. Takt gedrückt (nur beim Arm-Hochgehen-Ende).
    v3 drückt standardmäßig JEDEN Takt (wie der Festtakt-Bot, bei dem laut Community Extra-Drücke
    nichts kosten). Mit Modus "zyklus" drückt er nur einmal pro Armzyklus.

v6: Raster fest am Minispiel-Start (erstes d_on) verankert, Standard-Verzoegerung -20 ms. Grund (4 Logs, 270 Druecke):
je frueher der Druck relativ zu diesem Raster, desto weniger Muenzen fallen (Rest -25..-15 ms: 3 von 67 Fallen;
-10..-5: 58 %; ab 0: ~80 %). Die Arm-Ereignisse vom Bildschirm wandern dagegen von Lauf zu Lauf um bis zu 20 ms.
v5 (Standard = takt + final=u): Lauf mit nur-U-Druecken (zyklus) liess am Anfang jede Muenze fallen,
war aber in der letzten langsamen Phase und ab ca. 82 s fehlerfrei. Der takt-Lauf (v3) war bis zur
Endphase gut, dort halfen nur Druecke auf den Arm-runter-Takt (U). Deshalb: jeder Takt in Phase 1+2,
nur U in der Endphase. Modus/final werden nicht mehr in der Config gespeichert (nur die Verzögerung).

v4 (Modus "zyklus", nur noch zum Testen): Der Bot drückt NUR noch, wenn Cathy ½ Takt vorher den Arm hochgenommen hat
(= Münze an Mark übergeben) – also genau einmal pro Pass im "Arm geht runter"-Moment, in allen drei
Phasen, ohne Extra-Drücke. Grund (aus deinen 2 Logs): In der Endphase fiel die Münze sowohl mit
Drücken in beiden Takten (v3) als auch mit nur dem Vorstreck-Takt (v3.1, dort fehlte der Hauptdruck).
Die Drücke selbst lagen immer auf wenige ms genau auf dem Armwechsel – am Timing lag es nicht.
Mit Modus "takt" (Aufruf: ... takt) drückt er wie v3 in jedem Takt.

Endphase (v3.1, nur im Modus "takt" aktiv): Dein v3-Lauf war bis ~103 s fehlerfrei (langsam → schnell). In der letzten
langsamen Phase (ab 103 s, nach der schnellen) fiel pro Armzyklus eine Münze. Der Bot erkennt diese
Phase jetzt (schnelle Phase gesehen, danach geht der Arm nach "runter" in Ruhe statt wieder hoch) und
drückt dort nur noch in EINEM der beiden Takte pro Zyklus:  final=d (Standard) oder final=u.
Aufruf:  python3 jeepney_bot.py final=u

Einrichtung wie beim Virtuoso-Bot:  sudo pacman -S python-numpy python-evdev python-mss
(X11-Session, Benutzer in Gruppe 'input', Zugriff auf /dev/uinput)

Ablauf:
  1. Kapitel 2 / Jeepney-Fahrt laden, am Anfang des Minispiels pausieren.
  2. python3 jeepney_bot.py        (optional: takt|zyklus  verzögerung_ms)
  3. F8 (Bot an), Spiel fortsetzen. Der Bot braucht 2 Arm-Takte zum Einrasten, dann drückt er.
  4. Fällt eine Münze → sofort F10 drücken (markiert den Zeitpunkt im Log).
  5. Danach jeepney_arm_log.csv schicken.

Tasten:  F8 an/aus · F3/F4 Verzögerung −/+ 5 ms (Shift: 1 ms) · F6 Modus takt/zyklus
         F10 "Münze gefallen" markieren · F9 debug.png · Strg+C Ende
Verzögerung: Zeit relativ zum geglätteten Takt (Takt = Moment, an dem der Arm-Wechsel im Spiel
passiert). Negativ = früher, positiv = später.  Wird in jeepney_arm_config.json gespeichert.
"""
import json
import os
import select
import sys
import threading
import time

import numpy as np

# ─────────────────────────── KONFIGURATION ────────────────────────────
MONITOR = 1
GAME_X0, GAME_Y0 = 440, 0          # linke obere Ecke des Spielbilds auf dem Bildschirm
U_BOX = (1480, 480, 1600, 640)     # Arm oben  (x0, y0, x1, y1 in Spielkoordinaten)
D_BOX = (1520, 770, 1640, 860)     # Arm vorgestreckt
U_HI, U_LO = 6000, 1500            # Schwellen: Anzahl roter Pixel an / aus
D_HI, D_LO = 3000, 800
BEAT_S = 60.0 / 59.0               # 59 BPM = 1,016949 s. Dein Log: 1,0172 ± 0,0003 (beide Tempi);
                                   # die Community nennt 1,016949 als funktionierenden Wert.
PHASE_N = 12                       # so viele letzte Takt-Marker mitteln die Phase (nur wenn ANKER_T0 = False)
ANKER_T0 = True                    # Takt-Raster fest am Minispiel-Start (erstes d_on) verankern statt den Bildschirm-Ereignissen zu folgen
D_ON_BIAS_S = 0.0073               # d_on-Marker kommen im Mittel 7 ms später als die u_off-Takte (aus dem Log)
GATE_UON_S = 0.15                  # Zeitfenster für das u_on-Gate im Modus "zyklus"
GATE_S = 0.045                     # Ereignis muss so nah an der Taktuhr liegen
MIN_PHASE_S = 0.30                 # Arm muss mind. so lange in einer Haltung gewesen sein (Zappel-Filter)
STALE_BEATS = 1.6                  # keine Ereignisse mehr → nicht mehr drücken
HOLD_S = 0.030
MAX_DAUER_S = 240.0
KEY_NAME = "KEY_SPACE"
DEFAULT_MODE = "takt"              # "takt" = jeden Takt (langsame + schnelle Phase), "zyklus" = nur nach Cathys Arm-hoch
DEFAULT_DELAY_MS = -20.0           # negativ = früher drücken, bezogen auf das Start-Raster
DEFAULT_FINAL = "u"                # Verhalten in der LETZTEN langsamen Phase (nach der schnellen Phase):
                                   # "d" = nur im Vorstreck-Takt (Arm kommt aus der Ruhe nach vorne) drücken
                                   # "u" = nur im Arm-runter-Takt · "takt" = jeder Takt (wie v3, dort fielen Münzen)
                                   # "ab" = Test: abwechselnd u / d pro Zyklus

HERE = os.path.dirname(os.path.abspath(__file__))
CFG = os.path.join(HERE, "jeepney_arm_config.json")
LOG = os.path.join(HERE, "jeepney_arm_log.csv")

REG = (min(U_BOX[0], D_BOX[0]), min(U_BOX[1], D_BOX[1]),
       max(U_BOX[2], D_BOX[2]), max(U_BOX[3], D_BOX[3]))


def red_mask(img):
    return (img[:, :, 0] > 200) & (img[:, :, 1] < 80) & (img[:, :, 2] < 60)


class ArmTracker:
    """Arm oben (U) / vorgestreckt (D) mit Hysterese. update() → (Ereignisse, rot_U, rot_D)."""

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
    """Taktuhr: t(k) = phi + k*T, geschätzt per Regression aus den Arm-Ereignissen."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phi = None
        self.T = BEAT_S
        self.pts = []          # (k, t)
        self.rej = []          # abgelehnte Zeiten (für Neu-Einrasten)
        self.last_marker_t = -1e9
        self.anchor = None

    @property
    def locked(self):
        """Eingerastet = mind. 2 Punkte und davon mind. ein u_off (genauer als d_on)."""
        return (self.phi is not None and len(self.pts) >= 2
                and any(p[2] == "u_off" for p in self.pts))

    def time_of(self, k):
        return self.phi + k * self.T

    def k_of(self, t):
        return int(round((t - self.phi) / self.T))

    def _refit(self):
        """Takt T ist fest (59 BPM); nur die Phase wird robust (getrimmter Mittelwert) geschätzt."""
        if ANKER_T0 and self.anchor is not None:
            self.phi = self.anchor          # Raster bleibt fest am Start
            return
        pts = self.pts[-PHASE_N:]
        uo = [p for p in pts if p[2] == "u_off"]
        if len(uo) >= 1:                      # u_off sind genauer → nur diese
            pts = uo
        res = np.sort(np.array([p[1] - p[0] * self.T for p in pts]))
        if len(res) >= 5:
            res = res[1:-1]                   # größten und kleinsten Ausreißer weglassen
        self.phi = float(np.mean(res))

    def add(self, t_raw, kind):
        """Neuer Takt-Marker. Gibt 'neu' | 'ok' | 'abgelehnt' | 'neu_eingerastet' zurück."""
        t = t_raw - (D_ON_BIAS_S if kind == "d_on" else 0.0)
        if self.phi is None:
            self.phi, self.pts, self.last_marker_t = t, [(0, t, kind)], t_raw
            if ANKER_T0 and kind == "d_on":
                self.anchor = self.phi = t_raw      # unverschobenes erstes d_on = Start-Raster
            return "neu"
        k = self.k_of(t)
        err = t - self.time_of(k)
        if abs(err) <= GATE_S and (k != self.pts[-1][0] or t_raw - self.last_marker_t > 0.5):
            self.pts.append((k, t, kind))
            self.rej.clear()
            self.last_marker_t = t_raw
            self._refit()
            return "ok"
        # abgelehnt – passt der Marker zu früheren abgelehnten? Dann Phase neu setzen.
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
    """Reine Logik (ohne Hardware): Ereignisse rein, Druck-Zeitpunkte raus. Testbar."""

    def __init__(self, mode, delay_ms, final_mode="takt"):
        self.mode = mode
        self.delay_ms = delay_ms
        self.final_mode = final_mode
        self.fast_seen = False      # schnelle Phase (1 Armzyklus pro Takt) wurde gesehen
        self.final_slow = False     # letzte langsame Phase hat begonnen
        self.final_k0 = 0           # Takt-Index des u_off kurz vor Beginn der letzten langsamen Phase
        self.u_up = False
        self.u_on_times = []        # rohe u_on-Zeitpunkte (für das "zyklus"-Gate)
        self.clock = BeatClock()
        self.next_k = None
        self.u_on_t = -1e9
        self.d_off_t = -1e9
        self.u_off_raw_t = -1e9
        self.uoff_ks = []          # Taktindizes der u_off-Marker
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
        """Gibt (marker_art, status) oder None zurück."""
        kind = None
        if name == "u_on":
            self.u_on_t = t
            self.u_up = True
            self.u_on_times = (self.u_on_times + [t])[-12:]
        elif name == "d_off":
            self.d_off_t = t
            # Arm geht nach u_off in Ruhe (statt direkt wieder hoch) → langsamer Zyklus beginnt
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
            # nur wenn der Arm aus der Ruhe kommt (nicht gleichzeitig mit u_off)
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
        """In der letzten langsamen Phase: 'U' (Arm-runter-Takt) oder 'D' (Vorstreck-Takt) – oder None = nicht drücken."""
        beat = "U" if (k - self.final_k0) % 2 == 0 else "D"
        fm = self.final_mode
        if fm == "takt":
            return beat
        if fm == "u":
            return beat if beat == "U" else None
        if fm == "d":
            return beat if beat == "D" else None
        cyc = (k - self.final_k0 - 1) // 2          # ab: Zyklus 0 = U, 1 = D, 2 = U ...
        want = "U" if cyc % 2 == 0 else "D"
        return beat if beat == want else None

    def due(self, now):
        """Gibt (k, geplante_zeit) zurück, wenn jetzt gedrückt werden soll, sonst None."""
        c = self.clock
        if not c.locked or now - c.last_marker_t > STALE_BEATS * c.T:
            self.next_k = None
            return None
        d = self.delay_ms / 1000.0
        if self.next_k is None:
            # frühester Takt, dessen Drück-Zeit nicht schon länger als 40 ms vorbei ist
            k = c.k_of(now - d) - 1
            while c.time_of(k) + d < now - 0.04:
                k += 1
            self.next_k = k
        while True:
            tp = c.time_of(self.next_k) + d
            if now - tp > 0.06:                # verpasst → überspringen
                self.next_k += 1
                continue
            break
        if now < tp:
            return None
        k = self.next_k
        self.next_k += 1
        if self.mode == "zyklus":
            # Nur drücken, wenn Cathy ~½ Takt vorher den Arm hochgenommen hat (= Münze an Mark übergeben).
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
            d["delay_ms"] = float(json.load(f).get("delay_ms", DEFAULT_DELAY_MS))   # nur die Verzögerung bleibt gespeichert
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
                sys.exit("final= muss ab, u, d oder takt sein.")
        else:
            try:
                cfg["delay_ms"] = float(a)
            except ValueError:
                sys.exit("Aufruf: python3 ... [takt|zyklus] [final=ab|u|d|takt] [verzögerung_ms]")
    key = getattr(e, KEY_NAME)
    if os.environ.get("XDG_SESSION_TYPE") == "wayland":
        print("⚠  Wayland-Session erkannt – falls das Bild schwarz ist, X11-Session nutzen.\n")
    try:
        ui = UInput({e.EV_KEY: [key]}, name="jeepney-arm-bot")
    except (PermissionError, evdev.uinput.UInputError) as err:
        sys.exit(f"Kein Zugriff auf /dev/uinput ({err}). Einrichtung wie beim Virtuoso-Bot.")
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
        sys.exit("Keine Tastatur lesbar – bist du in der Gruppe 'input' (neu angemeldet)?")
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
        lock = f"Takt {c.T:.4f} s" if c.locked else "suche Takt"
        ph = "Endphase" if ctl.final_slow else ("schnell gesehen" if ctl.fast_seen else "")
        print(f"\r[{'AN ' if enabled else 'aus'}] {ctl.mode}/final={ctl.final_mode} {ph}  Verzögerung {ctl.delay_ms:+.0f} ms  "
              f"{lock}  Drücke {ctl.n_press}  {extra}      ", end="", flush=True)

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
                print("\n📸 debug.png gespeichert" + ("  ⚠ schwarz → X11 nutzen!" if img.max() < 10 else ""))
            except Exception as exc:
                print(f"\n📸 debug.png fehlgeschlagen: {exc}")
        threading.Thread(target=work, daemon=True).start()

    print("Bereit.  F8 = an/aus, F3/F4 = Verzögerung, F6 = Modus, F10 = Münze gefallen, F9 = debug.png")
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
                            print("\nBot AN – Spiel fortsetzen." if enabled else "\nBot AUS.")
                        elif ev.code == e.KEY_F3:
                            ctl.delay_ms -= 1 if shift_down else 5
                        elif ev.code == e.KEY_F4:
                            ctl.delay_ms += 1 if shift_down else 5
                        elif ev.code == e.KEY_F6:
                            ctl.mode = "zyklus" if ctl.mode == "takt" else "takt"
                        elif ev.code == e.KEY_F10:
                            logf.write(f"{now - t_log0:.4f};MUENZE_GEFALLEN;;;\n")
                            print("\n✗ Münze gefallen – markiert.")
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
                        print("\nMax-Dauer erreicht – aus.")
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
            print("\nEnde. Log: jeepney_arm_log.csv")


if __name__ == "__main__":
    main()
