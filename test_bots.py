"""Self-check of the pure logic (no screen capture / input device needed).

Run:  python test_bots.py
"""
import numpy as np

import jeepney_bot as jb
import virtuoso_bot as vb

FPS = 60.0


def test_virtuoso_hits_note_on_time():
    """A white arrow scrolls up lane 0 at constant speed; the bot must schedule
    the key press for the moment the arrow reaches the receptor."""
    pad = vb.BOX_HALF_W + 4
    x0, top = min(vb.LANES_X) - pad, vb.LINE_NEAR - vb.BOX_HALF_H - 4
    h = vb.LINE_FAR_MAX - vb.LINE_NEAR + 2 * vb.BOX_HALF_H + 9
    w = max(vb.LANES_X) - min(vb.LANES_X) + 2 * pad
    det = vb.Detector(vb.LANES_X, y0=top, x0=x0)

    speed, start_y = 1400.0, 700.0            # px/s, tip y at t=0 (below the capture region)
    expected = (start_y - vb.RECEPTOR_TOP) / speed
    cx = vb.LANES_X[0] - x0
    presses = []
    for i in range(int(0.6 * FPS)):
        t = i / FPS
        frame = np.full((h, w, 3), 40, np.uint8)               # dark background
        tip = start_y - speed * t
        r0, r1 = int(max(tip - top, 0)), int(min(tip + vb.NOTE_HEIGHT - top, h))
        if r0 < r1:
            frame[r0:r1, max(cx - 20, 0):cx + 21] = 240                # white arrow
        det.process(frame, t)
        presses += [(t, k) for lane, k in det.due_events(t + 1 / FPS) if lane == 0]
    downs = [n[0] for n in det.queue[0]] or None
    assert det.log and any(ev == "tip" for _, _, ev, _, _ in det.log), "note not detected"
    down_t = downs[0] if downs else [t for t, k in presses if k == "down"][0]
    assert abs(down_t - expected) < 0.010, f"press at {down_t:.4f}s, expected {expected:.4f}s"


def test_jeepney_presses_on_beat_grid():
    """Feed Cathy's arm cycle (slow phase: one cycle per 2 beats) and check
    that every press lands on the beat grid anchored at the first d_on."""
    T, delay = jb.BEAT_S, jb.DEFAULT_DELAY_MS / 1000
    ctl = jb.Controller("takt", jb.DEFAULT_DELAY_MS)
    events = []
    for c in range(6):                        # arm: forward → up → down, every 2 beats
        b = 2 * c * T
        events += [(b, "d_on"), (b + 0.5 * T, "d_off"), (b + 0.5 * T, "u_on"), (b + T, "u_off")]
    presses, ei = [], 0
    for ms in range(int(12 * T * 1000)):
        now = ms / 1000
        while ei < len(events) and events[ei][0] <= now:
            ctl.on_event(*events[ei])
            ei += 1
        got = ctl.due(now)
        if got:
            presses.append((got[0], now))
    assert len(presses) >= 8, f"only {len(presses)} presses"
    for k, t in presses[1:]:                  # first press fires at lock time (warm-up)
        assert abs(t - (k * T + delay)) < 0.002, f"beat {k}: off by {(t - k * T - delay) * 1000:.1f} ms"


if __name__ == "__main__":
    test_virtuoso_hits_note_on_time()
    test_jeepney_presses_on_beat_grid()
    print("ok")
