# Until Then – Rhythm Bots

![tests](https://github.com/therealestbenji/until-then-rhythm-bots/actions/workflows/test.yml/badge.svg)

Two computer-vision bots that play the rhythm minigames in the game **Until Then** with a perfect score. I wrote them to get the 100 % achievement completion. They read the screen in real time, work out the game's timing and send key presses accurate to the millisecond through a virtual input device.

| Script | Minigame | Achievement / goal |
|---|---|---|
| [`virtuoso_bot.py`](virtuoso_bot.py) | Piano minigame: "Audition Day" and "The Missing Piece" (4-lane arrow notes, hold notes) | 100 % PERFECT |
| [`jeepney_bot.py`](jeepney_bot.py) | Jeepney ride, coin passing on the beat | *Basta Driver, Sweet Lover* (no dropped coins) |

> Linux / X11 only. Some identifiers, CLI arguments (`klavier`, `takt`, `zyklus`) and CSV log columns keep their original German names.

---

## How it works

### Virtuoso bot: note detection with no reference image

- **Colour-based note detection.** The notes are almost pure white with no tint. Each pixel is classified by brightness, saturation and blue cast, with thresholds tuned on real screenshots for each scene. Purple title text, fog and stage lights all drop out.
- **Motion filter.** Only something that **moves up** counts as a note. Bright static scenery, like a shirt, a logo or the white piano lid reaching into the lanes, is ignored.
- **Two measurement lines per lane.** A *far* line and a *near* line measure the same note twice. The time between the two crossings gives the scroll speed, so the bot can extrapolate the tip's position to the pixel and the press time to the millisecond. The press is scheduled ahead of time and fired with a busy-wait.
- **Robust speed estimate.** A trimmed mean over the last 150 samples, with outlier rejection. A tempo change is only accepted once three notes in a row confirm it.
- **Camera-cut detection.** Two detectors: a global frame difference, and "≥ 3 of 4 lanes change at the same moment". After a cut the background model is reset. A hold note that is in progress is held until its end arrow has been seen.
- **Hold notes.** The semi-transparent hold bar is recognised against the background that was there just before the note arrived. The release time is estimated from both lines and checked against recent hold lengths.
- **Live calibration.** Hotkeys adjust the global and per-lane timing offsets in 5 ms steps. A debug screenshot shows the measurement windows. Every run writes a CSV log of detections, presses and the on-screen judgement (PERFECT/GREAT).

### Jeepney bot: a beat clock instead of reacting

- Watches Cathy's red sleeve in two screen regions (arm *up* / arm *forward*) and applies hysteresis to turn it into events.
- Reacting to every single event was too noisy: the game renders at 60 FPS, so each event is off by up to ±6 ms. Instead the bot builds a **beat clock** `t(k) = φ + k·T`, with T = 60/59 s, anchored at the start of the minigame, and presses on that grid. It can even press *before* the visual event.
- Filters out jitter events when the phase changes and recognises the slow, fast and final phases of the song. In the final phase it presses only on the "arm down" beat.
- The default timing (−20 ms) came out of analysing 4 logged runs with 270 presses. Earlier presses relative to the grid meant fewer dropped coins.

### Design

The detection and timing logic (`Detector`, `BeatClock`, `Controller`) is pure Python/NumPy with no OS dependencies. Screen capture (`mss`) and input (`evdev`/`uinput`) only exist in `main()`. That keeps the logic testable with synthetic frames and events (see [`test_bots.py`](test_bots.py)).

---

## Setup (Arch Linux, X11 session)

```bash
sudo pacman -S python-numpy python-evdev
python -m venv --system-site-packages ~/.venvs/utbot
~/.venvs/utbot/bin/pip install mss

# allow access to /dev/uinput (virtual keyboard)
echo 'KERNEL=="uinput", GROUP="input", MODE="0660", OPTIONS+="static_node=uinput"' \
    | sudo tee /etc/udev/rules.d/99-uinput.rules
echo uinput | sudo tee /etc/modules-load.d/uinput.conf
sudo usermod -aG input $USER    # then log out and back in
```

The screen coordinates are set for a 2560×1440 game image at x = 440 on the monitor. You can adjust them with `X_SHIFT`/`Y_SHIFT` or `GAME_X0`/`GAME_Y0` at the top of each script.

## Usage

```bash
~/.venvs/utbot/bin/python virtuoso_bot.py           # Audition Day
~/.venvs/utbot/bin/python virtuoso_bot.py klavier   # The Missing Piece (white piano)
~/.venvs/utbot/bin/python jeepney_bot.py            # Jeepney ride
```

| Key | Virtuoso bot | Jeepney bot |
|---|---|---|
| F8 | Bot on/off | Bot on/off |
| F5 | Switch scene | – |
| F6 / F7 | Timing −/+ 5 ms | F6: mode `takt`/`zyklus` |
| F3 / F4 | Right lane −/+ 5 ms | Delay −/+ 5 ms (Shift: 1 ms) |
| F9 | `debug.png` with measurement windows | `debug.png` |
| F10 | – | Mark a dropped coin in the log |

## Tests

```bash
python test_bots.py
```

The tests check the core logic without a game. A synthetic white arrow scrolls through a lane, and the bot has to schedule the press within 10 ms of the moment it reaches the target. For the jeepney bot, a synthetic arm cycle has to produce presses exactly on the beat grid.

## Disclaimer

A fan project for single-player achievements. It is not affiliated with the developers of *Until Then*.

## License

[MIT](LICENSE)
