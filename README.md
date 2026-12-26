# Wind turbine GNSS field test tools

Tools for a field study of one question: **does a wind turbine degrade GNSS signals and navigation solutions for a receiver operating close to it?**

## What this is about

A wind turbine is a large metal structure with blades that sweep across the sky. For a GNSS receiver nearby, that could block or weaken satellite signals, modulate them every time a blade passes, cause cycle slips and multipath, and in the end move the position solution. This project measures how much of that actually happens.

### The study

Two identical u-blox ZED-F9P receivers log raw L1/L2 data at the same time:

- the **footprint** receiver sits close to the turbine (within about 300 ft);
- the **reference** receiver sits about a mile away under open sky.

Because both see the same satellites at the same moment, with nearly the same atmosphere and the same orbit and clock errors, whatever differs between the two logs comes from the local surroundings. Before the main session, both receivers run side by side for a **baseline**, which shows how much two units differ when nothing separates them. It does not show how much the two sites differ without a turbine (trees, buildings, terrain), so a difference larger than the baseline is not by itself a turbine effect. The strongest evidence is the turbine stopped, running, then stopped again with the footprint antenna in one place.

The study is a characterization: it reports what was observed and how large it was. There are no pass/fail criteria. Positioning is standalone (no RTK or other corrections).

### The four questions

1. Does the turbine block or weaken satellite signals?
2. Does the rotating rotor modulate the signals at the blade-passing rate?
3. Does the turbine increase cycle slips, loss of lock or code multipath?
4. Do any of these change position, velocity or the receiver's reported accuracy?

### What is in this repository

| Tool | Command | What it does |
| --- | --- | --- |
| Logger | `f9p_logger.py` | Connects to an F9P, applies and verifies the test configuration, and records one raw `.ubx` file per session. Runs as a window with live plots, or headless on a Raspberry Pi. Sorts files by date and session |
| Report generator | `make_report.py` | Reads the footprint, reference and baseline files, computes the comparison metrics and figures, and writes the test report as Word, PDF and HTML |
| Simulator | `python -m turbine_gnss.simulator` | Writes a complete fictitious test, so both tools can be tried without hardware |

No measurements of the turbine are required. If its position and size are known, the report splits results into signals that passed behind the rotor and the rest. If nothing is known, the report finds the affected signals from the data, by searching for blade-rate modulation that the reference receiver does not see.

An example report, generated from simulated data, is in `sample_report/`.

**Status: bench-tested on real ZED-F9P hardware and Raspberry Pi 5 field units, and end-to-end tested against the built-in simulator.** Run the bench check below on each kit before relying on it in the field.

## Install

Python 3.9 or newer on Windows, macOS or Linux.

```
pip install -r requirements.txt
```

On Linux, tkinter may need a system package (`sudo apt install python3-tk`), and your user needs serial port access (`sudo usermod -aG dialout $USER`, then log out and in).

## Quick start: record the data, then generate the report

**Record (once per receiver, per session).** Run the logger on the machine attached to each F9P.

```
# with a screen: opens the window (Connect, Apply test configuration, Start logging)
python f9p_logger.py

# without a screen (Raspberry Pi, SSH)
python f9p_logger.py --headless --role reference --session main --duration 120
```

A full test is four recordings:

| Step | Where the receivers are | Session | Roles |
| --- | --- | --- | --- |
| 1. Baseline, 15 to 30+ minutes | Side by side at the reference site | `baseline` | one `footprint`, one `reference` |
| 2. Main, 1 to 2 hours | One within about 300 ft of the turbine, one about 1 mile away | `main` | `footprint` near the turbine, `reference` far |

Keep the same role on the same receiver for both steps, and start the two main recordings within a few minutes of each other. Files land in `~/turbine_test_data/<date>/<session>/`.

**Combine.** Copy one machine's `~/turbine_test_data/<date>/` folder into the other's, so one dated folder holds all four `.ubx` files with their `.json` (and `_fieldlog.csv`) files.

**Generate the report.** On a machine with the full install:

```
python make_report.py --folder ~/turbine_test_data/2026-12-10
```

This writes `report/turbine_gnss_report_<date>.docx`, `.pdf` and `.html` inside that dated folder. Run `python make_report.py` with no arguments for a file-picker window instead. To add personnel, weather or turbine details, copy `site_example.json` to `site.json` in the dated folder first; it is optional.

The sections below give the details of each step. An example of the output is in `sample_report/`.

## 1. Logger

```
python f9p_logger.py
```

1. **Connect.** Pick the receiver's port (u-blox devices are listed first) and press Connect. Baud `auto` tries the common speeds. The two `DEMO` ports are simulated receivers for practice.
2. **Configure.** "Apply test configuration" sends the plan's section 5 settings, then reads every setting back and reports any mismatch. It sets GPS, Galileo, GLONASS and BeiDou on L1/L2, SBAS off, 5 Hz, UBX only on USB (disabling UART1 outputs), including `NAV-STATUS`, `NAV-COV`, and (when supported by firmware) `MON-SPAN` and `MON-SYS`. "Save to receiver flash" (on by default) keeps the settings through a power cycle; untick it to change RAM only.
3. **Session.** Choose baseline or main, the receiver's role (footprint or reference), antenna details and a folder. For the footprint receiver you can enter the turbine's distance, bearing, hub height and rotor diameter; the rotor outline then appears on the sky view and is passed to the report.
4. **Start logging.** Watch the status banner: green means logging with no gaps; amber means gaps or receiver overruns were seen.
5. **Field log.** Enter the stopwatch time for 10 blade passes, nacelle heading, wind and notes; each entry is stamped in UTC.

Every value you measure by hand (antenna height, distance and bearing to the tower, hub height, rotor diameter, blade-pass timing, nacelle heading, wind) has a **?** icon. Hover over it, or click it on a touch screen, to see how to measure that value and how accurate it needs to be.

**Open data folder** (top bar, and **Open** beside the folder box) opens the session folder in Explorer, Finder or the Linux file manager, creating it first if needed.

### Without a screen (Raspberry Pi, SSH)

```
python f9p_logger.py --headless --role reference --session main --duration 120
```

This finds the receiver, applies and verifies the configuration, logs, and prints a status line every 10 seconds. Stop it with Ctrl+C (or `kill`); the file is closed cleanly either way. A dropped SSH session also stops it and closes the file, so to keep recording through a disconnect, run it inside `tmux` or with `nohup`. The logger also switches to this mode by itself when there is no display. `python f9p_logger.py --help` lists every option.

| Option | Meaning |
| --- | --- |
| `--role footprint\|reference` | Which receiver this is (required) |
| `--session baseline\|main` | Default `main` |
| `--port` | Default `auto`: the u-blox USB device, or the only serial device. `demo` runs the simulated receiver |
| `--duration MIN` | Stop after this many minutes; default runs until stopped |
| `--out DIR` | Data folder; default `~/turbine_test_data` |
| `--no-flash` | Do not save the configuration to receiver flash |
| `--no-configure` | Log what the receiver already sends |
| `--antenna-height`, `--antenna` | Recorded in the session's `.json` |
| `--distance`, `--bearing`, `--hub`, `--rotor` | Turbine geometry for the footprint receiver |

The exit code is 0 for a clean session, 1 if epochs were lost, and 2 to 4 if it could not connect, configure or keep receiving. There is no field-log entry in headless mode; use the GUI at the footprint site, or write the entries into the site file.

Raspberry Pi setup (headless needs only numpy and pyserial):

```
sudo apt install python3-numpy python3-serial git
sudo usermod -aG dialout $USER     # then log out and in
git clone https://github.com/spagheddieG/turbine-gnss-logger.git
cd turbine-gnss-logger
python3 f9p_logger.py --headless --role reference --port demo --duration 1    # dry run, simulated receiver
```

### Field units: record from power-on to power-off

For deployments with no screen and no network, a Pi becomes a field unit that records whenever it has power. Connect the receiver and antenna, plug in power, and walk away. Each power-on starts a new collect, which ends when the power goes.

Set up each Pi once, with a name that says its role:

```
sudo deploy/install.sh turbine-footprint          # on the other Pi: turbine-reference
sudo deploy/install.sh turbine-footprint normal   # on a Pi 3 or 4, whose LED works the other way round
```

This sets the hostname (and stops cloud-init from resetting it at boot), then installs and starts the `turbine-logger` service. The service runs `python3 f9p_logger.py --field`:

- Waits for the receiver to appear on USB, then applies the configuration (RAM only, so there is no flash write every boot) and verifies it.
- Takes the role from the unit name; a name with neither "footprint" nor "reference" is refused.
- Starts the collect at once as `~/field_data/<unit>_c<NNNN>.ubx`, where the collect number never repeats.
- Once the receiver has fully resolved GPS time, renames the files to `<YYYYMMDD_HHMMSS>_<unit>_c<NNNN>_<receiver id>`, using the GPS time the collect started, and sets the Pi's clock from GPS. The Pi has no RTC battery and no network in the field. A collect that never gets GPS time keeps its first name, and nothing is lost.
- Data reaches the SD card at least every 5 seconds, and the `.json` sidecar is rewritten safely every minute, so pulling the plug loses at most the last few seconds.
- If the receiver is unplugged or the logger fails, systemd restarts it within 5 seconds as a new collect.

The F9P sends empty raw measurements (RXM-RAWX) for the first one to three minutes of every collect, until it has a fix. Let each unit run a few minutes before anything you need recorded starts.

The green activity LED shows the state:

| LED | Meaning |
| --- | --- |
| Slow blink (1 s) | Waiting for the receiver or a valid fix |
| Steady on | Recording with a valid fix |
| Fast blink | Error: wrong unit name, receiver not answering, or configuration rejected. The service retries every 5 s |

If the LED shows the opposite, rerun the installer with the other polarity (`normal` or `inverted`) as the last word. The first install assumes `inverted` (Ubuntu 24.04 on a Raspberry Pi 5); later installs keep the setting unless you give one.

Back at the lab, connect Ethernet and copy `~/field_data` off with `rsync` or `scp`, or read the SD card. The units record continuously, so note in the field log the UTC times of the baseline (both units side by side) and of the main session. Cut each one out with the report's `--window` and `--baseline-window` options; the same files can serve as both:

```
python make_report.py --footprint FP.ubx --reference RF.ubx \
    --baseline-footprint FP.ubx --baseline-reference RF.ubx \
    --baseline-window 2026-12-16T13:00:00 2026-12-16T13:30:00 \
    --window 2026-12-16T14:05:00 2026-12-16T15:05:00 --site site.json --out report
```

You can also power-cycle both units between the baseline and the move, so each session is its own collect.

To report on everything you have pulled in one go, point `--all` at the folder:

```
python make_report.py --all field_data
```

Each footprint collect that overlaps a reference collect in time gets a comparison report, and every other collect gets a single-receiver report, all under `field_data/reports/`. Files pulled twice into different folders count once (the larger copy). Reports newer than both their data and the report code are skipped, so re-running after the next pull only redoes what changed, and updating the code redoes them all. Batch reports have no baseline and no site file; use the commands above for the final report.

The nearest city comes from a short built-in list (`CITIES` in `turbine_gnss/geom.py`, Ohio only), so no site coordinates leave the computer. Add a line there when testing elsewhere.

To use a unit by hand over SSH, stop the service first, because it holds the receiver's port: `sudo systemctl stop turbine-logger`. Start it again with `sudo systemctl start turbine-logger`. To see its output: `journalctl -u turbine-logger -f`.

### Where the files go

Both modes sort files into the data folder by local date and session:

```
turbine_test_data/
  2026-12-10/
    baseline/   20261210_141000_baseline_footprint_<id>.ubx  .json
                20261210_141000_baseline_reference_<id>.ubx  .json
    main/       20261210_150000_main_footprint_<id>.ubx  .json  _fieldlog.csv
                20261210_150000_main_reference_<id>.ubx  .json
    site.json   (you add this)
    report/     (written by make_report.py)
```

Each machine produces the same layout, so after the test copy one machine's dated folder into the other's and the two merge. Then run `python make_report.py --folder turbine_test_data/2026-12-10`.

Each session writes three files that share a name such as `20261210_150000_main_footprint_<receiver id>`:

| File | Contents |
| --- | --- |
| `.ubx` | Every byte the receiver sent |
| `.json` | Receiver ID, firmware, configuration, start and stop times, gap and overrun counts |
| `_fieldlog.csv` | Field log entries |

## 2. Report generator

```
python make_report.py
```

opens a window. "Fill from a data folder" finds the newest files that use the logger's names, in that folder or its subfolders; or browse to each file. From a terminal:

```
python make_report.py --folder DATA_FOLDER
python make_report.py --footprint A.ubx --reference B.ubx --baseline-footprint C.ubx --baseline-reference D.ubx --site site.json --out report
```

Copy the logger's `.json` and `_fieldlog.csv` files along with each `.ubx` file; the report reads them.

**What the report contains.** It presents the data as evidence and leaves the judgement to the engineer:

| Part | Contents |
| --- | --- |
| 1. Test overview | Summary table of both receivers, test record, deviations, turbine state, data integrity, co-located baseline |
| 2. Footprint receiver | That receiver alone: metrics, signals by constellation, messages logged, and 12 figures (sky plot, C/N0 per satellite, C/N0 against elevation, cycle slips, tracking, DOP, position, multipath, clock, RF state, RF spectrum, receiver CPU/temperature) |
| 3. Reference receiver | The same, for the reference receiver |
| 4. Differences | Footprint minus reference: metric table, matched-satellite differences and behind-rotor vs. clear-sky breakdown beside the baseline, 15 figures (L1/L2 C/N0 on the sky, by elevation, by satellite, by azimuth and over time; tracking; cycle slips; multipath; NAV-SIG residuals & prStdev; position; RF), and the measured evidence for each of the four questions |
| 5. Engineer's assessment | Left for a person: results by turbine state, discussion, conclusions. Lists the limits of the data |
| 6. Method and files | How each number was computed, and the input files |

Difference figures compare the same satellite over the same time bin at both sites, so satellite geometry cancels. The PDF has a contents page with page numbers and bookmarks.

**Site file.** Copy `site_example.json` to `site.json` in the data folder and fill it in. It holds what the receivers cannot know: personnel, weather, turbine model and geometry, deviations from the plan. `reference_llh` is `[latitude, longitude, ellipsoidal height]` for each antenna from PPP or a survey; leave it `null` to measure position error about each session's mean (scatter only, no bias).

**If you cannot measure the turbine.** None of the turbine numbers are required. The tool works in three modes, chosen by what the site file contains:

| What you provide | What the tool does |
| --- | --- |
| Distance and bearing to the tower, hub height, rotor diameter | Draws the rotor on the sky and splits results into "behind the rotor" and the rest |
| Turbine coordinates, hub height and rotor diameter (for US turbines, look them up in the US Wind Turbine Database) | Computes distance and bearing from the antenna's own logged position, then works as above |
| Nothing | Finds the affected signals from the data: two-minute windows whose signal strength is modulated at a blade-like rate (0.2 to 2 Hz) that the reference receiver does not see, rings them on the sky plots, and records the modulation rate, implied rpm and sky direction in `metrics.json` |

The data-driven search runs in every mode, and on the baseline pair as a control (it should flag nothing there). A window must show a real spectral line, the windows must agree on one rate, and at least half must sit in one part of the sky. The report does not have a section on the search; its counts are in `metrics.json`. With no measurements, still note two things in the site file because they cost nothing: `turbine_state` (was it turning?) and `position_note` (roughly where you stood). The search needs the rotor to be turning and a 5 Hz or faster log; signals the turbine blocks without modulating are not caught by it.

**Baseline.** Give both baseline files to get the "Baseline difference" column. It shows how far the two units differ in the same place, not how far the two sites differ, so the report lists it beside each result and attributes nothing. For turbine stopped, running and stopped again, run the report once per state with `--window` and compare.

**Output.** `turbine_gnss_report_<date>.docx`, `.pdf` and `.html`, a `figures` folder, and `metrics.json` with every number in the report. The text is generated from the data by fixed rules. Paragraphs marked `[Engineer]` need a person: interpretation, conclusions for the customer, and deviations. Parts 2 and 3 show each receiver's own data (see below).

**One receiver.** Give only one main-session file (just `--footprint` or just `--reference`, or one file in the window) to get a single-receiver data report, `gnss_single_report_<date>`. It makes no comparison and draws no conclusion about a turbine. It covers the test record (including the weekday, coordinates and nearest city), data integrity with a count of every logged message against its configured rate, the metrics table, low-elevation signal and cycle slips by compass direction, and figures of everything the receiver logged:

- C/N0 along each satellite's sky track, and where cycle slips happened
- C/N0 of every satellite against time, per band
- C/N0 against elevation, and its distribution per constellation
- Satellites tracked (by constellation) and used, raw signals per epoch, and fix type
- DOP (G, P, H, V, T) against time
- Position scatter and components, actual error against reported hAcc/vAcc, and velocity
- Code multipath against elevation and time
- Receiver clock bias and drift
- RF front end: AGC, noise and jamming indicator per RF block
- RF spectrum over time (waterfall) and its mean with the min-to-max envelope

```
python make_report.py --reference B.ubx --site site.json --out report
```

## Try it without hardware

```
python -m turbine_gnss.simulator --out demo_data --minutes 30
python make_report.py --folder demo_data
python -m unittest discover tests
```

The simulator writes real UBX frames with invented content. Its turbine effects are chosen by hand and say nothing about what a real test will find. Reports built from simulated files are marked "SIMULATED DATA".

## Bench check before the field (plan section 6.1)

These are the things the simulator cannot prove:

1. The receiver acknowledges the configuration and the read-back passes. If "MON-SPAN is not supported" appears, the firmware is older and the RF spectrum figure will be missing.
2. Logging for 10 minutes over USB shows 5 Hz, zero gaps and zero overruns.
3. Running the report tool on two bench files produces sensible C/N0, satellite counts and position scatter.
4. Cycle slip counts and multipath values look plausible for an open-sky antenna. The slip detector uses the carrier lock timer; the multipath metric uses dual-frequency code-minus-carrier combinations.

## How the metrics are computed

| Metric | Method |
| --- | --- |
| C/N0, signals tracked | RXM-RAWX, signals at or above 5 degrees elevation, split into the L1 band and the L2 band (L2C, L2OF, E5b, B2I). A signal type that never had a valid carrier phase in the file is left out, and the report says so |
| Cycle slips | Carrier lock lost between samples no more than 10 s apart: the lock timer went back, or is shorter than the time since the last sample |
| Losses of lock | The same, for signals away for 10 s to 10 minutes |
| Code multipath | MP1 and MP2 combinations, mean removed per continuous arc of at most 15 minutes, arcs under 30 s dropped. Given as RMS, which a few outliers can dominate, and as a typical value (1.4826 times the median size), which they do not |
| Behind rotor / tower | Line of sight within the rotor disc's angular radius of the hub, or within the tower's width below the hub, from the entered or computed geometry. Rotor yaw is not modelled: the disc is treated as face-on. With no geometry, the modulated windows below are used as the affected set instead |
| Blade modulation | Each satellite's L1 C/N0 is cut into two-minute windows. A window is a hit when its spectrum peaks between 0.2 and 2 Hz at more than 10 times the median and the reference receiver shows no such peak. A detection needs at least three hits agreeing in frequency within 20% |
| Position, velocity | NAV-PVT against the reference coordinate; a static antenna's true velocity is zero |
| Data integrity | Gaps in RXM-RAWX epochs; MON-COMMS overrun counters |

Both receivers are compared over the time window they have in common.
