"""F9P logger GUI: connect, apply the test plan configuration, log one .ubx file, watch the data live."""
import os
import queue
import sys
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
from tkinter import filedialog, messagebox, ttk

import numpy as np
import matplotlib
matplotlib.use("TkAgg")
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Circle

from . import ubx
from .geom import Turbine, llh_to_enu
from .link import BAUDS, ReceiverLink, list_ports
from .report_gui import open_folder

# palette
BG, CARD, LINE = "#eef0ee", "#ffffff", "#d9ddd9"
FG, MUTED, FAINT = "#1b2226", "#667078", "#a7aeb2"
HEADER, HEADER_FG, HEADER_MUTED = "#1c2830", "#f2f4f3", "#9fb0ba"
ACCENT, ACCENT_DARK, ACCENT_SOFT = "#2a78d6", "#1f5fae", "#b9cde8"
L2_COLOR = "#e0803f"
GOOD, WARN, BAD, IDLE = "#1f8a4c", "#b97a00", "#c93c3c", "#5d6b74"
GRID, AXIS = "#e6e9e5", "#c5cac6"
CNO_BINS = ((45, "#123f78", "45+ dB-Hz"), (35, "#2a78d6", "35-44"), (25, "#93bbec", "25-34"))


def _fonts(root):
    fams = set(tkfont.families(root))
    pick = lambda names, default: next((n for n in names if n in fams), default)
    ui = pick(("Segoe UI", "SF Pro Text", "Helvetica Neue", "Noto Sans", "Ubuntu", "Cantarell", "DejaVu Sans"), "Helvetica")
    mono = pick(("Cascadia Mono", "Consolas", "SF Mono", "Menlo", "Noto Sans Mono", "DejaVu Sans Mono"), "Courier")
    for name in ("TkDefaultFont", "TkTextFont", "TkMenuFont", "TkHeadingFont"):
        try:
            tkfont.nametofont(name).configure(family=ui, size=10)
        except tk.TclError:
            pass
    f = lambda size, weight="normal", family=ui: tkfont.Font(root=root, family=family, size=size, weight=weight)
    return dict(body=f(10), small=f(9), caption=f(8, "bold"), heading=f(11, "bold"), title=f(14, "bold"), value=f(13, "bold"),
                pill=f(10, "bold"), badge=f(9, "bold"), button=f(10, "bold"), mono=f(9, family=mono), clock=f(11, family=mono))


def _style(root, F):
    s = ttk.Style(root)
    s.theme_use("clam")
    s.configure(".", background=CARD, foreground=FG, font=F["body"], bordercolor=LINE, lightcolor=LINE, darkcolor=LINE,
                troughcolor=BG, focuscolor=ACCENT, selectbackground=ACCENT_SOFT, selectforeground=FG)
    s.configure("TEntry", fieldbackground=CARD, padding=(6, 3))
    s.map("TEntry", bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)])
    s.configure("TCombobox", fieldbackground=CARD, background=CARD, padding=(6, 3), arrowcolor=MUTED)
    s.map("TCombobox", fieldbackground=[("readonly", CARD)], selectbackground=[("readonly", CARD)], selectforeground=[("readonly", FG)],
          bordercolor=[("focus", ACCENT)], lightcolor=[("focus", ACCENT)], darkcolor=[("focus", ACCENT)], background=[("active", CARD)])
    root.option_add("*TCombobox*Listbox.font", F["body"])
    root.option_add("*TCombobox*Listbox.background", CARD)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "white")
    s.configure("TButton", background="#f3f4f2", foreground=FG, padding=(12, 5), relief="flat")
    s.map("TButton", background=[("disabled", "#f3f4f2"), ("pressed", "#e0e3df"), ("active", "#e8eae7")], foreground=[("disabled", FAINT)])
    for name, base, dark, soft in (("Accent", ACCENT, ACCENT_DARK, ACCENT_SOFT), ("Danger", BAD, "#a52f2f", "#e9b8b8")):
        s.configure(f"{name}.TButton", background=base, foreground="white", bordercolor=base, lightcolor=base, darkcolor=base,
                    font=F["button"], padding=(12, 5))
        s.map(f"{name}.TButton", background=[("disabled", soft), ("pressed", dark), ("active", dark)], foreground=[("disabled", "white")],
              bordercolor=[("disabled", soft), ("active", dark)], lightcolor=[("disabled", soft), ("active", dark)], darkcolor=[("disabled", soft), ("active", dark)])
    s.configure("Header.TButton", background="#2c3b45", foreground=HEADER_FG, bordercolor="#3d4f5b", lightcolor="#2c3b45",
                darkcolor="#2c3b45", padding=(12, 5), font=F["body"])
    s.map("Header.TButton", background=[("pressed", "#22303a"), ("active", "#384954")], lightcolor=[("active", "#384954")], darkcolor=[("active", "#384954")])
    s.configure("TCheckbutton", background=CARD, foreground=FG, indicatorbackground=CARD, indicatorforeground="white")
    s.map("TCheckbutton", background=[("active", CARD)], indicatorbackground=[("selected", ACCENT), ("pressed", ACCENT)])
    s.configure("TSeparator", background=LINE)
    s.configure("Vertical.TScrollbar", background="#dfe2de", troughcolor=BG, bordercolor=BG, lightcolor="#dfe2de", darkcolor="#dfe2de", arrowcolor=MUTED)


HELP = {
    "antenna_height": (
        "Vertical height of the antenna above the ground, in metres.\n\n"
        "Hold a tape plumb from the ground point under the tripod to the antenna reference point (ARP). "
        "The ARP is usually the bottom of the antenna's mounting thread; check the antenna datasheet.\n\n"
        "Measure to the nearest centimetre. Set the same height at both sites."),
    "antenna": (
        "Antenna model and serial number from the label on the antenna, for example \"ANN-MB-00, SN 123456\".\n\n"
        "The report uses this to tell the two kits apart."),
    "distance": (
        "Horizontal distance from this antenna to the centre of the tower base, in metres.\n\n"
        "Aim a laser rangefinder at the tower at antenna height and add half the tower's diameter (about 2 m). "
        "A tape or wheel works too.\n\n"
        "Within 2 m is accurate enough."),
    "bearing": (
        "Direction from this antenna to the tower, in degrees clockwise from TRUE north "
        "(north 0, east 90, south 180, west 270).\n\n"
        "Sight the centre of the tower with a compass. A magnetic compass reads magnetic north: add the local "
        "declination (east positive) to get true north. A phone compass set to true north needs no correction.\n\n"
        "Within 2 degrees is accurate enough."),
    "hub": (
        "Height of the rotor hub above the ground at the tower base, in metres.\n\n"
        "Best source: the turbine datasheet or nameplate.\n\n"
        "To measure it: stand a known horizontal distance D from the tower base, read the angle up to the hub "
        "with an inclinometer, and use  D x tan(angle) + your eye height."),
    "rotor": (
        "Rotor diameter, tip to tip, in metres.\n\n"
        "Best source: the turbine datasheet (the model name often includes it).\n\n"
        "To measure it: when one blade points straight up, measure the height of its tip the same way as the hub "
        "height. Rotor diameter = 2 x (tip height - hub height)."),
    "blade": (
        "Seconds for 10 blades to pass.\n\n"
        "Start a stopwatch as a blade passes the tower. Count 10 more blades passing the tower and stop on the "
        "10th. A three-blade rotor turns about three times in that count.\n\n"
        "The tool works out the blade-passing frequency as 10 / seconds. Time it every 15 minutes, and whenever "
        "the rotor speeds up, slows down or stops (enter 0 and a note if it stops)."),
    "heading": (
        "Direction the rotor faces, in degrees clockwise from TRUE north.\n\n"
        "The hub points into the wind, so this is roughly the direction the wind comes from. Stand in line with "
        "the nacelle (behind or in front of the rotor) and take a compass bearing along it, corrected to true north "
        "as for the tower bearing.\n\n"
        "Within 10 degrees is accurate enough."),
    "wind": (
        "Wind speed and the direction it blows FROM, for example \"SSW 8 m/s\".\n\n"
        "Use a handheld anemometer held at head height away from vehicles, or the nearest weather station. "
        "Say which in the note."),
    "note": (
        "Anything that could affect the data: vehicles or people near either antenna, the turbine stopping, "
        "starting or turning, rain or snow, equipment bumped or moved, power or cable problems."),
}


class Tooltip:
    """Help bubble shown while the pointer is over a widget; a click toggles it for touch screens."""

    def __init__(self, widget, text, font):
        self.widget, self.text, self.font, self.tip = widget, text, font, None
        widget.bind("<Enter>", self.show, add="+")
        widget.bind("<Leave>", self.hide, add="+")
        widget.bind("<Button-1>", lambda e: self.hide() if self.tip else self.show(), add="+")

    def show(self, _=None):
        if self.tip:
            return
        w = self.widget
        tip = self.tip = tk.Toplevel(w)
        tip.wm_overrideredirect(True)
        tip.configure(bg=HEADER)
        tk.Label(tip, text=self.text, bg=HEADER, fg=HEADER_FG, font=self.font, justify="left", wraplength=320,
                 padx=12, pady=10).pack()
        tip.update_idletasks()
        x, y = w.winfo_rootx() + w.winfo_width() + 8, w.winfo_rooty() - 6
        if x + tip.winfo_reqwidth() > w.winfo_screenwidth():
            x = w.winfo_rootx() - tip.winfo_reqwidth() - 8
        y = max(0, min(y, w.winfo_screenheight() - tip.winfo_reqheight() - 8))
        tip.wm_geometry(f"+{x}+{y}")
        try:
            tip.attributes("-topmost", True)
        except tk.TclError:
            pass

    def hide(self, _=None):
        if self.tip:
            self.tip.destroy()
            self.tip = None


def _mid(text, n=36):
    return text if len(text) <= n else text[: n // 2 - 1] + "…" + text[-(n // 2 - 1):]


class LoggerApp:
    def __init__(self, root):
        self.root = root
        root.title("F9P Turbine Test Logger")
        root.geometry("1440x900")
        root.minsize(1180, 760)
        root.configure(bg=BG)
        self.F = _fonts(root)
        _style(root, self.F)
        self.link = ReceiverLink()
        self.results = queue.Queue()
        self.busy = False
        self.configured = False
        self.ports = []
        self._build()
        self.refresh_ports()
        self.set_buttons()
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(500, self.tick)

    # ---- building blocks ----
    def _card(self, parent, step, title, hint=None, grid=None):
        outer = tk.Frame(parent, bg=LINE)
        if grid is not None:
            outer.grid(row=0, column=grid, sticky="nsew", padx=(0 if grid == 0 else 10, 0))
        else:
            outer.pack(fill="x", pady=(0, 8))
        inner = tk.Frame(outer, bg=CARD, padx=14, pady=10)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        head = tk.Frame(inner, bg=CARD)
        head.pack(fill="x", pady=(0, 8))
        badge = None
        if step:
            badge = tk.Label(head, text=step, bg=ACCENT, fg="white", font=self.F["badge"], width=2)
            badge.pack(side="left", padx=(0, 8))
        tk.Label(head, text=title, bg=CARD, fg=FG, font=self.F["heading"]).pack(side="left")
        if hint:
            tk.Label(head, text=hint, bg=CARD, fg=MUTED, font=self.F["small"]).pack(side="left", padx=(8, 0), pady=(2, 0))
        body = tk.Frame(inner, bg=CARD)
        body.pack(fill="both", expand=True)
        body.badge = badge
        return body

    def _lbl(self, parent, text, muted=False):
        return tk.Label(parent, text=text, bg=CARD, fg=MUTED if muted else FG, font=self.F["small"] if muted else self.F["body"], anchor="w")

    def _help(self, parent, key):
        """Round question-mark icon that shows how to measure a value."""
        icon = tk.Canvas(parent, width=15, height=15, bg=CARD, highlightthickness=0, bd=0, cursor="hand2")
        icon.create_oval(1, 1, 14, 14, fill="#e2e7ec", outline="")
        icon.create_text(7.5, 7.5, text="?", fill=ACCENT_DARK, font=self.F["caption"])
        Tooltip(icon, HELP[key], self.F["small"])
        return icon

    def _caption(self, parent, label, help_key=None):
        row = tk.Frame(parent, bg=CARD)
        self._lbl(row, label, muted=True).pack(side="left")
        if help_key:
            self._help(row, help_key).pack(side="left", padx=(3, 0))
        return row

    def _field(self, parent, label, var, width=8, col=0, row=0, padx=(0, 10), help_key=None):
        """Small label (with optional help icon) above an entry."""
        box = tk.Frame(parent, bg=CARD)
        box.grid(row=row, column=col, sticky="ew", padx=padx, pady=(0, 6))
        self._caption(box, label, help_key).pack(anchor="w")
        e = ttk.Entry(box, textvariable=var, width=width)
        e.pack(fill="x", pady=(2, 0))
        return e

    def _status(self, parent, text):
        return tk.Label(parent, text=text, bg=CARD, fg=MUTED, font=self.F["small"], wraplength=300, justify="left", anchor="w")

    # ---- layout ----
    def _build(self):
        F = self.F
        hdr = tk.Frame(self.root, bg=HEADER, height=60)
        hdr.pack(side="top", fill="x")
        hdr.pack_propagate(False)
        tl = tk.Frame(hdr, bg=HEADER)
        tl.pack(side="left", padx=18)
        tk.Label(tl, text="F9P Turbine Test Logger", bg=HEADER, fg=HEADER_FG, font=F["title"]).pack(anchor="w")
        tk.Label(tl, text="Wind turbine GNSS field test  ·  u-blox F9P  ·  UBX raw logging", bg=HEADER, fg=HEADER_MUTED, font=F["small"]).pack(anchor="w")
        self.pill = tk.Label(hdr, text="NOT CONNECTED", bg=IDLE, fg="white", font=F["pill"], padx=14, pady=6)
        self.pill.pack(side="right", padx=18)
        self.clock = tk.Label(hdr, text="", bg=HEADER, fg=HEADER_FG, font=F["clock"])
        self.clock.pack(side="right", padx=(0, 4))
        ttk.Button(hdr, text="Open data folder", style="Header.TButton", command=self.open_data_folder).pack(side="right", padx=(0, 18))

        body = tk.Frame(self.root, bg=BG)
        body.pack(fill="both", expand=True)
        self._build_sidebar(body)
        self._build_main(body)

    def _build_sidebar(self, body):
        side = tk.Frame(body, bg=BG)
        side.pack(side="left", fill="y")
        canvas = tk.Canvas(side, bg=BG, highlightthickness=0, bd=0, width=368)
        bar = ttk.Scrollbar(side, orient="vertical", command=canvas.yview)
        canvas.configure(yscrollcommand=bar.set)
        canvas.pack(side="left", fill="y")
        left = tk.Frame(canvas, bg=BG, padx=14, pady=12)
        win = canvas.create_window((0, 0), window=left, anchor="nw")

        def sync(_=None):
            canvas.configure(scrollregion=canvas.bbox("all"))
            canvas.itemconfigure(win, width=canvas.winfo_width())
            need = left.winfo_reqheight() > canvas.winfo_height() > 1
            if need and not bar.winfo_ismapped():
                bar.pack(side="right", fill="y")
            elif not need and bar.winfo_ismapped():
                bar.pack_forget()
        left.bind("<Configure>", sync)
        canvas.bind("<Configure>", sync)
        wheel = lambda e: canvas.yview_scroll(-1 if (getattr(e, "delta", 0) > 0 or e.num == 4) else 1, "units")
        side.bind("<Enter>", lambda e: [self.root.bind_all(s, wheel) for s in ("<MouseWheel>", "<Button-4>", "<Button-5>")])
        side.bind("<Leave>", lambda e: [self.root.unbind_all(s) for s in ("<MouseWheel>", "<Button-4>", "<Button-5>")])

        self.port_var, self.baud_var = tk.StringVar(), tk.StringVar(value="auto")
        self.rate_var, self.persist_var = tk.StringVar(value="5"), tk.BooleanVar(value=True)
        self.session_var, self.role_var = tk.StringVar(value="main"), tk.StringVar(value="footprint")
        self.ant_h_var, self.ant_var = tk.StringVar(value="1.50"), tk.StringVar()
        self.folder_var = tk.StringVar(value=os.path.join(os.path.expanduser("~"), "turbine_test_data"))

        c = self._card(left, "1", "Connect")
        self.badges = [c.badge]
        c.columnconfigure(1, weight=1)
        self._lbl(c, "Port", muted=True).grid(row=0, column=0, columnspan=3, sticky="w")
        self.port_box = ttk.Combobox(c, textvariable=self.port_var, state="readonly")
        self.port_box.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(2, 8))
        self._lbl(c, "Baud", muted=True).grid(row=2, column=0, sticky="w", padx=(0, 8))
        ttk.Combobox(c, textvariable=self.baud_var, values=["auto"] + [str(b) for b in BAUDS], width=8, state="readonly").grid(row=2, column=1, sticky="w")
        ttk.Button(c, text="Refresh ports", command=self.refresh_ports).grid(row=2, column=2, sticky="e")
        self.connect_btn = ttk.Button(c, text="Connect", style="Accent.TButton", command=self.on_connect)
        self.connect_btn.grid(row=3, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.conn_lbl = self._status(c, "Not connected")
        self.conn_lbl.grid(row=4, column=0, columnspan=3, sticky="w", pady=(8, 0))

        c = self._card(left, "2", "Configure receiver", "test plan §5")
        self.badges.append(c.badge)
        c.columnconfigure(2, weight=1)
        self._lbl(c, "Rate (Hz)", muted=True).grid(row=0, column=0, sticky="w", padx=(0, 8))
        ttk.Combobox(c, textvariable=self.rate_var, values=["1", "2", "5", "10"], width=4, state="readonly").grid(row=0, column=1, sticky="w")
        ttk.Checkbutton(c, text="Save to receiver flash", variable=self.persist_var).grid(row=0, column=2, sticky="e")
        self.config_btn = ttk.Button(c, text="Apply test configuration", style="Accent.TButton", command=self.on_configure)
        self.config_btn.grid(row=1, column=0, columnspan=3, sticky="ew", pady=(12, 0))
        self.config_lbl = self._status(c, "Not configured in this session")
        self.config_lbl.grid(row=2, column=0, columnspan=3, sticky="w", pady=(8, 0))

        c = self._card(left, "3", "Session")
        self.badges.append(c.badge)
        c.columnconfigure(0, weight=1, uniform="s")
        c.columnconfigure(1, weight=1, uniform="s")
        for col, (label, var, values) in enumerate((("Session", self.session_var, ["baseline", "main"]), ("Receiver role", self.role_var, ["footprint", "reference"]))):
            box = tk.Frame(c, bg=CARD)
            box.grid(row=0, column=col, sticky="ew", padx=(0, 10) if col == 0 else 0, pady=(0, 6))
            self._lbl(box, label, muted=True).pack(anchor="w")
            ttk.Combobox(box, textvariable=var, values=values, state="readonly", width=10).pack(fill="x", pady=(2, 0))
        self._field(c, "Antenna height (m)", self.ant_h_var, col=0, row=1, help_key="antenna_height")
        self._field(c, "Antenna model / serial", self.ant_var, col=1, row=1, padx=0, help_key="antenna")
        box = tk.Frame(c, bg=CARD)
        box.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 6))
        self._lbl(box, "Data folder (sorted by date / session)", muted=True).pack(anchor="w")
        row = tk.Frame(box, bg=CARD)
        row.pack(fill="x", pady=(2, 0))
        ttk.Entry(row, textvariable=self.folder_var, width=8).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse", width=7, command=self.pick_folder).pack(side="left", padx=(6, 0))
        ttk.Button(row, text="Open", width=5, command=self.open_data_folder).pack(side="left", padx=(6, 0))

        ttk.Separator(c).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(6, 8))
        tk.Label(c, text="Turbine geometry  (optional, footprint only)", bg=CARD, fg=FG, font=self.F["body"]).grid(row=4, column=0, columnspan=2, sticky="w", pady=(0, 4))
        geo = tk.Frame(c, bg=CARD)
        geo.grid(row=6, column=0, columnspan=2, sticky="ew")
        self.geo = {}
        for i, (key, label, hk) in enumerate((("distance_to_tower_m", "Dist (m)", "distance"), ("bearing_to_tower_deg", "Bearing °", "bearing"),
                                              ("hub_height_m", "Hub (m)", "hub"), ("rotor_diameter_m", "Rotor (m)", "rotor"))):
            geo.columnconfigure(i, weight=1)
            self.geo[key] = tk.StringVar()
            self._field(geo, label, self.geo[key], width=5, col=i, padx=(0, 8) if i < 3 else 0, help_key=hk)
        self.log_btn = ttk.Button(c, text="Start logging", style="Accent.TButton", command=self.on_log)
        self.log_btn.grid(row=8, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        self.file_lbl = self._status(c, "No file open")
        self.file_lbl.grid(row=9, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _build_main(self, body):
        F = self.F
        right = tk.Frame(body, bg=BG, pady=14)
        right.pack(side="left", fill="both", expand=True, padx=(0, 14))

        tiles = tk.Frame(right, bg=BG)
        tiles.pack(fill="x")
        self.tiles = {}
        specs = (("fix", "Fix"), ("sats", "Satellites"), ("pdop", "PDOP"), ("acc", "Accuracy"), ("cno", "Mean C/N0"),
                 ("signals", "Signals"), ("epochs", "Epochs logged"), ("health", "Data health"))
        for i, (key, caption) in enumerate(specs):
            tiles.columnconfigure(i, weight=1, uniform="tile")
            outer = tk.Frame(tiles, bg=LINE)
            outer.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            inner = tk.Frame(outer, bg=CARD, padx=12, pady=8)
            inner.pack(fill="both", expand=True, padx=1, pady=1)
            tk.Label(inner, text=caption.upper(), bg=CARD, fg=MUTED, font=F["caption"]).pack(anchor="w")
            v = tk.Label(inner, text="–", bg=CARD, fg=FG, font=F["value"])
            v.pack(anchor="w")
            s = tk.Label(inner, text=" ", bg=CARD, fg=MUTED, font=F["small"])
            s.pack(anchor="w")
            self.tiles[key] = (v, s)

        bottom = tk.Frame(right, bg=BG)
        bottom.pack(side="bottom", fill="x", pady=(12, 0))
        bottom.columnconfigure(0, weight=3, uniform="b")
        bottom.columnconfigure(1, weight=2, uniform="b")

        plot = tk.Frame(right, bg=LINE)
        plot.pack(fill="both", expand=True, pady=(12, 0))
        self.fig = Figure(figsize=(9, 6), facecolor=CARD)
        gs = self.fig.add_gridspec(2, 2, height_ratios=[1.3, 1], hspace=0.62, wspace=0.22, left=0.05, right=0.98, top=0.9, bottom=0.11)
        self.ax_sky = self.fig.add_subplot(gs[0, 0], projection="polar")
        self.ax_pos = self.fig.add_subplot(gs[0, 1])
        self.ax_bar = self.fig.add_subplot(gs[1, 0])
        self.ax_hist = self.fig.add_subplot(gs[1, 1])
        self.canvas = FigureCanvasTkAgg(self.fig, master=plot)
        self.canvas.get_tk_widget().configure(bg=CARD, highlightthickness=0)
        self.canvas.get_tk_widget().pack(fill="both", expand=True, padx=1, pady=1)

        c = self._card(bottom, None, "Field log", "stamped in UTC", grid=0)
        self.t10_var, self.head_var, self.wind_var, self.note_var = tk.StringVar(), tk.StringVar(), tk.StringVar(), tk.StringVar()
        c.columnconfigure(3, weight=1)
        self._field(c, "10 blade passes (s)", self.t10_var, width=7, col=0, help_key="blade")
        self._field(c, "Heading (°)", self.head_var, width=6, col=1, help_key="heading")
        self._field(c, "Wind", self.wind_var, width=9, col=2, help_key="wind")
        self._field(c, "Note", self.note_var, width=10, col=3, help_key="note")
        self.note_btn = ttk.Button(c, text="Add entry", style="Accent.TButton", command=self.on_note)
        self.note_btn.grid(row=0, column=4, sticky="sew", pady=(0, 6))
        self.note_lbl = self._status(c, "Start logging to enable the field log")
        self.note_lbl.configure(wraplength=600)
        self.note_lbl.grid(row=1, column=0, columnspan=5, sticky="w")

        c = self._card(bottom, None, "Activity", grid=1)
        self.msg = tk.Text(c, height=4, wrap="word", state="disabled", font=F["mono"], bg=CARD, fg=FG, relief="flat", bd=0,
                           highlightthickness=0, padx=0, pady=0)
        self.msg.pack(fill="both", expand=True)
        self.msg.tag_configure("time", foreground=FAINT)
        self.msg.tag_configure("bad", foreground=BAD)
        self.msg.tag_configure("good", foreground=GOOD)
        self.draw_plots(None)

    # ---- helpers ----
    def say(self, text, tag=None):
        self.msg.configure(state="normal")
        self.msg.insert("end", time.strftime("%H:%M:%S  ", time.gmtime()), "time")
        self.msg.insert("end", text + "\n", tag or ())
        self.msg.see("end")
        self.msg.configure(state="disabled")

    def run_bg(self, name, fn):
        if self.busy:
            return
        self.busy = True
        self.set_buttons()

        def work():
            try:
                self.results.put((name, fn()))
            except Exception as e:
                self.results.put((name, e))
        threading.Thread(target=work, daemon=True).start()

    def set_buttons(self):
        c, logging = self.link.connected, self.link.logging
        idle = "disabled" if self.busy else "normal"
        self.connect_btn.configure(text="Disconnect" if c else "Connect", style="TButton" if c else "Accent.TButton", state=idle)
        self.config_btn.configure(text="Apply configuration again" if self.configured else "Apply test configuration",
                                  style="TButton" if self.configured else "Accent.TButton",
                                  state=idle if c and not logging else "disabled")
        self.log_btn.configure(text="Stop logging" if logging else "Start logging", style="Danger.TButton" if logging else "Accent.TButton",
                               state=idle if c else "disabled")
        self.note_btn.configure(state="normal" if logging else "disabled")
        for badge, done, n in zip(self.badges, (c, self.configured, logging), ("1", "2", "3")):
            badge.configure(text="✓" if done else n, bg=GOOD if done else ACCENT)

    def refresh_ports(self):
        self.ports = list_ports()
        self.port_box["values"] = [label for _, label in self.ports]
        if self.ports and not self.port_var.get():
            self.port_box.current(0)

    def pick_folder(self):
        d = filedialog.askdirectory(initialdir=self.folder_var.get() or os.path.expanduser("~"))
        if d:
            self.folder_var.set(d)

    def open_data_folder(self):
        folder = self.folder_var.get().strip() or os.path.join(os.path.expanduser("~"), "turbine_test_data")
        try:
            os.makedirs(folder, exist_ok=True)
        except OSError as e:
            messagebox.showerror("Open data folder", f"Cannot create or open the folder:\n{folder}\n\n{e}")
            return
        open_folder(folder)
        self.say(f"Opened {folder}")

    def turbine(self):
        try:
            v = {k: float(s.get()) for k, s in self.geo.items()}
            return Turbine(v["distance_to_tower_m"], v["bearing_to_tower_deg"], v["hub_height_m"], v["rotor_diameter_m"], float(self.ant_h_var.get() or 1.5))
        except (ValueError, ZeroDivisionError):
            return None

    # ---- actions ----
    def on_connect(self):
        if self.link.connected:
            if self.link.logging and not messagebox.askyesno("Disconnect", "Logging is running. Stop logging and disconnect?"):
                return
            self.link.close()
            self.configured = False
            self.conn_lbl.configure(text="Not connected", fg=MUTED)
            self.config_lbl.configure(text="Not configured in this session", fg=MUTED)
            self.say("Disconnected.")
            self.set_buttons()
            return
        label = self.port_var.get()
        port = next((dev for dev, lab in self.ports if lab == label), None)
        if not port:
            messagebox.showwarning("Connect", "Choose a port first.")
            return
        baud = None if self.baud_var.get() == "auto" else int(self.baud_var.get())
        self.conn_lbl.configure(text="Connecting…", fg=MUTED)
        self.run_bg("connect", lambda: self.link.open(port, baud))

    def on_configure(self):
        rate, persist = int(self.rate_var.get()), self.persist_var.get()
        self.config_lbl.configure(text="Applying settings and reading them back…", fg=MUTED)
        self.run_bg("configure", lambda: self.link.configure(rate, persist))

    def on_log(self):
        if self.link.logging:
            if not messagebox.askyesno("Stop logging", "Stop logging and close the file?"):
                return
            path = self.link.stop_log()
            if path:
                self.file_lbl.configure(text=f"Closed {_mid(os.path.basename(path))}", fg=MUTED)
                self.say(f"Stopped. File closed: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
            self.set_buttons()
            return
        with self.link.lock:
            has_raw = self.link.live.pvt is not None and self.link.live.counts.get("RXM-RAWX", 0) > 0
        if not has_raw:
            if not messagebox.askyesno("Start logging", "No raw measurement data (RXM-RAWX) is arriving. The receiver may not be configured.\n\nStart logging anyway?"):
                return
        extra = dict(antenna=self.ant_var.get().strip())
        for key, raw_val, label in [("antenna_height_m", self.ant_h_var.get(), "Antenna height")] + [
                (k, v.get(), k.replace("_", " ")) for k, v in self.geo.items()]:
            txt = raw_val.strip()
            if txt:
                try:
                    extra[key] = float(txt)
                except ValueError:
                    messagebox.showwarning("Start logging", f"{label} must be a number (got {txt!r}).")
                    return
        try:
            path = self.link.start_log(self.folder_var.get(), self.session_var.get(), self.role_var.get(), extra)
        except OSError as e:
            messagebox.showerror("Start logging", f"Cannot create the log file:\n{e}")
            return
        self.file_lbl.configure(text=f"Writing {_mid(os.path.basename(path))}", fg=FG)
        self.note_lbl.configure(text="Add an entry every 15 minutes, and for anything unusual", fg=MUTED)
        self.say(f"Logging to {path}")
        self.set_buttons()

    def on_note(self):
        stamp = self.link.add_field_note(self.t10_var.get().strip(), self.head_var.get().strip(), self.wind_var.get().strip(), self.note_var.get().strip())
        if stamp:
            msg = f"Entry saved at {stamp[11:19]} UTC"
            try:
                msg += f"  ·  blade-pass {10 / float(self.t10_var.get()):.2f} Hz"
            except (ValueError, ZeroDivisionError):
                pass
            self.note_lbl.configure(text=msg, fg=GOOD)
            self.say("Field log: " + msg)
            self.t10_var.set("")
            self.note_var.set("")

    def on_close(self):
        if self.link.logging and not messagebox.askyesno("Quit", "Logging is running. Stop logging and quit?"):
            return
        self.link.close()
        self.root.destroy()

    # ---- periodic update ----
    def tick(self):
        try:
            while True:
                name, res = self.results.get_nowait()
                self.busy = False
                if isinstance(res, Exception):
                    self.say(f"{name} failed: {res}", "bad")
                    if name == "connect":
                        self.conn_lbl.configure(text=f"Could not open the port: {res}", fg=BAD)
                elif name == "connect":
                    ok, text = res
                    self.configured = False
                    self.conn_lbl.configure(text=text.replace("Connected: ", ""), fg=GOOD if ok else BAD)
                    self.say(text, None if ok else "bad")
                elif name == "configure":
                    ok, lines = res
                    self.configured = ok
                    when = time.strftime("%H:%M:%S", time.gmtime())
                    self.config_lbl.configure(text=f"Configured and verified at {when} UTC" if ok else "Configuration failed. See Activity for details.", fg=GOOD if ok else BAD)
                    for line in lines:
                        self.say(line, None if ok else "bad")
                self.set_buttons()
        except queue.Empty:
            pass
        if self.link.error:
            self.say(self.link.error, "bad")
            messagebox.showerror("Receiver link", self.link.error + "\n\nLogging has stopped. Reconnect and start a new file.")
            self.link.error = None
            self.link.close()
            self.configured = False
            self.conn_lbl.configure(text="Connection lost", fg=BAD)
            self.set_buttons()
        snap = self.snapshot()
        self.update_status(snap)
        self.draw_plots(snap)
        self.root.after(1000, self.tick)

    def snapshot(self):
        if not self.link.connected:
            return None
        with self.link.lock:
            lv = self.link.live
            return dict(pvt=dict(lv.pvt) if lv.pvt else None, sats=dict(lv.sats), cno={k: dict(v) for k, v in lv.cno.items()},
                        pos=list(lv.positions), hist=list(lv.cno_hist), jam=dict(lv.jam), epochs=lv.epochs, gaps=lv.gaps,
                        missing=lv.missing, overruns=lv.overruns, tx_errors=lv.tx_errors, last_rx=lv.last_rx, last_ubx=lv.last_ubx,
                        raw=lv.counts.get("RXM-RAWX", 0), nmea=self.link.stream.nmea_seen, rate=lv.rate_hz)

    def _tile(self, key, value, sub=" ", color=FG):
        v, s = self.tiles[key]
        v.configure(text=value, fg=color)
        s.configure(text=sub)

    def update_status(self, s):
        now = time.monotonic()
        if s is None:
            self.pill.configure(text="NOT CONNECTED", bg=IDLE)
            self.clock.configure(text=time.strftime("%H:%M:%S UTC", time.gmtime()), fg=HEADER_MUTED)
            for k in self.tiles:
                self._tile(k, "–")
            return
        logging = self.link.logging
        problem = s["gaps"] or s["overruns"] or s["tx_errors"]
        if now - s["last_rx"] > 2.5:
            pill = ("NO DATA FROM RECEIVER", BAD)
        elif now - s["last_ubx"] > 2.5 or not s["raw"]:
            pill = ("CONNECTED · NOT CONFIGURED", WARN)
        elif logging:
            pill = ("LOGGING · CHECK GAPS", WARN) if problem else ("● LOGGING", GOOD)
        else:
            pill = ("RECEIVING · NOT LOGGING", ACCENT)
        self.pill.configure(text=pill[0], bg=pill[1])
        if logging and self.link.log_start is not None:
            el = max(0, int(now - self.link.log_start))
            self.clock.configure(text=f"{el // 3600:d}:{el % 3600 // 60:02d}:{el % 60:02d}   {self.link.log_bytes / 1e6:.1f} MB", fg=HEADER_FG)
        else:
            self.clock.configure(text=time.strftime("%H:%M:%S UTC", time.gmtime()), fg=HEADER_MUTED)

        p = s["pvt"]
        if p:
            fix = {0: "None", 1: "DR", 2: "2D", 3: "3D", 4: "GNSS+DR", 5: "Time"}.get(p["fix"], str(p["fix"]))
            self._tile("fix", fix, f"{p['hour']:02d}:{p['min']:02d}:{p['sec']:02d} UTC", GOOD if p["fix"] == 3 else BAD)
            self._tile("sats", str(p["numsv"]), "in solution")
            self._tile("pdop", f"{p['pdop']:.2f}", "position DOP", BAD if p["pdop"] > 4 else FG)
            self._tile("acc", f"{p['hacc']:.2f} / {p['vacc']:.2f}", "h / v (m)")
        else:
            for k in ("fix", "sats", "pdop", "acc"):
                self._tile(k, "–", "waiting for NAV-PVT")
        l1 = [v["L1"] for v in s["cno"].values() if "L1" in v]
        l2 = [v["L2"] for v in s["cno"].values() if "L2" in v]
        l1_s = f"{np.mean(l1):.1f}" if l1 else "–"
        l2_s = f"{np.mean(l2):.1f}" if l2 else "–"
        self._tile("cno", f"{l1_s} / {l2_s}" if (l1 or l2) else "–", "L1 / L2 (dB-Hz)")
        self._tile("signals", f"{len(l1)} / {len(l2)}", "L1 / L2 tracked")
        if logging:
            self._tile("epochs", f"{s['epochs']:,}", f"at {s['rate'] or '?'} Hz")
        else:
            self._tile("epochs", "–", "not logging")
        jam = " / ".join(str(s["jam"].get(b, "–")) for b in (0, 1)) if s["jam"] else ""
        if problem:
            text = f"{s['gaps']} gap{'s' if s['gaps'] != 1 else ''}" if s["gaps"] else "Overruns"
            self._tile("health", text, f"{s['missing']} lost · {s['overruns']} overrun", BAD)
        else:
            self._tile("health", "OK", f"no gaps · jam {jam}" if jam else "no gaps", GOOD)

    # ---- plots ----
    @staticmethod
    def _axes(ax, title):
        ax.set_facecolor(CARD)
        ax.set_title(title, loc="left", fontsize=10.5, fontweight="bold", color=FG, pad=10)
        ax.tick_params(colors=MUTED, labelsize=8, length=0)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(AXIS)
        ax.grid(color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)

    @staticmethod
    def _empty(ax, text):
        ax.text(0.5, 0.5, text, transform=ax.transAxes, ha="center", va="center", fontsize=9, color=FAINT)

    def draw_plots(self, s):
        self._draw_sky(s)
        self._draw_pos(s)
        self._draw_bars(s)
        self._draw_hist(s)
        self.canvas.draw_idle()

    def _draw_sky(self, s):
        ax = self.ax_sky
        ax.clear()
        ax.set_facecolor(CARD)
        ax.set_theta_zero_location("N")
        ax.set_theta_direction(-1)
        ax.set_ylim(0, 90)
        ax.set_yticks([30, 60])
        ax.set_yticklabels(["60°", "30°"], fontsize=7, color=FAINT)
        ax.set_rlabel_position(112)
        ax.set_xticks(np.radians([0, 90, 180, 270]))
        ax.set_xticklabels(["N", "E", "S", "W"], fontsize=9, color=MUTED)
        ax.tick_params(pad=2)
        ax.grid(color=GRID, linewidth=0.8)
        ax.spines["polar"].set_color(AXIS)
        ax.set_title("Sky view", loc="left", fontsize=10.5, fontweight="bold", color=FG, pad=20)
        t = self.turbine()
        if t is not None and self.role_var.get() == "footprint":
            oa, oe = t.outline()
            th = np.unwrap(np.radians(oa))
            ax.fill(th, 90 - oe, color=FG, alpha=0.06, lw=0)
            ax.plot(th, 90 - oe, color=FG, lw=1.0, alpha=0.7)
            ax.plot(np.radians([t.bearing, t.bearing]), [90, 90 - t.hub_el], color=FG, lw=2.2, alpha=0.7, solid_capstyle="butt")
        if not s or not s["sats"]:
            ax.text(0, 0, "Waiting for\nsatellite data", ha="center", va="center", fontsize=9, color=FAINT)
            return
        keys = [k for k, (a, e) in s["sats"].items() if e > 0]
        handles = []
        placed = []
        for k in sorted(keys, key=lambda k: -s["sats"][k][1]):
            az, el = s["sats"][k]
            c = s["cno"].get(k, {}).get("L1")
            th, r = np.radians(az), 90 - el
            if c is None:
                ax.scatter([th], [r], s=34, facecolors=CARD, edgecolors=FAINT, linewidths=1.2, zorder=3)
            else:
                color = next(col for lo, col, _ in CNO_BINS + ((0, "#c9dcf5", ""),) if c >= lo)
                ax.scatter([th], [r], s=58, color=color, edgecolors=CARD, linewidths=1.2, zorder=4)
            xy = (r * np.sin(th), r * np.cos(th))
            if all(np.hypot(xy[0] - p[0], xy[1] - p[1]) > 11 for p in placed):
                placed.append(xy)
                ax.annotate(ubx.sat_name(*k), (th, r), textcoords="offset points", xytext=(6, 3), fontsize=7, color=MUTED, zorder=5)
        for lo, col, label in CNO_BINS:
            handles.append(Line2D([], [], marker="o", ls="", markersize=7, markerfacecolor=col, markeredgecolor=col, label=label))
        handles.append(Line2D([], [], marker="o", ls="", markersize=6, markerfacecolor=CARD, markeredgecolor=FAINT, label="not tracked"))
        ax.legend(handles=handles, title="L1 C/N0", title_fontsize=8, fontsize=8, frameon=False, loc="upper left",
                  bbox_to_anchor=(1.06, 1.02), labelcolor=MUTED, handletextpad=0.3, borderaxespad=0)

    def _draw_pos(self, s):
        ax = self.ax_pos
        ax.clear()
        self._axes(ax, "Position scatter about the mean")
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        lim = 3.0
        if s and len(s["pos"]) > 1:
            pos = np.array(s["pos"])
            e, n, _ = llh_to_enu(pos[:, 0], pos[:, 1], pos[:, 2], pos.mean(0))
            lim = max(3.0, float(np.ceil(np.percentile(np.abs(np.r_[e, n]), 99))))
            ax.scatter(e, n, s=5, color=ACCENT, alpha=0.35, linewidths=0, zorder=3)
            ax.scatter(e[-1:], n[-1:], s=36, color=FG, edgecolors=CARD, linewidths=1.2, zorder=4)
            rms = float(np.sqrt(np.mean(e ** 2 + n ** 2)))
            ax.text(1.0, 0.0, f"{len(e):,} fixes\nRMS {rms:.2f} m", transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color=MUTED)
        else:
            self._empty(ax, "Waiting for a position fix")
        step = 1 if lim <= 4 else int(np.ceil(lim / 4))
        for r in range(step, int(lim) + 1, step):
            ax.add_patch(Circle((0, 0), r, fill=False, ec=GRID, lw=0.9, zorder=1))
            ax.text(r * 0.707 + 0.05, r * 0.707 + 0.05, f"{r} m", fontsize=7, color=FAINT, zorder=2)
        ax.axhline(0, color=GRID, lw=0.9, zorder=1)
        ax.axvline(0, color=GRID, lw=0.9, zorder=1)
        ax.text(0, lim * 0.98, "N", ha="center", va="top", fontsize=8, color=MUTED)
        ax.text(lim * 0.98, 0, "E", ha="right", va="center", fontsize=8, color=MUTED, backgroundcolor=CARD)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal", adjustable="box")

    def _draw_bars(self, s):
        ax = self.ax_bar
        ax.clear()
        self._axes(ax, "C/N0 by satellite (dB-Hz)")
        ax.set_title("C/N0 by satellite (dB-Hz)", loc="left", fontsize=10.5, fontweight="bold", color=FG, pad=22)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 55)
        if s and s["cno"]:
            order = {0: 0, 2: 1, 6: 2, 3: 3, 5: 4, 1: 5}
            keys = sorted(s["cno"], key=lambda k: (order.get(k[0], 9), k[1]))
            x = np.arange(len(keys))
            ax.bar(x - 0.21, [s["cno"][k].get("L1", 0) for k in keys], 0.4, color=ACCENT, label="L1 band")
            ax.bar(x + 0.21, [s["cno"][k].get("L2", 0) for k in keys], 0.4, color=L2_COLOR, label="L2 band")
            ax.set_xticks(x)
            ax.set_xticklabels([ubx.sat_name(*k) for k in keys], rotation=90, fontsize=7)
            ax.set_xlim(-0.7, len(keys) - 0.3)
            ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8, frameon=False, labelcolor=MUTED, borderaxespad=0.2)
        else:
            ax.set_xticks([])
            self._empty(ax, "Waiting for raw measurements (RXM-RAWX)")

    def _draw_hist(self, s):
        ax = self.ax_hist
        ax.clear()
        self._axes(ax, "Mean C/N0, last 10 minutes (dB-Hz)")
        ax.set_title("Mean C/N0, last 10 minutes (dB-Hz)", loc="left", fontsize=10.5, fontweight="bold", color=FG, pad=22)
        ax.set_xlim(-10, 1.9)
        ax.set_xticks([-10, -8, -6, -4, -2, 0])
        ax.spines["bottom"].set_bounds(-10, 0)
        ax.set_xlabel("minutes ago", fontsize=8, color=MUTED)
        if s and len(s["hist"]) > 1:
            h = np.array(s["hist"])
            tm = (h[:, 0] - h[-1, 0]) / 60
            ax.plot(tm, h[:, 1], color=ACCENT, lw=1.8)
            ax.plot(tm, h[:, 2], color=L2_COLOR, lw=1.8)
            for col, color, label in ((1, ACCENT, "L1"), (2, L2_COLOR, "L2")):
                if not np.isnan(h[-1, col]):
                    ax.scatter([0], [h[-1, col]], s=22, color=color, zorder=3, clip_on=False)
                    ax.annotate(f"{label} {h[-1, col]:.1f}", (0, h[-1, col]), xytext=(7, 0), textcoords="offset points",
                                ha="left", va="center", fontsize=8, color=color, fontweight="bold")
            vals = h[:, 1:][~np.isnan(h[:, 1:])]
            lo, hi = (vals.min(), vals.max()) if len(vals) else (30, 50)
            ax.set_ylim(max(15, np.floor(lo - 4)), min(60, np.ceil(hi + 4)))
        else:
            ax.set_ylim(25, 55)
            self._empty(ax, "Builds up while data arrives")


def main():
    if sys.platform.startswith("win"):
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass
    root = tk.Tk()
    LoggerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
