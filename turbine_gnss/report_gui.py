"""Report generator front end: a file-picker window, or a command line when arguments are given."""
import argparse
import glob
import json
import os
import queue
import subprocess
import sys
import threading

FIELDS = [
    ("footprint", "Footprint receiver, main session (.ubx)", False),
    ("reference", "Reference receiver, main session (.ubx)", False),
    ("base_fp", "Footprint receiver, baseline session (.ubx, optional)", False),
    ("base_rf", "Reference receiver, baseline session (.ubx, optional)", False),
    ("site", "Site file (.json, optional)", False),
]
PATTERNS = {"footprint": "*_main_footprint_*.ubx", "reference": "*_main_reference_*.ubx", "base_fp": "*_baseline_footprint_*.ubx",
            "base_rf": "*_baseline_reference_*.ubx", "site": "site*.json"}


def find_in_folder(folder):
    """Newest file matching each logger naming pattern, in the folder or any subfolder (date/session layout)."""
    out = {}
    for key, pat in PATTERNS.items():
        hits = glob.glob(os.path.join(folder, pat)) + glob.glob(os.path.join(folder, "**", pat), recursive=True)
        hits = [h for h in hits if os.sep + "report" + os.sep not in h]
        if hits:
            out[key] = max(set(hits), key=os.path.basename)   # names start with the UTC time stamp
    return out


def default_out(footprint_path):
    """<test folder>/report: beside the main/ and baseline/ session folders when that layout is in use."""
    d = os.path.dirname(os.path.abspath(footprint_path))
    if os.path.basename(d) in ("main", "baseline"):
        d = os.path.dirname(d)
    return os.path.join(d, "report")


def generate(paths, out_dir, formats, progress=print, window=None, base_window=None):
    from . import report
    site = {}
    if paths.get("site"):
        with open(paths["site"]) as f:
            site = json.load(f)
    if bool(paths.get("footprint")) != bool(paths.get("reference")):
        return report.run_single(paths.get("footprint") or paths["reference"], site, out_dir, formats, progress, window)
    return report.run(paths["footprint"], paths["reference"], site, out_dir, paths.get("base_fp") or None, paths.get("base_rf") or None, formats, progress,
                      window, base_window)


def collect_span(path):
    """First and last fully resolved GPS time in a .ubx file, or None if the receiver never had the time."""
    import struct
    from . import ubx
    from .headless import gps_utc

    def pvt_times(buf):
        out = []
        for k, pl in ubx.iter_frames(buf):
            if k == ubx.NAV_PVT:
                try:
                    t = gps_utc(ubx.decode_pvt(pl))
                except (struct.error, IndexError, ValueError):
                    continue
                if t:
                    out.append(t)
        return out

    size = os.path.getsize(path)
    if size == 0:
        return None
    chunk, overlap = 262144, 1024
    with open(path, "rb") as f:
        if size <= 2 * chunk:
            ts = pvt_times(f.read())
            return (ts[0], ts[-1]) if ts else None
        first = None
        pos = 0
        while pos < size:
            f.seek(pos)
            ts = pvt_times(f.read(chunk + overlap))
            if ts:
                first = ts[0]
                break
            pos += chunk
        if first is None:
            return None
        last = first
        end = size
        while end > 0:
            start = max(0, end - chunk)
            f.seek(start)
            ts = pvt_times(f.read(min(size - start, chunk + overlap)))
            if ts:
                last = ts[-1]
                break
            end = start
        return (first, last)


def batch(folder, out_root=None, formats=("docx", "pdf", "html"), progress=print, min_overlap_s=60.0):
    """A report for every collect under `folder`: a comparison report for each footprint and reference
    collect that overlap in time by at least `min_overlap_s`, a single-receiver report for every collect
    left over. Reports that are newer than their data and this code (and contain all requested formats) are kept, so
    re-running after the next data pull only makes what changed.
    Returns {report folder: "written" | "up to date" | "failed: <why>"}."""
    from . import report
    out_root = out_root or os.path.join(folder, "reports")
    files = {}
    for p in glob.glob(os.path.join(folder, "**", "*.ubx"), recursive=True):
        name = os.path.basename(p)
        if name not in files or os.path.getsize(p) > os.path.getsize(files[name]):
            files[name] = p                      # the same collect pulled into two folders: keep the longer copy
    spans = {}
    for name, p in sorted(files.items()):
        progress(f"Scanning {name}")
        spans[p] = collect_span(p)
    role = lambda p: next((r for r in ("footprint", "reference") if r in os.path.basename(p).lower()), None)
    stem = lambda p: os.path.splitext(os.path.basename(p))[0]
    fps = [p for p in spans if role(p) == "footprint"]
    rfs = [p for p in spans if role(p) == "reference"]
    jobs = [(f, r) for f in fps for r in rfs
            if spans[f] and spans[r] and (min(spans[f][1], spans[r][1]) - max(spans[f][0], spans[r][0])).total_seconds() >= min_overlap_s]
    results, paired = {}, set()
    code = glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "*.py"))

    def up_to_date(inputs, out):
        newest_in = max(os.path.getmtime(i) for i in (*inputs, *code))
        metrics_path = os.path.join(out, "metrics.json")
        if not os.path.exists(metrics_path) or os.path.getmtime(metrics_path) <= newest_in:
            return False
        prefix = "turbine_gnss_report_" if len(inputs) == 2 else "gnss_single_report_"
        for fmt in formats:
            hits = glob.glob(os.path.join(out, f"{prefix}*.{fmt}"))
            if not hits or max(os.path.getmtime(h) for h in hits) <= newest_in:
                return False
        return True

    def make(inputs, out):
        if up_to_date(inputs, out):
            results[out] = "up to date"
            return True
        progress(f"Report: {os.path.basename(out)}")
        try:
            if len(inputs) == 2:
                report.run(inputs[0], inputs[1], {}, out, formats=formats, progress=progress)
            else:
                report.run_single(inputs[0], {}, out, formats, progress)
        except ValueError as e:                  # e.g. the clocks overlap but the raw measurements do not
            results[out] = f"failed: {e}"
            return False
        results[out] = "written"
        return True

    for f, r in jobs:
        if make((f, r), os.path.join(out_root, f"{stem(f)}__vs__{stem(r)}")):
            paired.update((f, r))
    for p in sorted(spans):
        if p not in paired:
            make((p,), os.path.join(out_root, stem(p)))
    return results


def utc_time(text):
    """ISO date and time, read as UTC unless it names a zone: 2026-12-16T14:05:00 or '2026-12-16 14:05'."""
    import datetime as dt
    try:
        t = dt.datetime.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a date and time: {text!r} (use e.g. 2026-12-16T14:05:00)")
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def open_folder(path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(path)
        elif sys.platform == "darwin":
            subprocess.Popen(["open", path])
        else:
            subprocess.Popen(["xdg-open", path])
    except Exception:
        pass


def gui():
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk

    root = tk.Tk()
    root.title("Turbine GNSS Report Generator")
    root.geometry("860x560")
    frm = ttk.Frame(root, padding=10)
    frm.pack(fill="both", expand=True)
    frm.columnconfigure(1, weight=1)
    var = {k: tk.StringVar() for k, _, _ in FIELDS}
    out_var = tk.StringVar()
    fmt = {f: tk.BooleanVar(value=True) for f in ("docx", "pdf", "html")}
    results = queue.Queue()

    def pick(key):
        types = [("Site file", "*.json")] if key == "site" else [("UBX log", "*.ubx"), ("All files", "*.*")]
        p = filedialog.askopenfilename(filetypes=types)
        if p:
            var[key].set(p)
            if not out_var.get() and key in ("footprint", "reference"):
                out_var.set(default_out(p))

    def pick_folder():
        d = filedialog.askdirectory()
        if not d:
            return
        found = find_in_folder(d)
        for k, p in found.items():
            var[k].set(p)
        main_file = found.get("footprint") or found.get("reference")
        out_var.set(default_out(main_file) if main_file else os.path.join(d, "report"))
        say(f"Found {len(found)} of {len(FIELDS)} inputs in {d}" + ("" if found else ". Files must use the logger's names, e.g. 20261210_150000_main_footprint_ID.ubx"))

    def say(text):
        log.configure(state="normal")
        log.insert("end", text + "\n")
        log.see("end")
        log.configure(state="disabled")

    ttk.Button(frm, text="Fill from a data folder...", command=pick_folder).grid(row=0, column=0, columnspan=3, sticky="w", pady=(0, 8))
    for i, (key, label, _) in enumerate(FIELDS, start=1):
        ttk.Label(frm, text=label).grid(row=i, column=0, sticky="w", pady=2)
        ttk.Entry(frm, textvariable=var[key]).grid(row=i, column=1, sticky="ew", padx=6)
        ttk.Button(frm, text="Browse", command=lambda k=key: pick(k)).grid(row=i, column=2)
    r = len(FIELDS) + 1
    ttk.Label(frm, text="Output folder").grid(row=r, column=0, sticky="w", pady=2)
    ttk.Entry(frm, textvariable=out_var).grid(row=r, column=1, sticky="ew", padx=6)
    ttk.Button(frm, text="Browse", command=lambda: out_var.set(filedialog.askdirectory() or out_var.get())).grid(row=r, column=2)
    box = ttk.Frame(frm)
    box.grid(row=r + 1, column=0, columnspan=3, sticky="w", pady=8)
    ttk.Label(box, text="Formats:").pack(side="left")
    for f, label in (("docx", "Word (.docx)"), ("pdf", "PDF"), ("html", "HTML")):
        ttk.Checkbutton(box, text=label, variable=fmt[f]).pack(side="left", padx=8)
    run_btn = ttk.Button(frm, text="Generate report")
    run_btn.grid(row=r + 2, column=0, sticky="w")
    open_btn = ttk.Button(frm, text="Open output folder", state="disabled", command=lambda: open_folder(out_var.get()))
    open_btn.grid(row=r + 2, column=1, sticky="w", padx=6)
    log = tk.Text(frm, height=14, wrap="word", state="disabled")
    log.grid(row=r + 3, column=0, columnspan=3, sticky="nsew", pady=(8, 0))
    frm.rowconfigure(r + 3, weight=1)

    def start():
        paths = {k: v.get().strip() for k, v in var.items()}
        bad = [label for k, label, _ in FIELDS if paths[k] and not os.path.isfile(paths[k])]
        if bad:
            messagebox.showwarning("Generate report", "These files do not exist:\n\n" + "\n".join(bad))
            return
        if not (paths["footprint"] or paths["reference"]):
            messagebox.showwarning("Generate report", "Choose at least one main-session file. One file gives a single-receiver report.")
            return
        if bool(paths["base_fp"]) != bool(paths["base_rf"]):
            messagebox.showwarning("Generate report", "The baseline needs both files, or neither.")
            return
        formats = [f for f, v in fmt.items() if v.get()]
        if not formats:
            messagebox.showwarning("Generate report", "Tick at least one format.")
            return
        out = out_var.get().strip() or default_out(paths["footprint"] or paths["reference"])
        out_var.set(out)
        run_btn.configure(state="disabled")

        def work():
            try:
                results.put(("done", generate(paths, out, formats, lambda m: results.put(("msg", m)))))
            except Exception as e:
                results.put(("error", e))
        threading.Thread(target=work, daemon=True).start()

    def poll():
        try:
            while True:
                kind, val = results.get_nowait()
                if kind == "msg":
                    say(val)
                elif kind == "done":
                    for f, p in val.items():
                        say(f"{f}: {p}")
                    say("Finished.")
                    run_btn.configure(state="normal")
                    open_btn.configure(state="normal")
                else:
                    say(f"FAILED: {val}")
                    messagebox.showerror("Generate report", str(val))
                    run_btn.configure(state="normal")
        except queue.Empty:
            pass
        root.after(200, poll)

    run_btn.configure(command=start)
    root.after(200, poll)
    root.mainloop()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Combine footprint and reference F9P logs into the turbine test report. "
                                             "Give only one main-session file for a single-receiver data report.")
    ap.add_argument("--all", metavar="FOLDER", dest="all_folder",
                    help="report on every collect under FOLDER: footprint and reference collects that overlap in time "
                         "get a comparison report, the rest a single-receiver report; written to FOLDER/reports unless --out")
    ap.add_argument("--folder", help="data folder; picks the newest files that use the logger's naming")
    ap.add_argument("--footprint")
    ap.add_argument("--reference")
    ap.add_argument("--baseline-footprint", dest="base_fp")
    ap.add_argument("--baseline-reference", dest="base_rf")
    ap.add_argument("--site")
    ap.add_argument("--out")
    ap.add_argument("--formats", default="docx,pdf,html")
    ap.add_argument("--window", nargs=2, type=utc_time, metavar=("START", "END"),
                    help="UTC times of the main session inside longer recordings, e.g. 2026-12-16T14:05:00 2026-12-16T15:05:00")
    ap.add_argument("--baseline-window", nargs=2, type=utc_time, metavar=("START", "END"), dest="base_window",
                    help="UTC times of the co-located baseline; the baseline files may be the same files as the main session")
    a = ap.parse_args(argv)
    formats = [f.strip().lower() for f in a.formats.split(",") if f.strip()]
    bad_fmt = [f for f in formats if f not in ("html", "docx", "pdf")]
    if not formats or bad_fmt:
        ap.error(f"invalid --formats {a.formats!r}: choose from html, docx, pdf")
    if a.all_folder:
        res = batch(a.all_folder, a.out, formats)
        for out, state in res.items():
            print(f"{state}: {out}")
        return
    if not (a.folder or a.footprint or a.reference):
        return gui()
    paths = find_in_folder(a.folder) if a.folder else {}
    paths.update({k: v for k, v in dict(footprint=a.footprint, reference=a.reference, base_fp=a.base_fp, base_rf=a.base_rf, site=a.site).items() if v})
    main_file = paths.get("footprint") or paths.get("reference")
    if not main_file:
        ap.error("need at least one main-session file (use --folder, --footprint or --reference)")
    if bool(paths.get("base_fp")) != bool(paths.get("base_rf")):
        ap.error("the baseline needs both --baseline-footprint and --baseline-reference, or neither")
    out = a.out or default_out(main_file)
    try:
        written = generate(paths, out, formats, window=a.window, base_window=a.base_window)
    except ValueError as e:   # bad or non-overlapping inputs: say what, without a traceback
        ap.exit(2, f"error: {e}\n")
    for f, p in written.items():
        print(f"{f}: {p}")


if __name__ == "__main__":
    main()
