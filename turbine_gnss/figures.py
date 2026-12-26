"""Report figures. Footprint is always blue, reference always grey."""
import os

import numpy as np
import matplotlib
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

BLUE, GREY, INK, INK2, GRID, AXIS, SURF = "#2a78d6", "#898781", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SEQ = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#86b6ef", "#2a78d6", "#0d366b"])
DIV = LinearSegmentedColormap.from_list("div", ["#eb6834", "#f0efec", "#2a78d6"])
RC = {
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
}
PAIR = (("Reference", GREY), ("Footprint", BLUE))
ORANGE, GREEN = "#eb6834", "#1f9e6e"


def _save(fig, out, name, stamp):
    if stamp:
        fig.text(0.995, 0.995, stamp, ha="right", va="top", fontsize=8, color=GREY)
    path = os.path.join(out, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    return path


def _legend(ax, ncol=4, loc="upper right", **kw):
    """Legend inside the axes, with the y range stretched upward so it sits clear of the data."""
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo, hi + 0.22 * (hi - lo))
    ax.legend(loc=loc, ncol=ncol, fontsize=8, **kw)


def _polar(ax, title):
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 90)
    ax.set_yticks([0, 30, 60, 90])
    ax.set_yticklabels(["90°", "60°", "30°", ""], fontsize=7, color=GREY)
    ax.set_xticks(np.radians([0, 90, 180, 270]))
    ax.set_xticklabels(["N", "E", "S", "W"])
    ax.spines["polar"].set_color(AXIS)
    ax.set_title(title, pad=14)


def _turbine(ax, turbine, label=True):
    if turbine is None:
        return
    az, el = turbine.outline()
    ax.plot(np.radians(az), 90 - el, color=INK, lw=1.3)
    for s in (-1, 1):
        ax.plot(np.radians([turbine.bearing + s * turbine.tower_half] * 2), [90, 90 - turbine.hub_el], color=INK, lw=1.0)
    if label:
        ax.annotate("rotor disc", xy=(np.radians(turbine.bearing + 33), 90 - turbine.hub_el + 14),
                    xytext=(np.radians(turbine.bearing + 70), 84), fontsize=8, color=INK,
                    arrowprops=dict(arrowstyle="-", color=INK, lw=0.6))


def _mark_hits(ax, segs):
    """Ring each two-minute window where blade-rate modulation was detected."""
    hits = [g for g in (segs or []) if g["hit"]]
    if hits:
        ax.scatter(np.radians([g["az"] for g in hits]), [90 - g["el"] for g in hits], s=26, facecolors="none", edgecolors=INK,
                   linewidths=0.6, alpha=0.75, zorder=5, label="flagged by the blade-rate search")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), fontsize=8, handletextpad=0.2)


def _bins30(ds, sky, band=0, bin_ms=30000):
    """Mean C/N0 per satellite and time bin (30 s, L1 by default): keys (sat key * 1e9 + bin number), cno, az, el."""
    raw = ds.raw
    sel = sky & (raw["band"] == band) & ~np.isnan(raw["el"])
    key = (raw["gnss"][sel].astype(np.int64) * 256 + raw["sv"][sel]) * 10 ** 9 + raw["tk"][sel] // bin_ms % 10 ** 9
    uk, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    mean = lambda v: np.bincount(inv, v) / n
    az = np.degrees(np.arctan2(mean(np.sin(np.radians(raw["az"][sel]))), mean(np.cos(np.radians(raw["az"][sel])))))
    return uk, mean(raw["cno"][sel]), az, mean(raw["el"][sel])


def fig_sky_cn0(fp, rf, afp, arf, turbine, out, stamp="", segs=None):
    has_l2 = (afp["sky"] & (fp.raw["band"] == 1) & ~np.isnan(fp.raw["el"])).any() and \
             (arf["sky"] & (rf.raw["band"] == 1) & ~np.isnan(rf.raw["el"])).any()
    bands = (0, 1) if has_l2 else (0,)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(13, 4.9 * len(bands) + (0.4 if len(bands) > 1 else 0)))
        axs = fig.subplots(len(bands), 3, subplot_kw=dict(projection="polar"), gridspec_kw=dict(wspace=0.35, hspace=0.38), squeeze=False)
        for row, b in enumerate(bands):
            kf, cf, azf, elf = _bins30(fp, afp["sky"], b)
            kr, cr, azr, elr = _bins30(rf, arf["sky"], b)
            vmin, vmax = (34, 48) if b == 0 else (30, 46)
            for col_i, (c, az, el, ttl) in enumerate(((cf, azf, elf, f"Footprint: L{b + 1} C/N0"), (cr, azr, elr, f"Reference: L{b + 1} C/N0"))):
                _polar(axs[row, col_i], ttl)
                sc = axs[row, col_i].scatter(np.radians(az), 90 - el, c=c, cmap=SEQ, vmin=vmin, vmax=vmax, s=5, linewidths=0)
            _turbine(axs[row, 0], turbine, label=(row == 0))
            fig.colorbar(sc, ax=axs[row, :2], orientation="horizontal", fraction=0.045, pad=0.1, label=f"L{b + 1} C/N0, 30 s mean (dB-Hz)")
            _, a, bi = np.intersect1d(kf, kr, return_indices=True)
            _polar(axs[row, 2], f"L{b + 1}: footprint minus reference")
            sd = axs[row, 2].scatter(np.radians(azf[a]), 90 - elf[a], c=cf[a] - cr[bi], cmap=DIV, vmin=-4, vmax=4, s=5, linewidths=0)
            _turbine(axs[row, 2], turbine, False)
            if b == 0:
                _mark_hits(axs[row, 2], segs)
            pad = 0.16 if (b == 0 and segs and any(g["hit"] for g in segs)) else 0.1
            fig.colorbar(sd, ax=axs[row, 2], orientation="horizontal", fraction=0.045, pad=pad, label="C/N0 difference (dB)")
        return _save(fig, out, "fig1_skyplot_cn0.png", stamp)


def fig_cn0_elevation(fp, rf, afp, arf, turbine, out, stamp=""):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 3.8))
        axs = fig.subplots(1, 2, sharey=True)
        edges = np.arange(5, 91, 5)
        mid = edges[:-1] + 2.5
        for b, ax in enumerate(axs):
            for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
                raw = ds.raw
                sel = arr["sky"] & (raw["band"] == b) & ~np.isnan(raw["el"])
                idx = np.digitize(raw["el"][sel], edges) - 1
                ok = (idx >= 0) & (idx < len(mid))
                n = np.bincount(idx[ok], minlength=len(mid)).astype(float)
                y = np.where(n > 0, np.bincount(idx[ok], raw["cno"][sel][ok], minlength=len(mid)) / np.maximum(n, 1), np.nan)
                ax.plot(mid, y, color=col, lw=2, marker="o", ms=4, label=lab)
            if turbine is not None:
                ax.axvspan(max(5, turbine.hub_el - turbine.rotor_ang), min(90, turbine.hub_el + turbine.rotor_ang), color=GRID, alpha=0.5, lw=0)
                ax.text(turbine.hub_el, 0.03, "rotor elevation span", ha="center", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
            ax.set_title(f"L{b + 1} band")
            ax.set_xlabel("Elevation (deg)")
            ax.set_xlim(5, 90)
        axs[0].set_ylabel("Mean C/N0 (dB-Hz)")
        axs[1].legend(loc="upper right")
        return _save(fig, out, "fig2_cn0_elevation.png", stamp)


def fig_slips(fp, rf, afp, arf, turbine, out, stamp="", segs=None):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(9, 4.6))
        axs = fig.subplots(1, 2, subplot_kw=dict(projection="polar"))
        for ax, ds, arr, col, ttl in ((axs[0], fp, afp, BLUE, "Footprint"), (axs[1], rf, arf, INK2, "Reference")):
            raw = ds.raw
            s = arr["slip"] & ~np.isnan(raw["el"])
            _polar(ax, f"{ttl}: {int(arr['slip'].sum())} cycle slips")
            bg = arr["sky"] & (raw["band"] == 0) & ~np.isnan(raw["el"])
            step = max(1, int(bg.sum() // 6000))
            ax.scatter(np.radians(raw["az"][bg][::step]), 90 - raw["el"][bg][::step], s=1.5, color=GRID, linewidths=0)
            ax.scatter(np.radians(raw["az"][s]), 90 - raw["el"][s], s=22, facecolors=col, edgecolors=SURF, linewidths=0.8, zorder=3)
        _turbine(axs[0], turbine)
        _mark_hits(axs[0], segs)
        return _save(fig, out, "fig4_cycle_slips.png", stamp)


def fig_position(fp, rf, afp, arf, mf, mr, out, stamp=""):
    if not (afp["good"].any() or arf["good"].any()):
        return None
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 7.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=0.35)
        lim = 3.0
        for arr in (afp, arf):
            e, n, _ = arr["enu"]
            if arr["good"].any():
                lim = max(lim, float(np.ceil(np.percentile(np.abs(np.r_[e[arr["good"]], n[arr["good"]]]), 99.5))))
        t0 = _t0(fp, rf)
        ax_t = fig.add_subplot(gs[1, :])
        for j, ((lab, col), ds, arr, m) in enumerate(zip(PAIR[::-1], (fp, rf), (afp, arf), (mf, mr))):
            e, n, _ = arr["enu"]
            g = arr["good"]
            step = max(1, int(g.sum() // 4000))
            ax = fig.add_subplot(gs[0, j])
            ax.set_aspect("equal")
            ax.scatter(e[g][::step], n[g][::step], s=3, color=col, alpha=0.35, linewidths=0)
            ax.axhline(0, color=AXIS, lw=0.8)
            ax.axvline(0, color=AXIS, lw=0.8)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_xlabel("East error (m)")
            ax.set_ylabel("North error (m)")
            ax.set_title(f"{lab}: horizontal RMS {m['h_rms']:.2f} m")
        for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
            e, n, _ = arr["enu"]
            g = arr["good"]
            step = max(1, int(g.sum() // 1500))
            ax_t.plot((ds.pvt["tk"][g][::step] - t0) / 60000, np.hypot(e, n)[g][::step], color=col, lw=1.2, label=lab)
        ax_t.set_xlabel("Time into session (min)")
        ax_t.set_ylabel("Horizontal error (m)")
        ax_t.set_ylim(0, 1.5 * lim)
        ax_t.set_title("Horizontal error against time")
        ax_t.legend(loc="upper right", ncol=2, fontsize=8)
        return _save(fig, out, "fig5_position.png", stamp)


def fig_sats_pdop(fp, rf, out, stamp=""):
    if not (len(fp.pvt["tk"]) or len(rf.pvt["tk"])):
        return None
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 5))
        axs = fig.subplots(2, 1, sharex=True)
        t0 = _t0(fp, rf)
        top = 2.0
        for (lab, col), ds in zip(PAIR, (rf, fp)):
            step = max(1, int(len(ds.pvt["tk"]) // 3000))
            tm = (ds.pvt["tk"][::step] - t0) / 60000
            axs[0].plot(tm, ds.pvt["numsv"][::step], color=col, lw=1.5, label=lab, drawstyle="steps-post")
            pd = ds.pvt["pdop"][::step].astype(float)
            axs[1].plot(tm, np.where(pd >= 99, np.nan, pd), color=col, lw=1.5, label=lab)   # 99.99 means no solution
            top = max(top, float(np.nanpercentile(np.where(pd >= 99, np.nan, pd), 99.5)) if np.any(pd < 99) else 0)
        axs[0].set_title("Satellites used")
        axs[0].set_ylabel("Count")
        _legend(axs[0], 2)
        axs[1].set_title("PDOP")
        axs[1].set_ylabel("PDOP")
        axs[1].set_ylim(0, 1.3 * top)
        axs[1].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, "fig6_sats_pdop.png", stamp)


def fig_spectrum(fp, rf, out, stamp=""):
    blocks = sorted(set(fp.span) & set(rf.span))
    if not blocks:
        return None
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 6))
        axs = fig.subplots(2, len(blocks), sharey="row", sharex="col", squeeze=False, gridspec_kw=dict(height_ratios=[1.4, 1]))
        for j, b in enumerate(blocks):
            for (lab, col), ds in zip(PAIR, (rf, fp)):
                s = ds.span[b]
                f = (s["center"] + np.linspace(-0.5, 0.5, 256) * s["span"]) / 1e6
                axs[0, j].plot(f, s["spectrum"], color=col, lw=1.3, label=lab)
            axs[0, j].set_title(f"RF block {b + 1}: centre {fp.span[b]['center'] / 1e6:.1f} MHz")
            axs[1, j].plot(f, fp.span[b]["spectrum"] - rf.span[b]["spectrum"], color=INK, lw=1.1)
            axs[1, j].axhline(0, color=AXIS, lw=0.8)
            axs[1, j].set_title("Footprint minus reference")
            axs[1, j].set_xlabel("Frequency (MHz)")
        axs[0, 0].set_ylabel("Mean power (dB, relative)")
        axs[1, 0].set_ylabel("Difference (dB)")
        axs[0, -1].legend(loc="upper right", fontsize=8)
        fig.tight_layout()
        return _save(fig, out, "fig7_rf_spectrum.png", stamp)


# ---------- one-receiver data figures (single report, and the per-receiver appendix of the pair report) ----------
CONST = {0: ("GPS", "#2a78d6"), 2: ("Galileo", "#eb6834"), 3: ("BeiDou", "#1f9e6e"), 6: ("GLONASS", "#8a5cc7"), 5: ("QZSS", "#b08a2e"), 1: ("SBAS", GREY)}
FIX = {0: "none", 1: "DR", 2: "2D", 3: "3D", 4: "GNSS+DR", 5: "time"}
CNO_LIM = (15, 50)   # fixed C/N0 colour scale so reports can be compared by eye


def _minutes(tk, t0):
    return (np.asarray(tk) - t0) / 60000


def _sat_label(key):
    from .ubx import sat_name
    return sat_name(int(key) // 256, int(key) % 256)


def fig_d_sky(ds, arr, out, tag, stamp=""):
    raw = ds.raw
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 5))
        axs = fig.subplots(1, 2, subplot_kw=dict(projection="polar"), gridspec_kw=dict(wspace=0.3))
        sel = arr["sky"] & (raw["band"] == 0) & ~np.isnan(raw["el"])
        step = max(1, int(sel.sum() // 20000))
        _polar(axs[0], "L1 C/N0 along satellite tracks")
        sc = axs[0].scatter(np.radians(raw["az"][sel][::step]), 90 - raw["el"][sel][::step], c=raw["cno"][sel][::step], cmap=SEQ,
                            vmin=CNO_LIM[0], vmax=CNO_LIM[1], s=3, linewidths=0)
        fig.colorbar(sc, ax=axs[0], orientation="horizontal", fraction=0.045, pad=0.1, label="C/N0 (dB-Hz)")
        s = arr["slip"] & ~np.isnan(raw["el"])
        _polar(axs[1], f"Cycle slips: {int(arr['slip'].sum())}")
        axs[1].scatter(np.radians(raw["az"][sel][::step]), 90 - raw["el"][sel][::step], s=1.5, color=GRID, linewidths=0)
        axs[1].scatter(np.radians(raw["az"][s]), 90 - raw["el"][s], s=18, color=BLUE, edgecolors=SURF, linewidths=0.6, zorder=3)
        return _save(fig, out, f"{tag}_sky.png", stamp)


def fig_d_cn0_sats(ds, out, tag, stamp=""):
    """C/N0 of every satellite against time, one row per satellite, one panel per band."""
    raw = ds.raw
    t0 = raw["tk"].min()
    bin_ms = 10000
    nb = int((raw["tk"].max() - t0) // bin_ms) + 1
    keys = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    order = {g: i for i, g in enumerate(CONST)}
    sats = sorted(np.unique(keys[raw["band"] >= 0]), key=lambda k: (order.get(k // 256, 99), k % 256))
    if not sats:
        return None
    row = {k: i for i, k in enumerate(sats)}
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 1.5 + 0.13 * len(sats) * 2))
        axs = fig.subplots(2, 1, sharex=True)
        for b, ax in enumerate(axs):
            sel = raw["band"] == b
            r = np.array([row[k] for k in keys[sel]], int) if sel.any() else np.zeros(0, int)
            c = ((raw["tk"][sel] - t0) // bin_ms).astype(int)
            grid = np.full((len(sats), nb), np.nan)
            if len(r):
                idx = r * nb + c
                n = np.bincount(idx, minlength=len(sats) * nb)
                v = np.bincount(idx, raw["cno"][sel], minlength=len(sats) * nb)
                grid = np.where(n > 0, v / np.maximum(n, 1), np.nan).reshape(len(sats), nb)
            im = ax.imshow(grid, aspect="auto", interpolation="nearest", cmap=SEQ, vmin=CNO_LIM[0], vmax=CNO_LIM[1],
                           extent=(0, nb * bin_ms / 60000, len(sats) - 0.5, -0.5))
            ax.set_yticks(range(len(sats)))
            ax.set_yticklabels([_sat_label(k) for k in sats], fontsize=6)
            ax.grid(False)
            ax.set_title(f"L{b + 1} band C/N0 per satellite (10 s means; blank = not tracked)")
        axs[1].set_xlabel("Time into session (min)")
        fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, label="C/N0 (dB-Hz)")
        return _save(fig, out, f"{tag}_cn0_sats.png", stamp)


def fig_d_cn0_dist(ds, arr, out, tag, stamp=""):
    raw = ds.raw
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 3.8))
        axs = fig.subplots(1, 2)
        edges = np.arange(5, 91, 5)
        mid = edges[:-1] + 2.5
        for b, col in ((0, BLUE), (1, "#eb6834")):
            sel = arr["sky"] & (raw["band"] == b) & ~np.isnan(raw["el"])
            idx = np.digitize(raw["el"][sel], edges) - 1
            ok = (idx >= 0) & (idx < len(mid))
            n = np.bincount(idx[ok], minlength=len(mid)).astype(float)
            y = np.where(n > 0, np.bincount(idx[ok], raw["cno"][sel][ok], minlength=len(mid)) / np.maximum(n, 1), np.nan)
            axs[0].plot(mid, y, color=col, lw=2, marker="o", ms=4, label=f"L{b + 1}")
        axs[0].set_title("Mean C/N0 against elevation")
        axs[0].set_xlabel("Elevation (deg)")
        axs[0].set_ylabel("C/N0 (dB-Hz)")
        axs[0].set_xlim(5, 90)
        axs[0].legend(loc="center right")
        bins = np.arange(CNO_LIM[0] - 5, CNO_LIM[1] + 6, 1)
        for g, (name, col) in CONST.items():
            sel = arr["sky"] & (raw["band"] == 0) & (raw["gnss"] == g)
            if sel.any():
                axs[1].hist(raw["cno"][sel], bins=bins, histtype="step", lw=1.6, color=col, density=True, label=f"{name} ({int(sel.sum()):,})")
        axs[1].set_title("L1 C/N0 distribution by constellation")
        axs[1].set_xlabel("C/N0 (dB-Hz)")
        axs[1].set_ylabel("Fraction of observations")
        axs[1].legend(loc="upper left", fontsize=8)
        return _save(fig, out, f"{tag}_cn0_dist.png", stamp)


def fig_d_tracking(ds, out, tag, stamp=""):
    raw, pvt, sat = ds.raw, ds.pvt, ds.sat
    t0 = raw["tk"].min()
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 7))
        axs = fig.subplots(3, 1, sharex=True, gridspec_kw=dict(height_ratios=[2, 1.4, 1]))
        if len(sat["tk"]):
            ts = np.unique(sat["tk"])
            stack, labels, cols = [], [], []
            for g, (name, col) in CONST.items():
                sel = (sat["gnss"] == g) & (sat["cno"] > 0)
                if sel.any():
                    stack.append(np.bincount(np.searchsorted(ts, sat["tk"][sel]), minlength=len(ts)))
                    labels.append(name)
                    cols.append(col)
            if stack:
                axs[0].stackplot(_minutes(ts, t0), *stack, labels=labels, colors=cols, alpha=0.85, lw=0)
            used = np.bincount(np.searchsorted(ts, sat["tk"][sat["used"]]), minlength=len(ts))
            axs[0].plot(_minutes(ts, t0), used, color=INK, lw=1.3, label="used in fix")
        axs[0].set_title("Satellites tracked (C/N0 > 0) by constellation, and used in the fix (NAV-SAT)")
        axs[0].set_ylabel("Satellites")
        _legend(axs[0], 7, "upper left")
        for b, col in ((0, BLUE), (1, "#eb6834")):
            sel = raw["band"] == b
            ep, n = np.unique(raw["tk"][sel], return_counts=True)
            axs[1].plot(_minutes(ep, t0), n, color=col, lw=1, label=f"L{b + 1} signals")
        axs[1].set_title("Signals with raw measurements per epoch (RXM-RAWX)")
        axs[1].set_ylabel("Signals")
        _legend(axs[1], 2, "upper left")
        ok = (pvt["flags"].astype(int) & 1) == 1
        tp = _minutes(pvt["tk"], t0)
        axs[2].plot(tp, pvt["fix"], color=GREY, lw=1, drawstyle="steps-post", label="fix type")
        axs[2].scatter(tp[~ok], pvt["fix"][~ok], s=4, color="#d03b3b", linewidths=0, zorder=3, label="not gnssFixOK")
        axs[2].set_yticks(list(FIX))
        axs[2].set_yticklabels(list(FIX.values()), fontsize=8)
        axs[2].set_ylim(-0.5, 7.5)
        axs[2].set_title("Fix type (NAV-PVT)")
        axs[2].legend(loc="upper right", ncol=2, fontsize=8)
        axs[2].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, f"{tag}_tracking.png", stamp)


def fig_d_dop(ds, out, tag, stamp=""):
    d = ds.dop
    if not len(d["tk"]):
        return None
    t0 = ds.raw["tk"].min()
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 3.4))
        ax = fig.subplots()
        for k, col in (("gdop", INK), ("pdop", BLUE), ("hdop", "#1f9e6e"), ("vdop", "#eb6834"), ("tdop", GREY)):
            y = np.where(d[k] >= 99, np.nan, d[k])   # 99.99 means no solution
            ax.plot(_minutes(d["tk"], t0), y, color=col, lw=1.3, label=k.upper())
        ax.set_title("Dilution of precision (NAV-DOP; gaps = no solution)")
        ax.set_ylabel("DOP")
        ax.set_ylim(0)
        ax.set_xlabel("Time into session (min)")
        _legend(ax, 5)
        return _save(fig, out, f"{tag}_dop.png", stamp)


def fig_d_position(ds, arr, m, out, tag, stamp=""):
    pvt = ds.pvt
    e, n, u = arr["enu"]
    g = arr["good"]
    if not g.any():
        return None
    t0 = ds.raw["tk"].min()
    tm = _minutes(pvt["tk"], t0)[g]
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], hspace=0.38, wspace=0.42)
        ax = fig.add_subplot(gs[0, 0])
        lim = max(1.0, float(np.ceil(np.percentile(np.abs(np.r_[e[g], n[g]]), 99.5))))
        sc = ax.scatter(e[g], n[g], c=tm, cmap=SEQ, s=3, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_xlabel("East (m)")
        ax.set_ylabel("North (m)")
        ax.set_title(f"Horizontal scatter, RMS {m['h_rms']:.2f} m")
        fig.colorbar(sc, ax=ax, fraction=0.046, label="Time (min)")
        ax = fig.add_subplot(gs[0, 1])
        for v, col, lab in ((e, BLUE, "East"), (n, "#1f9e6e", "North"), (u, "#eb6834", "Up")):
            ax.plot(tm, v[g], color=col, lw=0.9, label=lab)
        ax.set_title("Position against time, about the reference position")
        ax.set_ylabel("m")
        _legend(ax, 3)
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(tm, np.hypot(e, n)[g], color=BLUE, lw=0.9, label="horizontal error")
        ax.plot(tm, pvt["hacc"][g], color=INK, lw=1.2, ls="--", label="reported hAcc")
        ax.plot(tm, np.abs(u)[g], color="#eb6834", lw=0.9, label="vertical error")
        ax.plot(tm, pvt["vacc"][g], color=GREY, lw=1.2, ls="--", label="reported vAcc")
        ax.set_title("Error against the receiver's own estimate")
        ax.set_ylabel("m")
        ax.set_ylim(0)
        ax.set_xlabel("Time into session (min)")
        _legend(ax, 2)
        ax = fig.add_subplot(gs[1, 1])
        ax.plot(tm, np.hypot(pvt["vn"], pvt["ve"])[g], color=BLUE, lw=0.9, label="horizontal speed")
        ax.plot(tm, pvt["vd"][g], color="#eb6834", lw=0.9, label="down velocity")
        ax.set_title("Velocity (static antenna: any reading is error)")
        ax.set_ylabel("m/s")
        ax.set_xlabel("Time into session (min)")
        _legend(ax, 2)
        return _save(fig, out, f"{tag}_position.png", stamp)


def fig_d_multipath(ds, arr, out, tag, stamp=""):
    mp = arr["mp"]
    if not len(mp["tk"]):
        return None
    t0 = ds.raw["tk"].min()
    step = max(1, len(mp["tk"]) // 15000)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 3.8))
        axs = fig.subplots(1, 2, sharey=True)
        for name, col in (("mp2", "#eb6834"), ("mp1", BLUE)):
            axs[0].scatter(mp["el"][::step], mp[name][::step], s=2, color=col, alpha=0.4, linewidths=0, label=name.upper())
            axs[1].scatter(_minutes(mp["tk"], t0)[::step], mp[name][::step], s=2, color=col, alpha=0.4, linewidths=0, label=name.upper())
        axs[0].set_title("Code multipath against elevation")
        axs[0].set_xlabel("Elevation (deg)")
        axs[0].set_ylabel("Multipath (m, arc mean removed)")
        axs[0].legend(loc="upper right", markerscale=4)
        axs[1].set_title("Code multipath against time")
        axs[1].set_xlabel("Time into session (min)")
        return _save(fig, out, f"{tag}_multipath.png", stamp)


def fig_d_clock(ds, out, tag, stamp=""):
    c = ds.clock
    if not len(c["tk"]):
        return None
    t0 = ds.raw["tk"].min()
    tm = _minutes(c["tk"], t0)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 5))
        axs = fig.subplots(2, 1, sharex=True)
        axs[0].plot(tm, c["bias"] / 1000, color=BLUE, lw=1.2)
        axs[0].set_title("Receiver clock bias (NAV-CLOCK)")
        axs[0].set_ylabel("µs")
        axs[1].plot(tm, c["drift"], color=BLUE, lw=1.2, label="drift")
        axs[1].set_title("Receiver clock drift")
        axs[1].set_ylabel("ns/s")
        axs[1].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, f"{tag}_clock.png", stamp)


def fig_d_rf(ds, out, tag, stamp=""):
    rf = ds.rf
    if not len(rf["tk"]):
        return None
    t0 = ds.raw["tk"].min()
    blocks = sorted(set(rf["block"].astype(int)))
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 6.5))
        axs = fig.subplots(3, 1, sharex=True)
        for b, col in zip(blocks, (BLUE, "#eb6834", "#1f9e6e")):
            sel = rf["block"] == b
            tm = _minutes(rf["tk"][sel], t0)
            axs[0].plot(tm, 100 * rf["agc"][sel] / 8191, color=col, lw=1.2, label=f"RF block {b + 1}")
            axs[1].plot(tm, rf["noise"][sel], color=col, lw=1.2)
            axs[2].plot(tm, rf["jam"][sel], color=col, lw=1.2)
        axs[0].set_title("AGC gain (MON-RF)")
        axs[0].set_ylabel("% of range")
        _legend(axs[0], len(blocks))
        axs[1].set_title("Noise level")
        axs[1].set_ylabel("noisePerMS")
        axs[2].set_title("CW jamming indicator (0 none, 255 strong)")
        axs[2].set_ylabel("jamInd")
        axs[2].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, f"{tag}_rf.png", stamp)


def fig_d_spectrum(ds, out, tag, stamp=""):
    sp = ds.span_t
    blocks = sorted(set(sp["block"].tolist()) & set(ds.span))
    if not blocks:
        return None
    t0 = ds.raw["tk"].min()
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 6.5))
        axs = fig.subplots(2, len(blocks), squeeze=False, gridspec_kw=dict(height_ratios=[1.3, 1]))
        for j, b in enumerate(blocks):
            s = ds.span[b]
            f = (s["center"] + np.linspace(-0.5, 0.5, 256) * s["span"]) / 1e6
            sel = sp["block"] == b
            spec, tm = sp["spectrum"][sel], _minutes(sp["tk"][sel], t0)
            ax = axs[0, j]
            im = ax.imshow(spec, aspect="auto", interpolation="nearest", cmap=SEQ, origin="lower",
                           extent=(f[0], f[-1], tm[0], tm[-1] if len(tm) > 1 else tm[0] + 1))
            ax.grid(False)
            ax.set_title(f"RF block {b + 1} spectrum over time (MON-SPAN)")
            ax.set_ylabel("Time (min)")
            fig.colorbar(im, ax=ax, fraction=0.046, label="dB")
            ax = axs[1, j]
            ax.fill_between(f, spec.min(0), spec.max(0), color=GRID, lw=0, label="min to max")
            ax.plot(f, spec.mean(0), color=BLUE, lw=1.3, label="mean")
            ax.set_title(f"Centre {s['center'] / 1e6:.1f} MHz, {len(spec)} snapshots")
            ax.set_xlabel("Frequency (MHz)")
            ax.set_ylabel("Power (dB, relative)")
            ax.legend(loc="lower center", ncol=2, fontsize=8)
        fig.tight_layout()
        return _save(fig, out, f"{tag}_spectrum.png", stamp)


def fig_d_slips(ds, arr, out, tag, stamp=""):
    """Every cycle slip: which satellite and when, and the running total per band."""
    raw = ds.raw
    t0 = raw["tk"].min()
    keys = raw["gnss"].astype(np.int32) * 256 + raw["sv"]
    order = {g: i for i, g in enumerate(CONST)}
    sats = sorted(np.unique(keys[arr["sky"]]), key=lambda k: (order.get(k // 256, 99), k % 256))
    if not sats:
        return None
    row = {k: i for i, k in enumerate(sats)}
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 2.6 + 0.11 * len(sats)))
        axs = fig.subplots(2, 1, sharex=True, gridspec_kw=dict(height_ratios=[max(1.5, 0.11 * len(sats)), 1.4]))
        end = _minutes(raw["tk"].max(), t0)
        for b, col in ((0, BLUE), (1, ORANGE)):
            s = arr["slip"] & (raw["band"] == b)
            tm = np.sort(_minutes(raw["tk"][s], t0))
            axs[0].scatter(_minutes(raw["tk"][s], t0), [row[k] for k in keys[s]], s=9, color=col, linewidths=0, alpha=0.8, label=f"L{b + 1}")
            axs[1].plot(np.r_[0, tm, end], np.r_[0, np.arange(1, len(tm) + 1), len(tm)], color=col, lw=1.4, drawstyle="steps-post", label=f"L{b + 1}: {len(tm)}")
        axs[0].set_yticks(range(len(sats)))
        axs[0].set_yticklabels([_sat_label(k) for k in sats], fontsize=6)
        axs[0].set_ylim(len(sats) - 0.5, -0.5)
        axs[0].set_title("Cycle slips per satellite (each mark is one loss of carrier lock)")
        axs[0].legend(loc="lower right", bbox_to_anchor=(1, 1), ncol=2, fontsize=8, markerscale=1.5, borderaxespad=0.1)
        axs[1].set_title("Cumulative cycle slips")
        axs[1].set_ylabel("Slips")
        axs[1].set_ylim(0)
        axs[1].set_xlabel("Time into session (min)")
        axs[1].legend(loc="upper left", ncol=2, fontsize=8)
        fig.tight_layout()
        return _save(fig, out, f"{tag}_slips.png", stamp)


def fig_d_sys(ds, out, tag, stamp=""):
    """Receiver CPU load, memory usage and internal temperature (MON-SYS)."""
    sy = getattr(ds, "sys", None)
    if not sy or not len(sy["tk"]):
        return None
    t0 = ds.raw["tk"].min()
    tm = _minutes(sy["tk"], t0)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 4.8))
        axs = fig.subplots(2, 1, sharex=True)
        axs[0].plot(tm, sy["cpu"], color=BLUE, lw=1.3, label="CPU load")
        axs[0].plot(tm, sy["cpu_max"], color=ORANGE, lw=1.0, ls="--", label="CPU peak")
        axs[0].plot(tm, sy["mem"], color=GREEN, lw=1.1, label="Memory")
        axs[0].set_title("Receiver CPU and memory usage (MON-SYS)")
        axs[0].set_ylabel("%")
        axs[0].set_ylim(0, 105)
        _legend(axs[0], 3)
        axs[1].plot(tm, sy["temp"], color=BLUE, lw=1.3)
        axs[1].set_title("Receiver internal temperature")
        axs[1].set_ylabel("°C")
        axs[1].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, f"{tag}_sys.png", stamp)


def data_figures(ds, arr, m, out, tag, stamp=""):
    """Every one-receiver figure, as (path, caption) pairs; figures with no data are left out."""
    figs = [
        (fig_d_sky(ds, arr, out, tag, stamp), "L1 C/N0 along each satellite's track across the sky, and where cycle slips happened."),
        (fig_d_cn0_sats(ds, out, tag, stamp), "Signal strength of every satellite against time, per band. Gaps show loss of lock or a satellite not yet tracked."),
        (fig_d_cn0_dist(ds, arr, out, tag, stamp), "Mean C/N0 against elevation per band, and the spread of L1 C/N0 per constellation."),
        (fig_d_slips(ds, arr, out, tag, stamp), "Cycle slips per satellite against time, and the running total per band."),
        (fig_d_tracking(ds, out, tag, stamp), "Satellites tracked and used, raw signals per epoch, and fix type against time. Red marks are epochs the receiver did not flag as a valid fix."),
        (fig_d_dop(ds, out, tag, stamp), "Dilution of precision against time."),
        (fig_d_position(ds, arr, m, out, tag, stamp), "Position scatter and components about the reference position, actual error against the receiver's reported accuracy, and velocity. Valid fixes only."),
        (fig_d_multipath(ds, arr, out, tag, stamp), "Dual-frequency code multipath (MP1, MP2) against elevation and time."),
        (fig_d_clock(ds, out, tag, stamp), "Receiver clock bias and drift."),
        (fig_d_rf(ds, out, tag, stamp), "RF front-end state per RF block: AGC gain, noise level and jamming indicator."),
        (fig_d_spectrum(ds, out, tag, stamp), "RF spectrum per block over time, and its mean with the min-to-max envelope."),
        (fig_d_sys(ds, out, tag, stamp), "Receiver health (MON-SYS): CPU load, peak CPU, memory usage and internal temperature."),
    ]
    return [(p, c) for p, c in figs if p]


# ---------- difference figures (pair report): footprint minus reference, matched in time ----------
def _binmean(tk, v, t0, bin_ms):
    """Mean of v per time bin: (bin numbers, means). NaN samples are left out."""
    v = np.asarray(v, float)
    ok = ~np.isnan(v)
    u, inv = np.unique(((np.asarray(tk)[ok] - t0) // bin_ms).astype(np.int64), return_inverse=True)
    return u, np.bincount(inv, v[ok]) / np.maximum(np.bincount(inv), 1)


def _paired(ta, va, tb, vb, t0, bin_ms):
    """Two series on common time bins: (minutes, a, b)."""
    ua, ma = _binmean(ta, va, t0, bin_ms)
    ub, mb = _binmean(tb, vb, t0, bin_ms)
    _, i, j = np.intersect1d(ua, ub, return_indices=True)
    return ua[i] * bin_ms / 60000, ma[i], mb[j]


def _t0(fp, rf):
    return int(min(fp.raw["tk"].min(), rf.raw["tk"].min()))


def _cn0_pairs(fp, rf, afp, arf, band, bin_ms=30000):
    """Matched C/N0 bins of the same satellite at both sites: (keys, difference, elevation at the footprint)."""
    kf, cf, _, elf = _bins30(fp, afp["sky"], band, bin_ms)
    kr, cr, _, _ = _bins30(rf, arf["sky"], band, bin_ms)
    k, i, j = np.intersect1d(kf, kr, return_indices=True)
    return k, cf[i] - cr[j], elf[i]


def fig_x_cn0(fp, rf, afp, arf, out, stamp=""):
    """C/N0 difference of matched satellites: its distribution, and how it varies with elevation and time."""
    bin0 = _t0(fp, rf) // 30000 % 10 ** 9
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 7.4))
        gs = fig.add_gridspec(2, 2, hspace=0.38)
        ax_h, ax_e, ax_t = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        edges = np.arange(5, 91, 5)
        mid = edges[:-1] + 2.5
        for b, col in ((0, BLUE), (1, ORANGE)):
            k, d, el = _cn0_pairs(fp, rf, afp, arf, b)
            if len(d) < 20:   # too few matched bins to describe a distribution
                continue
            ax_h.hist(d, bins=np.arange(-15, 15.5, 0.5), histtype="step", lw=1.6, color=col, density=True,
                      label=f"L{b + 1}: median {np.median(d):+.1f} dB, σ {d.std():.1f} dB, {len(d):,} bins")
            idx = np.digitize(el, edges) - 1
            mu = np.array([d[idx == i].mean() if (idx == i).any() else np.nan for i in range(len(mid))])
            sd = np.array([d[idx == i].std() if (idx == i).any() else np.nan for i in range(len(mid))])
            ax_e.fill_between(mid, mu - sd, mu + sd, color=col, alpha=0.15, lw=0)
            ax_e.plot(mid, mu, color=col, lw=2, marker="o", ms=4, label=f"L{b + 1}")
            minute = (k % 10 ** 9 - bin0) // 2
            um = np.unique(minute)
            q = np.array([np.percentile(d[minute == u], (10, 50, 90)) for u in um])
            ax_t.fill_between(um, q[:, 0], q[:, 2], color=col, alpha=0.15, lw=0)
            ax_t.plot(um, q[:, 1], color=col, lw=1.3, label=f"L{b + 1} median (band: 10th to 90th percentile of satellites)")
        for ax in (ax_e, ax_t):
            ax.axhline(0, color=AXIS, lw=0.8)
        ax_h.axvline(0, color=AXIS, lw=0.8)
        ax_h.set_title("Distribution of the C/N0 difference")
        ax_h.set_xlabel("Footprint minus reference (dB), same satellite, same 30 s")
        ax_h.set_ylabel("Fraction of bins")
        _legend(ax_h, 1, "upper left")
        ax_e.set_title("C/N0 difference against elevation (mean ± 1σ)")
        ax_e.set_xlabel("Elevation (deg)")
        ax_e.set_ylabel("Difference (dB)")
        ax_e.set_xlim(5, 90)
        _legend(ax_e, 2)
        ax_t.set_title("C/N0 difference against time, per minute across all matched satellites")
        ax_t.set_xlabel("Time into session (min)")
        ax_t.set_ylabel("Difference (dB)")
        _legend(ax_t, 1)
        return _save(fig, out, "delta_cn0.png", stamp)


def fig_x_cn0_sats(fp, rf, afp, arf, out, stamp=""):
    """L1 and L2 C/N0 difference per satellite against time."""
    bin_ms = 60000
    t0_bin = _t0(fp, rf) // bin_ms % 10 ** 9
    order = {g: i for i, g in enumerate(CONST)}
    panels = []
    for b in (0, 1):
        k, d, _ = _cn0_pairs(fp, rf, afp, arf, b, bin_ms)
        if len(k):
            panels.append((b, k, d))
    if not panels:
        return None
    sats = sorted(np.unique(np.concatenate([k // 10 ** 9 for _, k, _ in panels])), key=lambda x: (order.get(x // 256, 99), x % 256))
    row = {x: i for i, x in enumerate(sats)}
    ncols = max(int((k % 10 ** 9 - t0_bin).max()) for _, k, _ in panels) + 1
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 1.4 + 0.12 * len(sats) * len(panels)))
        axs = fig.subplots(len(panels), 1, sharex=True, squeeze=False)[:, 0]
        for ax, (b, k, d) in zip(axs, panels):
            sat, col = k // 10 ** 9, k % 10 ** 9 - t0_bin
            grid = np.full((len(sats), ncols), np.nan)
            grid[[row[x] for x in sat], col] = d
            im = ax.imshow(grid, aspect="auto", interpolation="nearest", cmap=DIV, vmin=-6, vmax=6, extent=(0, ncols, len(sats) - 0.5, -0.5))
            ax.set_yticks(range(len(sats)))
            ax.set_yticklabels([_sat_label(x) for x in sats], fontsize=6)
            ax.grid(False)
            ax.set_title(f"L{b + 1} C/N0, footprint minus reference, per satellite (1 min means; blank = not tracked at both sites)")
        axs[-1].set_xlabel("Time into session (min)")
        fig.colorbar(im, ax=axs, fraction=0.025, pad=0.01, label="Difference (dB)")
        return _save(fig, out, "delta_cn0_sats.png", stamp)


def _shade_az(ax, turbine):
    if turbine is None:
        return
    half = turbine.rotor_ang / max(np.cos(np.radians(turbine.hub_el)), 0.15)
    lo, hi = (turbine.bearing - half) % 360, (turbine.bearing + half) % 360
    if lo < hi:
        ax.axvspan(lo, hi, color=GRID, alpha=0.6, lw=0)
    else:
        ax.axvspan(lo, 360, color=GRID, alpha=0.6, lw=0)
        ax.axvspan(0, hi, color=GRID, alpha=0.6, lw=0)
    ax.axvline(turbine.bearing, color=INK, lw=0.8, ls=":")


def fig_x_azimuth(fp, rf, afp, arf, turbine, out, stamp=""):
    """Matched C/N0 difference, tracking availability and cycle slips binned by azimuth."""
    edges = np.arange(0, 361, 10)
    mid = edges[:-1] + 5.0
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 7.6))
        axs = fig.subplots(3, 1, sharex=True)
        for b, col in ((0, BLUE), (1, ORANGE)):
            kf, cf, azf, _ = _bins30(fp, afp["sky"], b, 10000)
            kr, cr, _, _ = _bins30(rf, arf["sky"], b, 10000)
            _, i, j = np.intersect1d(kf, kr, return_indices=True)
            if len(i):
                d = cf[i] - cr[j]
                idx = np.digitize(azf[i] % 360, edges) - 1
                mu = np.array([d[idx == m].mean() if (idx == m).any() else np.nan for m in range(len(mid))])
                sd = np.array([d[idx == m].std() if (idx == m).any() else np.nan for m in range(len(mid))])
                axs[0].fill_between(mid, mu - sd, mu + sd, color=col, alpha=0.14, lw=0)
                axs[0].plot(mid, mu, color=col, lw=1.8, marker="o", ms=3, label=f"L{b + 1}")
            # tracking availability vs. reference by azimuth (1 s bins)
            sel_r = arf["sky"] & (rf.raw["band"] == b) & ~np.isnan(rf.raw["az"])
            sel_f = afp["sky"] & (fp.raw["band"] == b)
            if sel_r.any():
                kr1 = (rf.raw["gnss"][sel_r].astype(np.int64) * 256 + rf.raw["sv"][sel_r]) * 10 ** 9 + (rf.raw["tk"][sel_r] // 1000 % 10 ** 9)
                ukr, ur_idx = np.unique(kr1, return_index=True)
                az_r = rf.raw["az"][sel_r][ur_idx] % 360
                kf1 = (fp.raw["gnss"][sel_f].astype(np.int64) * 256 + fp.raw["sv"][sel_f]) * 10 ** 9 + (fp.raw["tk"][sel_f] // 1000 % 10 ** 9) if sel_f.any() else np.zeros(0, np.int64)
                hit = np.isin(ukr, np.unique(kf1)).astype(float)
                idx = np.digitize(az_r, edges) - 1
                av = np.array([100 * hit[idx == m].mean() if (idx == m).sum() >= 5 else np.nan for m in range(len(mid))])
                axs[1].plot(mid, av, color=col, lw=1.8, marker="o", ms=3, label=f"L{b + 1}")
        for lab, col, ds, arr, off in (("Reference", GREY, rf, arf, -2.0), ("Footprint", BLUE, fp, afp, 2.0)):
            s = arr["slip"] & ~np.isnan(ds.raw["az"])
            cnt, _ = np.histogram(ds.raw["az"][s] % 360, bins=edges)
            axs[2].bar(mid + off, cnt, width=3.8, color=col, label=lab)
        for ax in axs:
            _shade_az(ax, turbine)
        axs[0].axhline(0, color=AXIS, lw=0.8)
        axs[0].set_title("Matched C/N0 difference against azimuth (10° bins, mean ± 1σ)")
        axs[0].set_ylabel("Difference (dB)")
        _legend(axs[0], 2)
        axs[1].set_title("Tracking availability at footprint relative to reference (1 s bins)")
        axs[1].set_ylabel("% tracked")
        axs[1].set_ylim(0, 108)
        axs[1].legend(loc="lower left", ncol=2, fontsize=8)
        axs[2].set_title("Cycle slips by azimuth (both bands)")
        axs[2].set_ylabel("Slips")
        axs[2].set_xlabel("Azimuth (deg from north)")
        axs[2].set_xlim(0, 360)
        axs[2].set_xticks(np.arange(0, 361, 45))
        _legend(axs[2], 2)
        fig.tight_layout()
        return _save(fig, out, "delta_azimuth.png", stamp)


def fig_x_multipath(fp, rf, afp, arf, turbine, out, stamp=""):
    """Code multipath RMS (MP1, MP2) at both sites against elevation, azimuth and time."""
    mpf, mpr = afp["mp"], arf["mp"]
    if not len(mpf["tk"]) and not len(mpr["tk"]):
        return None
    t0 = _t0(fp, rf)
    el_edges = np.arange(5, 91, 5)
    el_mid = el_edges[:-1] + 2.5
    az_edges = np.arange(0, 361, 15)
    az_mid = az_edges[:-1] + 7.5
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 7.2))
        gs = fig.add_gridspec(2, 2, hspace=0.38)
        ax_el, ax_az, ax_t = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        for (lab, col), mp in zip(PAIR, (mpr, mpf)):
            if not len(mp["tk"]):
                continue
            for key, ls in (("mp1", "-"), ("mp2", (0, (4, 2)))):
                idx = np.digitize(mp["el"], el_edges) - 1
                rms = np.array([np.sqrt(np.mean(mp[key][idx == m] ** 2)) if (idx == m).sum() >= 10 else np.nan for m in range(len(el_mid))])
                ax_el.plot(el_mid, rms, color=col, lw=1.6, ls=ls, label=f"{lab} {key.upper()}")
                idx_a = np.digitize(mp["az"] % 360, az_edges) - 1
                rms_a = np.array([np.sqrt(np.mean(mp[key][idx_a == m] ** 2)) if (idx_a == m).sum() >= 10 else np.nan for m in range(len(az_mid))])
                ax_az.plot(az_mid, rms_a, color=col, lw=1.6, ls=ls, label=f"{lab} {key.upper()}")
            tm, sq = _binmean(mp["tk"], mp["mp1"] ** 2, t0, 60000)
            ax_t.plot(tm, np.sqrt(sq), color=col, lw=1.4, label=f"{lab} MP1")
        if turbine is not None:
            ax_el.axvspan(max(5, turbine.hub_el - turbine.rotor_ang), min(90, turbine.hub_el + turbine.rotor_ang), color=GRID, alpha=0.5, lw=0)
            _shade_az(ax_az, turbine)
        ax_el.set_title("Code multipath RMS against elevation")
        ax_el.set_xlabel("Elevation (deg)")
        ax_el.set_ylabel("RMS (m)")
        ax_el.set_xlim(5, 90)
        _legend(ax_el, 2)
        ax_az.set_title("Code multipath RMS against azimuth (15° bins)")
        ax_az.set_xlabel("Azimuth (deg)")
        ax_az.set_ylabel("RMS (m)")
        ax_az.set_xlim(0, 360)
        ax_az.set_xticks(np.arange(0, 361, 90))
        _legend(ax_az, 2)
        ax_t.set_title("MP1 RMS against time (1 min bins)")
        ax_t.set_xlabel("Time into session (min)")
        ax_t.set_ylabel("RMS (m)")
        _legend(ax_t, 2)
        return _save(fig, out, "delta_multipath.png", stamp)


def fig_x_signals(fp, rf, afp, arf, out, stamp=""):
    """NAV-SIG pseudorange residuals & solution usage, and RXM-RAWX pseudorange stdev."""
    has_sig = hasattr(fp, "sig") and hasattr(rf, "sig") and (len(fp.sig["tk"]) or len(rf.sig["tk"]))
    has_std = "prstd" in fp.raw and "prstd" in rf.raw
    if not (has_sig or has_std):
        return None
    t0 = _t0(fp, rf)
    edges = np.arange(5, 91, 5)
    mid = edges[:-1] + 2.5
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 7.2))
        gs = fig.add_gridspec(2, 2, hspace=0.38)
        ax_res, ax_std, ax_use = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])
        for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
            if has_sig and len(ds.sig["tk"]):
                sg = ds.sig
                for b, ls in ((0, "-"), (1, (0, (4, 2)))):
                    sel = (sg["band"] == b) & sg["pr_used"] & ~np.isnan(sg["el"])
                    idx = np.digitize(sg["el"][sel], edges) - 1
                    rms = np.array([np.sqrt(np.mean(sg["prres"][sel][idx == m] ** 2)) if (idx == m).sum() >= 5 else np.nan for m in range(len(mid))])
                    ax_res.plot(mid, rms, color=col, lw=1.6, ls=ls, label=f"{lab} L{b + 1}")
                sel_all = (sg["band"] >= 0) & ~(sg["el"] < 5.0)
                if sel_all.any():
                    tm, pct = _binmean(sg["tk"][sel_all], 100.0 * sg["pr_used"][sel_all], t0, 30000)
                    ax_use.plot(tm * 0.5, pct, color=col, lw=1.3, label=lab)
            if has_std:
                sel = arr["sky"] & (ds.raw["band"] == 0) & ~np.isnan(ds.raw["el"])
                idx = np.digitize(ds.raw["el"][sel], edges) - 1
                mu = np.array([ds.raw["prstd"][sel][idx == m].mean() if (idx == m).sum() >= 10 else np.nan for m in range(len(mid))])
                ax_std.plot(mid, mu, color=col, lw=1.8, marker="o", ms=3, label=lab)
        ax_res.set_title("Pseudorange residual RMS (NAV-SIG, used signals)")
        ax_res.set_xlabel("Elevation (deg)")
        ax_res.set_ylabel("RMS (m)")
        ax_res.set_xlim(5, 90)
        _legend(ax_res, 2)
        ax_std.set_title("Reported L1 pseudorange stdev (RXM-RAWX)")
        ax_std.set_xlabel("Elevation (deg)")
        ax_std.set_ylabel("Mean prStdev (m)")
        ax_std.set_xlim(5, 90)
        _legend(ax_std, 2)
        ax_use.set_title("Tracked signals used in navigation solution (NAV-SIG, 30 s means)")
        ax_use.set_xlabel("Time into session (min)")
        ax_use.set_ylabel("% used")
        ax_use.set_ylim(0, 108)
        ax_use.legend(loc="lower left", ncol=2, fontsize=8)
        return _save(fig, out, "delta_signals.png", stamp)


def fig_x_tracking(fp, rf, out, stamp=""):
    """Signals tracked, satellites used and PDOP at both sites, and their differences."""
    t0 = _t0(fp, rf)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 8.6))
        axs = fig.subplots(4, 1, sharex=True)
        for b, ls in ((0, "-"), (1, (0, (4, 2)))):
            per = []
            for ds in (fp, rf):
                ep, n = np.unique(ds.raw["tk"][ds.raw["band"] == b], return_counts=True)
                per += [ep, n]
            tm, a, c = _paired(*per, t0, 10000)
            for y, col, lab in ((c, GREY, "Reference"), (a, BLUE, "Footprint")):
                axs[0].plot(tm, y, color=col, lw=1.1, ls=ls, label=f"{lab} L{b + 1}")
            axs[1].plot(tm, a - c, color=BLUE if b == 0 else ORANGE, lw=1.1, label=f"L{b + 1}")
        axs[0].set_title("Signals with raw measurements per epoch (10 s means)")
        axs[0].set_ylabel("Signals")
        _legend(axs[0], 4)
        axs[1].set_title("Signals per epoch, footprint minus reference")
        axs[1].set_ylabel("Signals")
        _legend(axs[1], 2)
        tm, a, c = _paired(fp.pvt["tk"], fp.pvt["numsv"], rf.pvt["tk"], rf.pvt["numsv"], t0, 10000)
        axs[2].plot(tm, a - c, color=INK, lw=1.1)
        axs[2].set_title("Satellites used in the fix, footprint minus reference")
        axs[2].set_ylabel("Satellites")
        pf, pr = (np.where(ds.pvt["pdop"] >= 99, np.nan, ds.pvt["pdop"].astype(float)) for ds in (fp, rf))
        tm, a, c = _paired(fp.pvt["tk"], pf, rf.pvt["tk"], pr, t0, 10000)
        axs[3].plot(tm, a - c, color=INK, lw=1.1)
        if len(a):
            lim = max(0.2, float(np.percentile(np.abs(a - c), 99.5)) * 1.3)
            axs[3].set_ylim(-lim, lim)
        axs[3].set_title("PDOP, footprint minus reference (epochs with a solution at both sites)")
        axs[3].set_ylabel("PDOP")
        axs[3].set_xlabel("Time into session (min)")
        for ax in axs[1:]:
            ax.axhline(0, color=AXIS, lw=0.8)
        fig.tight_layout()
        return _save(fig, out, "delta_tracking.png", stamp)


def fig_x_slips(fp, rf, afp, arf, out, stamp=""):
    """Cycle slips against time at both sites: running total per band, and slips per minute."""
    t0 = _t0(fp, rf)
    end = max(_minutes(ds.raw["tk"].max(), t0) for ds in (fp, rf))
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 5.6))
        axs = fig.subplots(2, 1, sharex=True)
        for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
            for b, ls in ((0, "-"), (1, (0, (4, 2)))):
                tm = np.sort(_minutes(ds.raw["tk"][arr["slip"] & (ds.raw["band"] == b)], t0))
                axs[0].plot(np.r_[0, tm, end], np.r_[0, np.arange(1, len(tm) + 1), len(tm)], color=col, lw=1.4, ls=ls, drawstyle="steps-post",
                            label=f"{lab} L{b + 1}: {len(tm)}")
            tm = _minutes(ds.raw["tk"][arr["slip"]], t0)
            n = np.bincount(tm.astype(int), minlength=int(end) + 1) if len(tm) else np.zeros(int(end) + 1)
            axs[1].plot(np.arange(len(n)), n, color=col, lw=1.2, drawstyle="steps-post", label=lab)
        axs[0].set_title("Cumulative cycle slips")
        axs[0].set_ylabel("Slips")
        axs[0].legend(loc="upper left", ncol=2, fontsize=8)
        axs[1].set_title("Cycle slips per minute, both bands")
        axs[1].set_ylabel("Slips per minute")
        axs[1].set_xlabel("Time into session (min)")
        _legend(axs[1], 2)
        fig.tight_layout()
        return _save(fig, out, "delta_slips.png", stamp)


def fig_x_position(fp, rf, afp, arf, out, stamp=""):
    """Position of the footprint antenna relative to the reference antenna, each about its own reference position."""
    t0 = _t0(fp, rf)
    comp = []
    for i in range(3):
        tm, a, c = _paired(fp.pvt["tk"][afp["good"]], afp["enu"][i][afp["good"]], rf.pvt["tk"][arf["good"]], arf["enu"][i][arf["good"]], t0, 1000)
        comp.append(a - c)
    if not len(tm):
        return None
    de, dn, du = comp
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 8))
        gs = fig.add_gridspec(2, 2, width_ratios=[1, 1.5], hspace=0.38, wspace=0.42)
        ax = fig.add_subplot(gs[0, 0])
        lim = max(1.0, float(np.ceil(np.percentile(np.abs(np.r_[de, dn]), 99.5))))
        sc = ax.scatter(de, dn, c=tm, cmap=SEQ, s=3, linewidths=0)
        ax.set_aspect("equal")
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("East difference (m)")
        ax.set_ylabel("North difference (m)")
        ax.set_title(f"Horizontal difference, RMS {np.sqrt(np.mean(de ** 2 + dn ** 2)):.2f} m")
        fig.colorbar(sc, ax=ax, fraction=0.046, label="Time (min)")
        ax = fig.add_subplot(gs[0, 1])
        for v, col, lab in ((de, BLUE, "East"), (dn, GREEN, "North"), (du, ORANGE, "Up")):
            ax.plot(tm, v, color=col, lw=0.9, label=f"{lab} (σ {v.std():.2f} m)")
        ax.set_ylim(-2 * lim, 2 * lim)
        ax.set_title("Footprint minus reference position error (1 s means)")
        ax.set_ylabel("m")
        _legend(ax, 3)
        ax = fig.add_subplot(gs[1, 0])
        h_lim = lim
        for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
            g = arr["good"]
            h = np.sort(np.hypot(arr["enu"][0], arr["enu"][1])[g])
            v = np.sort(np.abs(arr["enu"][2])[g])
            if len(h):
                h_lim = max(h_lim, float(np.percentile(h, 99.5)), float(np.percentile(v, 99.5)))
                ax.plot(h, np.linspace(0, 100, len(h)), color=col, lw=1.6, label=f"{lab} horiz.")
                ax.plot(v, np.linspace(0, 100, len(v)), color=col, lw=1.2, ls=(0, (4, 2)), label=f"{lab} vert.")
        ax.set_xlim(0, 1.15 * h_lim)
        ax.set_title("Horizontal & vertical error, cumulative distribution")
        ax.set_xlabel("Position error (m)")
        ax.set_ylabel("% of valid fixes")
        ax.legend(loc="lower right", ncol=2, fontsize=8)
        ax = fig.add_subplot(gs[1, 1])
        for (lab, col), ds, arr in zip(PAIR, (rf, fp), (arf, afp)):
            g = arr["good"]
            tb, ha = _binmean(ds.pvt["tk"][g], ds.pvt["hacc"][g], t0, 10000)
            _, va = _binmean(ds.pvt["tk"][g], ds.pvt["vacc"][g], t0, 10000)
            ax.plot(tb / 6, ha, color=col, lw=1.2, label=f"{lab} hAcc")
            ax.plot(tb / 6, va, color=col, lw=1.2, ls=(0, (4, 2)), label=f"{lab} vAcc")
        ax.set_ylim(0)
        ax.set_title("Accuracy reported by each receiver")
        ax.set_ylabel("m")
        ax.set_xlabel("Time into session (min)")
        _legend(ax, 2)
        return _save(fig, out, "delta_position.png", stamp)


def fig_x_rf(fp, rf, out, stamp=""):
    """RF front-end state at both sites against time, one column per RF block."""
    blocks = sorted(set(fp.rf["block"].astype(int)) & set(rf.rf["block"].astype(int)))
    if not blocks:
        return None
    t0 = _t0(fp, rf)
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 6.5))
        axs = fig.subplots(3, len(blocks), sharex=True, sharey="row", squeeze=False)
        for j, b in enumerate(blocks):
            for (lab, col), ds in zip(PAIR, (rf, fp)):
                sel = ds.rf["block"] == b
                tm = _minutes(ds.rf["tk"][sel], t0)
                axs[0, j].plot(tm, 100 * ds.rf["agc"][sel] / 8191, color=col, lw=1.1, label=lab)
                axs[1, j].plot(tm, ds.rf["noise"][sel], color=col, lw=1.1)
                axs[2, j].plot(tm, ds.rf["jam"][sel], color=col, lw=1.1)
            axs[0, j].set_title(f"RF block {b + 1}: AGC gain")
            axs[1, j].set_title("Noise level")
            axs[2, j].set_title("CW jamming indicator (0 none, 255 strong)")
            axs[2, j].set_xlabel("Time into session (min)")
        axs[0, 0].set_ylabel("% of range")
        axs[1, 0].set_ylabel("noisePerMS")
        axs[2, 0].set_ylabel("jamInd")
        _legend(axs[0, -1], 2)
        fig.tight_layout()
        return _save(fig, out, "delta_rf.png", stamp)
