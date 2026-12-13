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


def _save(fig, out, name, stamp):
    if stamp:
        fig.text(0.995, 0.995, stamp, ha="right", va="top", fontsize=8, color=GREY)
    path = os.path.join(out, name)
    fig.savefig(path, dpi=170, bbox_inches="tight")
    return path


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
                   linewidths=0.6, alpha=0.75, zorder=5, label="blade-rate modulation")
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.2), fontsize=8, handletextpad=0.2)


def _bins30(ds, sky):
    """30 s mean L1 C/N0 per satellite: {(sat key, bin): (cno, az, el)} as aligned arrays."""
    raw = ds.raw
    sel = sky & (raw["band"] == 0) & ~np.isnan(raw["el"])
    key = (raw["gnss"][sel].astype(np.int64) * 256 + raw["sv"][sel]) * 10 ** 9 + raw["tk"][sel] // 30000 % 10 ** 9
    uk, inv = np.unique(key, return_inverse=True)
    n = np.bincount(inv)
    mean = lambda v: np.bincount(inv, v) / n
    az = np.degrees(np.arctan2(mean(np.sin(np.radians(raw["az"][sel]))), mean(np.cos(np.radians(raw["az"][sel])))))
    return uk, mean(raw["cno"][sel]), az, mean(raw["el"][sel])


def fig_sky_cn0(fp, rf, afp, arf, turbine, out, stamp="", segs=None):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(13, 4.9))
        axs = fig.subplots(1, 3, subplot_kw=dict(projection="polar"), gridspec_kw=dict(wspace=0.35))
        kf, cf, azf, elf = _bins30(fp, afp["sky"])
        kr, cr, azr, elr = _bins30(rf, arf["sky"])
        for ax, c, az, el, ttl in ((axs[0], cf, azf, elf, "Footprint: L1 C/N0"), (axs[1], cr, azr, elr, "Reference: L1 C/N0")):
            _polar(ax, ttl)
            sc = ax.scatter(np.radians(az), 90 - el, c=c, cmap=SEQ, vmin=34, vmax=48, s=5, linewidths=0)
        _turbine(axs[0], turbine)
        fig.colorbar(sc, ax=axs[:2], orientation="horizontal", fraction=0.045, pad=0.1, label="C/N0, 30 s mean (dB-Hz)")
        _, a, b = np.intersect1d(kf, kr, return_indices=True)
        _polar(axs[2], "Footprint minus reference")
        sd = axs[2].scatter(np.radians(azf[a]), 90 - elf[a], c=cf[a] - cr[b], cmap=DIV, vmin=-4, vmax=4, s=5, linewidths=0)
        _turbine(axs[2], turbine, False)
        _mark_hits(axs[2], segs)
        fig.colorbar(sd, ax=axs[2], orientation="horizontal", fraction=0.045, pad=0.16 if segs and any(g["hit"] for g in segs) else 0.1, label="C/N0 difference (dB)")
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
        axs[0].legend(loc="upper left")
        return _save(fig, out, "fig2_cn0_elevation.png", stamp)


def fig_blade(blade, out, stamp=""):
    if blade is None:
        return None
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(11, 3.8))
        axs = fig.subplots(1, 2)
        w = blade["win"]
        t = blade["t"][w]
        if len(t):
            r = (blade["rt"] >= t[0]) & (blade["rt"] <= t[-1])
            axs[0].plot((blade["rt"][r] - t[0]) / 1000, blade["rf"][r], color=GREY, lw=1.5, label="Reference")
            axs[0].plot((t - t[0]) / 1000, blade["fp"][w], color=BLUE, lw=1.8, label="Footprint")
        axs[0].set_title(f"{blade['sat']} L1 C/N0 during detected modulation (30 s)")
        axs[0].set_xlabel("Time (s)")
        axs[0].set_ylabel("C/N0 (dB-Hz)")
        axs[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
        if "p_rf" in blade:
            axs[1].semilogy(blade["f_rf"][1:], blade["p_rf"][1:], color=GREY, lw=1.5)
        if "p_fp" in blade:
            axs[1].semilogy(blade["f"][1:], blade["p_fp"][1:], color=BLUE, lw=1.5)
        fb, src = (blade["fbp_log"][0], "field log") if blade.get("fbp_log") else (blade.get("fbp_data"), "from data")
        if fb:
            for h in (1, 2, 3):
                if h * fb < blade["fs"] / 2:
                    axs[1].axvline(h * fb, color=INK, lw=0.8, ls=(0, (3, 3)))
                    axs[1].text(h * fb + 0.02, 0.92, f"blade-pass\n{fb:.2f} Hz ({src})" if h == 1 else f"{h}x",
                                transform=axs[1].get_xaxis_transform(), fontsize=8, va="top", color=INK)
        axs[1].set_title(f"{blade['sat']} L1 C/N0 spectrum")
        axs[1].set_xlabel("Frequency (Hz)")
        axs[1].set_ylabel("PSD (dB²/Hz)")
        axs[1].set_xlim(0, blade["fs"] / 2)
        return _save(fig, out, "fig3_blade_modulation.png", stamp)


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
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 7.4))
        gs = fig.add_gridspec(2, 2, height_ratios=[1.5, 1], hspace=0.35)
        lim = 3.0
        for arr in (afp, arf):
            e, n, _ = arr["enu"]
            if arr["good"].any():
                lim = max(lim, float(np.ceil(np.percentile(np.abs(np.r_[e[arr["good"]], n[arr["good"]]]), 99.5))))
        t0 = min(fp.pvt["tk"].min(), rf.pvt["tk"].min())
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
        ax_t.set_ylim(0)
        ax_t.set_title("Horizontal error against time")
        ax_t.legend(loc="upper right", ncol=2)
        return _save(fig, out, "fig5_position.png", stamp)


def fig_sats_pdop(fp, rf, out, stamp=""):
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 5))
        axs = fig.subplots(2, 1, sharex=True)
        t0 = min(fp.pvt["tk"].min(), rf.pvt["tk"].min())
        for (lab, col), ds in zip(PAIR, (rf, fp)):
            step = max(1, int(len(ds.pvt["tk"]) // 3000))
            tm = (ds.pvt["tk"][::step] - t0) / 60000
            axs[0].plot(tm, ds.pvt["numsv"][::step], color=col, lw=1.5, label=lab, drawstyle="steps-post")
            axs[1].plot(tm, ds.pvt["pdop"][::step], color=col, lw=1.5, label=lab)
        axs[0].set_title("Satellites used")
        axs[0].set_ylabel("Count")
        axs[0].legend(loc="lower right", ncol=2)
        axs[1].set_title("PDOP")
        axs[1].set_ylabel("PDOP")
        axs[1].set_xlabel("Time into session (min)")
        fig.tight_layout()
        return _save(fig, out, "fig6_sats_pdop.png", stamp)


def fig_spectrum(fp, rf, out, stamp=""):
    blocks = sorted(set(fp.span) & set(rf.span))
    if not blocks:
        return None
    with matplotlib.rc_context(RC):
        fig = Figure(figsize=(10, 3.4))
        axs = np.atleast_1d(fig.subplots(1, len(blocks), sharey=True))
        for ax, b in zip(axs, blocks):
            for (lab, col), ds in zip(PAIR, (rf, fp)):
                s = ds.span[b]
                f = (s["center"] + np.linspace(-0.5, 0.5, 256) * s["span"]) / 1e6
                ax.plot(f, s["spectrum"], color=col, lw=1.3, label=lab)
            ax.set_title(f"RF block {b + 1}: centre {fp.span[b]['center'] / 1e6:.1f} MHz")
            ax.set_xlabel("Frequency (MHz)")
        axs[0].set_ylabel("Power (dB, relative)")
        axs[0].legend(loc="lower center", ncol=2)
        return _save(fig, out, "fig7_rf_spectrum.png", stamp)
