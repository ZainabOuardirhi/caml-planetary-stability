import numpy as np
import matplotlib.pyplot as plt


def plot_cumulative(curve, output=None):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.plot(
        curve["time_years"],
        curve["dl_fraction"],
        drawstyle="steps-post",
        linewidth=2.2,
        label="Transformer",
    )
    ax.plot(
        curve["time_years"],
        curve["megno_fraction"],
        drawstyle="steps-post",
        linewidth=2.2,
        label="MEGNO",
    )

    ax.set_xlim(12_800, 100_000)
    ax.set_ylim(0, 1)

    ticks = np.unique(
        np.concatenate(
            [
                np.array([12_800]),
                np.arange(20_000, 100_001, 10_000),
            ]
        )
    )
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{int(x):,}" for x in ticks])

    ax.set_xlabel("Time [years]")
    ax.set_ylabel("Fraction of true unstable systems detected")
    ax.set_title("Cumulative instability detection")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output is not None:
        fig.savefig(output, dpi=300, bbox_inches="tight")

    return fig, ax


def plot_lead_histogram(frame, output=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    lead = frame["lead_time"].dropna()
    ax.hist(lead, bins=50)
    ax.axvline(0, linestyle="--", linewidth=1.5, label="Same detection time")
    median = lead.median()
    ax.axvline(median, linewidth=1.5, label=f"Median = {median:.0f} years")
    ax.set_xlabel(r"Lead time $t_{MEGNO} - t_{DL}$ [years]")
    ax.set_ylabel("Number of systems")
    ax.set_title("Transformer vs MEGNO prediction lead time")
    ax.legend()
    fig.tight_layout()
    if output is not None:
        fig.savefig(output, dpi=300, bbox_inches="tight")
    return fig, ax


def plot_timing_hexbin(frame, dl_col="t_dl_time", megno_col="t_megno_time", output=None):
    fig, ax = plt.subplots(figsize=(7, 6))
    hb = ax.hexbin(
        frame[dl_col],
        frame[megno_col],
        gridsize=40,
        mincnt=1,
        bins="log",
    )
    maximum = max(frame[dl_col].max(), frame[megno_col].max())
    ax.plot([0, maximum], [0, maximum], "--", linewidth=1.5, label="Same time")
    ax.set_xlabel(r"$t_{DL}$ [years]")
    ax.set_ylabel(r"$t_{MEGNO}$ [years]")
    ax.set_title("DL prediction time vs MEGNO threshold crossing")
    fig.colorbar(hb, ax=ax, label="Log number of systems")
    ax.legend()
    fig.tight_layout()
    if output is not None:
        fig.savefig(output, dpi=300, bbox_inches="tight")
    return fig, ax
