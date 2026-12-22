"""Draw a compact summary from the logged transfer run."""

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter


def save_summary(path, selection, metrics, before, after, goal):
    figure = Figure(
        figsize=(11.7, 3.65), dpi=150, facecolor="white", layout="constrained"
    )
    FigureCanvasAgg(figure)
    filtered, rollout, replay = figure.subplots(1, 3)
    navy, green, grey, amber = "#183248", "#067d70", "#8597a7", "#b46829"

    for axis in (filtered, rollout, replay):
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["bottom", "left"]].set_color("#c2ced6")
        axis.tick_params(colors=navy, labelsize=8)
        axis.grid(color="#e5ebef", linewidth=0.8)
        axis.set_axisbelow(True)

    for keep, label, color in ((False, "Discarded", grey), (True, "Accepted", green)):
        mask = selection.accepted == keep
        filtered.scatter(
            selection.uncertainty[mask].tolist(),
            selection.returns[mask].tolist(),
            s=30,
            color=color,
            alpha=0.88,
            label=label,
            zorder=3,
        )
    filtered.axvline(selection.max_uncertainty, color=navy, ls=":", lw=1)
    filtered.axhline(selection.min_return, color=navy, ls=":", lw=1)
    filtered.set_title("Filter source rollouts", loc="left", color=navy, fontsize=12)
    filtered.set_xlabel("Mean model disagreement", color=navy)
    filtered.set_ylabel("Discounted source return", color=navy)
    filtered.legend(frameon=False, fontsize=8)

    for result, label, color, style in (
        (before, "Before online updates", amber, "--"),
        (after, "After online updates", green, "-"),
    ):
        x, y = result.path.T.tolist()
        rollout.plot(x, y, color=color, linestyle=style, linewidth=2.2, label=label)
        rollout.scatter(x[-1], y[-1], color=color, s=20, zorder=4)
    rollout.scatter(
        *before.path[0].tolist(),
        s=42,
        facecolor="white",
        edgecolor=navy,
        label="Start",
        zorder=5,
    )
    rollout.scatter(
        *goal.tolist(), s=125, marker="*", color=navy, label="Target", zorder=6
    )
    rollout.set_aspect("equal", adjustable="datalim")
    rollout.set_title("Follow the target policy", loc="left", color=navy, fontsize=12)
    rollout.set_xlabel("Position x", color=navy)
    rollout.set_ylabel("Position y", color=navy)
    rollout.legend(frameon=False, fontsize=8, loc="upper left")

    steps = [row["target_steps"] for row in metrics if row["target_steps"] > 0]
    fractions = [row["prior_fraction"] for row in metrics if row["target_steps"] > 0]
    replay.plot(steps, fractions, "-o", markersize=3, color=green, linewidth=2.0)
    replay.set_ylim(0, 1)
    replay.set_xlim(0, max(steps))
    replay.yaxis.set_major_formatter(PercentFormatter(1.0))
    replay.set_title("Adapt the replay mix", loc="left", color=navy, fontsize=12)
    replay.set_xlabel("Observed target transitions", color=navy)
    replay.set_ylabel("Prior samples in batch", color=navy)

    figure.savefig(path, bbox_inches="tight", pad_inches=0.13)
