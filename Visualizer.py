"""Plot comparable spacecraft trajectories and solver metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse


def plot_results(problem, results, comparisons, safety_margin, output_dir="results"):
    """Save two figures: trajectory overlay and solver metric comparisons."""
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=True)

    # -------------------- FIGURE 1: TRAJECTORIES --------------------
    fig, ax = plt.subplots(figsize=(9, 6))

    # Draw the physical obstacles and the enlarged keep-out boundaries.
    for i, obstacle in enumerate(problem.obstacles):
        original_axes = obstacle.axes - safety_margin

        physical = Ellipse(
            xy=obstacle.center,
            width=2 * original_axes[0],
            height=2 * original_axes[1],
            color="red",
            alpha=0.25,
            label="Physical obstacle" if i == 0 else None,
        )
        ax.add_patch(physical)

        keep_out = Ellipse(
            xy=obstacle.center,
            width=2 * obstacle.axes[0],
            height=2 * obstacle.axes[1],
            facecolor="none",
            edgecolor="red",
            linewidth=1.5,
            linestyle="--",
            label="Expanded keep-out" if i == 0 else None,
        )
        ax.add_patch(keep_out)

    # Overlay every method on exactly the same x/y axes.
    for name, result in results.items():
        ax.plot(result.X[:, 0], result.X[:, 1], "-o", markersize=2.5, label=name)

    ax.scatter(*problem.x0[:2], marker="o", s=80, color="green", zorder=5, label="Start")
    ax.scatter(*problem.goal[:2], marker="*", s=120, color="black", zorder=5, label="Goal")
    ax.set(xlabel="X position (m)", ylabel="Y position (m)", title="Spacecraft trajectories: same problem")
    ax.axis("equal")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(folder / "trajectories.png", dpi=180)

    # -------------------- FIGURE 2: METRIC COMPARISON --------------------
    # Common J = total delta-v; internal solver penalty costs are not comparable.
    panels = [
        ("total_delta_v", "Objective J: total Δv (m/s)"),
        ("runtime_s", "Compute time (s)"),
        ("fuel_burns", "Number of fuel burns"),
        ("iterations", "Solver iterations"),
        ("position_error", "Terminal position error (m)"),
        ("velocity_error", "Terminal velocity error (m/s)"),
        ("obstacle_violation", "Maximum obstacle violation"),
        ("path_length", "Path length (m)"),
    ]

    names = list(comparisons)
    fig2, axes = plt.subplots(2, 4, figsize=(15, 7.5))

    for ax, (key, title) in zip(axes.flat, panels):
        values = [comparisons[name][key] for name in names]
        ax.bar(names, values)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.25)
        ax.tick_params(axis="x", rotation=15)

        # Show the limits used to decide if terminal constraints are satisfied.
        if key == "position_error":
            ax.axhline(problem.epsilon_p, linestyle="--", color="red", linewidth=1)
        elif key == "velocity_error":
            ax.axhline(problem.epsilon_v, linestyle="--", color="red", linewidth=1)
        elif key == "obstacle_violation":
            ax.axhline(1e-4, linestyle="--", color="red", linewidth=1)

    fig2.suptitle("SCP vs SQP vs MPPI — common evaluation metrics")
    fig2.tight_layout()
    fig2.savefig(folder / "metrics.png", dpi=180)
    print(f"Saved figures in: {folder.resolve()}")
    plt.show()
