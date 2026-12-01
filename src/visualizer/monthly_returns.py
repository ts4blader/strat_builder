import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm


def plot_monthly_returns(data, label=None, subtitle="Monthly Returns(%)"):
    # Build Year x Month matrix (Jan=1 .. Dec=12)
    # Pivot into Year (rows) x Month (columns 1..12) using separate keys (never a tuple)
    grid = pd.DataFrame(
        {
            "year": data.index.year,
            "month": data.index.month,
            "ret": data.to_numpy(),
        }
    ).pivot_table(index="year", columns="month", values="ret", aggfunc="first")

    # Ensure all 12 months are present as columns in order
    grid = grid.reindex(columns=range(1, 13))
    data = grid.to_numpy(dtype=float)

    years = [str(y) for y in grid.index]
    months = [
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
    ]

    # Custom orange -> pale yellow -> green colormap centered at 0%
    cmap = LinearSegmentedColormap.from_list(
        "returns_cmap",
        [
            (0.00, "#f99b52"),  # -4%
            (0.18, "#f5be6b"),  # ~ -1.5%
            (0.285, "#fff8b8"),  # 0%
            (0.50, "#bce478"),  # ~ 3%
            (0.75, "#45a853"),  # ~ 6.5%
            (1.00, "#0b6b3a"),  # 10%
        ],
    )
    norm = TwoSlopeNorm(vmin=-4.0, vcenter=0.0, vmax=10.0)

    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)

    data_2d = np.asarray(data).reshape(len(years), len(months))  # shape: (6, 12)
    im = ax.imshow(data_2d, cmap=cmap, norm=norm, aspect="auto")

    # White grid lines between cells
    ax.set_xticks(np.arange(len(months) + 1) - 0.5, minor=True)
    ax.set_yticks(np.arange(len(years) + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linestyle="-", linewidth=2)
    ax.tick_params(which="minor", bottom=False, left=False)

    # Hide any major or minor grid lines on the heatmap axes
    ax.grid(False)

    # Axis labels and ticks
    ax.set_xticks(np.arange(len(months)))
    ax.set_yticks(np.arange(len(years)))
    ax.set_xticklabels(months, color="#8c8c8c", fontsize=10)
    ax.set_yticklabels(years, color="#8c8c8c", fontsize=10)
    ax.tick_params(axis="both", length=0, pad=8)
    ax.set_ylabel("Years", color="#333333", fontsize=11, fontweight="bold", labelpad=12)

    # Remove outer spines
    for spine in ax.spines.values():
        spine.set_visible(False)

    # Annotate each cell with formatted return value
    for i in range(len(years)):
        for j in range(len(months)):
            val = data[i, j]
            text_color = "white" if val >= 6.0 else "#222222"
            ax.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
            )

    # Colorbar with percentage ticks
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.06)
    cbar.outline.set_visible(False)
    cbar_ticks = [-4, -2, 0, 2, 4, 6, 8, 10]
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f"{t}%" for t in cbar_ticks], color="#8c8c8c", fontsize=9.5)
    cbar.ax.tick_params(color="#666666", length=5)

    ax.set_title(
        f"{label} - {subtitle}",
        color="#111111",
        fontsize=11,
        fontweight="bold",
        pad=16,
    )

    return fig
