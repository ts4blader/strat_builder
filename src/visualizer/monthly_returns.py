import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm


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
            (0.00, "#f99b52"),
            (0.18, "#f5be6b"),
            (0.285, "#fff8b8"),
            (0.50, "#bce478"),
            (0.75, "#45a853"),
            (1.00, "#0b6b3a"),
        ],
    )

    valid_data = data[~np.isnan(data)]
    if len(valid_data) > 0 and np.min(valid_data) != np.max(valid_data):
        min_val = float(np.min(valid_data))
        max_val = float(np.max(valid_data))
    else:
        min_val, max_val = -4.0, 10.0

    if min_val < 0.0 < max_val:
        norm = TwoSlopeNorm(vmin=min_val, vcenter=0.0, vmax=max_val)
    elif max_val <= 0.0:
        norm = Normalize(vmin=min_val, vmax=min(0.0, max_val + 1e-5))
    else:
        norm = Normalize(vmin=max(0.0, min_val - 1e-5), vmax=max_val)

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
    dark_green_thresh = max_val - (max_val - min_val) * 0.35 if max_val > min_val else max_val
    for i in range(len(years)):
        for j in range(len(months)):
            val = data[i, j]
            if np.isnan(val):
                text_str = ""
                text_color = "#222222"
            else:
                text_str = f"{val:.2f}"
                text_color = "white" if val >= dark_green_thresh else "#222222"
            ax.text(
                j,
                i,
                text_str,
                ha="center",
                va="center",
                color=text_color,
                fontsize=9.5,
            )

    # Colorbar with percentage ticks
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.06)
    cbar.outline.set_visible(False)
    cbar_ticks = np.linspace(min_val, max_val, 6)
    cbar.set_ticks(cbar_ticks)
    cbar.set_ticklabels([f"{t:.1f}%" for t in cbar_ticks], color="#8c8c8c", fontsize=9.5)
    cbar.ax.tick_params(color="#666666", length=5)

    ax.set_title(
        f"{label} - {subtitle}",
        color="#111111",
        fontsize=11,
        fontweight="bold",
        pad=16,
    )

    return fig
