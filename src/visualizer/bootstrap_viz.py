import plotly.graph_objects as go


def plot_bootstrap_stats(bootstrap_results, target_name="Strategy"):
    """
    Visualize bootstrap statistics using Plotly.
    Expects bootstrap_results dict: {name: BlockBootstrapResult}
    """
    fig = go.Figure()

    for name, result in bootstrap_results.items():
        stats = result.stats

        # Create a box plot representation using custom data
        # Since we have the stats, we can manually construct the trace
        fig.add_trace(
            go.Box(
                y=[
                    stats.min,
                    stats.percentile_5,
                    stats.median,
                    stats.percentile_95,
                    stats.max,
                ],
                name=name,
                boxpoints=False,  # We don't have the raw data points here to plot
                # Styling based on sensitivity_check.py
                marker_color="#468fe9",
                line={"color": "#468fe9", "width": 2},
            )
        )

        # Add a marker for the mean
        fig.add_trace(
            go.Scatter(
                x=[name],
                y=[stats.mean],
                mode="markers",
                marker={"color": "#e8183e", "size": 10, "symbol": "diamond"},
                name=f"{name} Mean",
                showlegend=False,
            )
        )

    fig.update_layout(
        title=f"Bootstrap Simulation Results - {target_name}",
        yaxis_title="Returns",
        template="plotly_dark",
        font_family="JetBrainsMono Nerd Font",
        showlegend=True,
    )

    return fig
