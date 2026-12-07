# Plan: Bootstrap Stats Visualization

## Requirements Restatement
- Visualize bootstrap statistics (`min`, `max`, `mean`, `median`, `std`, `percentile_5`, `percentile_95`) for portfolio strategies.
- Use a Whisker + Percentile Plot (Box plot style).
- Follow the theme of `src/visualizer/sensitivity_check.py` (dark theme, JetBrainsMono, specific colors).
- Use `plotly`.

## Implementation Phases

### Phase 1: Visualization Logic
- Create a visualizer function in `src/visualizer/bootstrap_viz.py` that takes the `bootstrap_results` dictionary and produces a Plotly figure.

### Phase 2: Integration
- Update the relevant notebook (e.g., `src/flows/portfolio_manage_pf.ipynb`) to import and use the new visualizer.

## Patterns to Mirror
| Category | Source | Pattern |
|---|---|---|
| Visuals | `src/visualizer/sensitivity_check.py` | `plotly_dark` template, `JetBrainsMono` font, specific hex colors (`#468fe9`, `#e8183e`) |

## Files to Change
| File | Action | Why |
|---|---|---|
| `src/visualizer/bootstrap_viz.py` | CREATE | New visualization module. |
| `src/flows/portfolio_manage_pf.ipynb` | UPDATE | Integrate the new plot in the notebook workflow. |

## Tasks
### Task 1: Create `src/visualizer/bootstrap_viz.py`
- **Action**: Implement `plot_bootstrap_stats` function.
- **Mirror**: Theme from `src/visualizer/sensitivity_check.py`.
- **Validate**: N/A (interactive).

### Task 2: Update `src/flows/portfolio_manage_pf.ipynb`
- **Action**: Import `plot_bootstrap_stats` and update the simulation cell (cell 6 or similar) to call this function and display the plot.

## Validation
- Execute the notebook cell to ensure the plot renders correctly and matches the requested theme.

## Risks
| Risk | Likelihood | Mitigation |
|---|---|---|
| Plot does not render in notebook | Low | Ensure Plotly is properly installed and the notebook environment supports rendering. |

## Acceptance
- [ ] Code implemented in `src/visualizer/bootstrap_viz.py`.
- [ ] Notebook updated.
- [ ] Plot matches the requested theme.
