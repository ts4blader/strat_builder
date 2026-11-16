# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview
This is a Python-based trading strategy backtesting project, primarily utilizing `vectorbt` for performance analysis and backtesting. The codebase is modular, separating strategies, sizers, visualization, and core utilities.

## Dependencies & Environment
- **Management**: This project uses `uv` for dependency management.
- **Environment**: Ensure dependencies are installed via `uv sync` if you are managing the environment manually.

## Development & Usage
As there is no central command-line entry point, development and execution are primarily driven by Jupyter notebooks and modular scripts.

### 1. Research & Experimentation
Most research, strategy development, and backtesting workflows are located in:
- `src/research/`: Contains Jupyter notebooks for exploratory data analysis and strategy prototyping.
- `src/scripts/`: Contains additional utility scripts and crawlers (often in notebook or text format).

### 2. Strategy Structure
Strategies are organized under `src/strats/`.
- **Modularity**: Strategies are modular (e.g., `src/strats/scd`, `src/strats/dema`). Each folder typically contains specific implementations (e.g., different exit rules like chandelier or break-even exits).

### 3. Core Modules
- `src/core/`: Contains shared logic for data loading, grid tuning, and general utilities.
- `src/sizer/`: Strategy position sizing logic.
- `src/visualizer/`: Visualization logic (relying on `plotly` and `matplotlib`).
- `src/pf_rules/`: Portfolio construction or management rules.

## Key Guidelines
- **Reproducibility**: When modifying strategies or backtest logic, ensure you check the corresponding research notebook in `src/research/` to verify results.
- **Data/Results**: Backtest results are stored in `src/backtest_results.db`. Be cautious when running large-scale backtests that might overwrite or corrupt this database.
- **Notebooks**: Since notebooks contain research history, use `nbstripout` (already in dependencies) to keep git diffs clean if modifying them.
