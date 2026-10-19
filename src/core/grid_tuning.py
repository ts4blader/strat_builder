from itertools import product

import pandas as pd
from tqdm.auto import tqdm

from .loader import free
from .utils import db_connect

result_mapping = {
    "Profit Factor": "profit_factor",
    "Win Rate [%]": "winrate",
    "Expectancy": "expectancy",
    "Max Drawdown [%]": "max_dd",
    "Sharpe Ratio": "sharp_ratio",
    "Sortino Ratio": "sortino_ratio",
    "Calmar Ratio": "calmar_ratio",
    "Total Return [%]": "return_pct",
    "Total Trades": "n_trades",
    "Total Fees Paid": "fee",
    "Avg Winning Trade [%]": "avg_win_trade",
    "Avg Losing Trade [%]": "avg_lose_trade",
}


def grid_tuning(params, table_name, run_backtest, data, force=False):
    # build CREATE TABLE dynamically from params + result_mapping
    param_cols = ",\n    ".join(f"{k} {v['type']} NOT NULL" for k, v in params.items())
    result_cols = ",\n    ".join(f"{col} REAL" for col in result_mapping.values())

    create_sql = f"""
  CREATE TABLE IF NOT EXISTS {table_name} (
      id INTEGER PRIMARY KEY AUTOINCREMENT,
      name TEXT UNIQUE,
      {param_cols},
      {result_cols}
  )
  """

    conn, cursor = db_connect()

    if force:
        cursor.execute(f"DROP TABLE IF EXISTS {table_name}")

    cursor.execute(create_sql)
    conn.commit()

    # build grid from params data
    grid_combinations = list(product(*(v["data"] for v in params.values())))

    param_names = list(params.keys())
    insert_cols = param_names + ["name"] + list(result_mapping.values())
    placeholders = ", ".join("?" for _ in insert_cols)
    insert_sql = f"INSERT OR IGNORE INTO {table_name} ({', '.join(insert_cols)}) VALUES ({placeholders})"

    print(f"🔢 Total combinations: {len(grid_combinations):,}")
    print(f"💾 Storing results in table: '{table_name}'")

    for combo in tqdm(grid_combinations, desc="Backtesting"):
        combo_params = dict(zip(param_names, combo))
        name = "_".join(str(v) for v in combo)

        try:
            portfolio, _ = run_backtest(data, params=combo_params)
            stats = portfolio.stats()

            result_values = []
            for vbt_key in result_mapping:
                val = stats.get(vbt_key, None)
                result_values.append(
                    float(val) if val is not None and pd.notna(val) else None
                )

            row = list(combo) + [name] + result_values

            cursor.execute(insert_sql, row)
            conn.commit()

            free(portfolio, _, stats)

        except Exception as e:  # noqa: BLE001
            print(f"⚠️ Failed for {name}: {e}")

    print(f"✅ Done — {len(grid_combinations):,} combinations processed.")


def grid_tuning_pandas(params, table_name, run_backtest, data, force=False):
    conn, cursor = db_connect()
    grid_combinations = list(product(*(v["data"] for v in params.values())))
    param_names = list(params.keys())

    if force:
        cursor.execute(f"DROP TABLE IF EXISTS {table_name}")

    backtested_result = pd.read_sql_query(
        f"""
        SELECT * FROM {table_name}
    """,
        conn,
    )

    print(f"🔢 Total combinations: {len(grid_combinations):,}")
    results = []

    for combo in tqdm(grid_combinations, desc="Backtesting"):
        combo_params = dict(zip(param_names, combo))
        name = "_".join(str(v) for v in combo)

        if backtested_result["name"] and name in backtested_result["name"]:
            continue

        try:
            portfolio, _ = run_backtest(data, params=combo_params)
            stats = portfolio.stats()

            result_values = []
            for vbt_key in result_mapping:
                val = stats.get(vbt_key, None)
                result_values.append(
                    float(val) if val is not None and pd.notna(val) else None
                )

            row = list(combo) + [name] + result_values
            results.append(row)

            free(portfolio, _, stats)

        except Exception as e:  # noqa: BLE001
            print(f"⚠️ Failed for {name}: {e}")

    if results:
        pf = pd.DataFrame(results)
        pf.to_sql(table_name, conn, if_exists="replace", index=False)
        print(
            f"💾 Storing results in table: '{table_name}' with {len(results)} combinations"
        )

    conn.close()

    print(f"✅ Done — {len(results):,} combinations processed.")
    return results
