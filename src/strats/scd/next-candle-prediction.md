# Next Candle Predictor: Agent Reference

## 1. Summary

| Field | Value |
|---|---|
| Name | Next Candle Predictor |
| Language | Pine Script v5 (TradingView) |
| Type | `indicator`, `overlay=true` |
| Purpose | Classify the likely direction of the next candle as Bullish, Bearish or Neutral |
| Method | Weighted, volume-scaled, signed candle "strength" averaged over the last `len` candles |
| Nature | Momentum-continuation heuristic. **Not** a statistical or ML model, and not validated by any backtest |
| Output scope | Last bar only (`barstate.islast`). No historical signals are drawn |

Agents must not describe this indicator as a forecast with proven accuracy. It reports recent momentum.

---

## 2. Inputs

| Variable | Type | Default | Constraints | Meaning |
|---|---|---|---|---|
| `len` | int | 5 | 2 to 20 | Number of past candles averaged, and the SMA period for volume |
| `wick_weight` | float | 0.1 | step 0.1 | Weight of wick size in strength |
| `body_weight` | float | 0.5 | step 0.1 | Weight of body size in strength |
| `vol_weight` | float | 0.5 | step 0.1 | Multiplier applied to the whole score (not a blend factor) |
| `prediction_threshold` | float | 0.05 | step 0.01 | Dead zone around 0. Averages inside it give Neutral |
| `line_length` | int | 10 | 5 to 50 | Bars the prediction line extends to the right |

---

## 3. Data flow

```
OHLCV of bars [1..len]
        |
        v
getCandleStrength()  ->  one signed score per candle
        |
        v
sum over loop (i = 1..len)  ->  total_strength
        |
        v
avg_strength = total_strength / len
        |
        v
threshold comparison  ->  prediction (string)
        |
        +--> plotshape triangles
        +--> prediction line + label
        +--> info table
```

The loop covers bars `[1]` through `[len]`. The current (forming) bar is **excluded** from the average.

---

## 4. Core logic

### 4.1 `getCandleStrength(_open, _high, _low, _close, _volume)`

```
body       = |close - open|
wick       = (high - low) - body            // upper + lower shadow combined
direction  = +1 if close > open
             -1 if close < open
              0 otherwise (doji)
avg_vol    = max(sma(volume, len), 1)
vol_factor = max(volume / avg_vol, 0.1)
strength   = (body * body_weight + wick * wick_weight) * vol_factor * vol_weight * direction
```

Properties:
- Sign comes only from candle color. Wicks add magnitude in the candle's color direction.
- A doji returns exactly 0.
- `vol_factor` is floored at 0.1, so very quiet candles still contribute slightly.
- `vol_weight` rescales the entire result. It does not mix volume with price terms.

### 4.2 Aggregation

```
total_strength = sum of getCandleStrength(bar[i]) for i = 1..len
avg_strength   = total_strength / len
```

### 4.3 Classification

| Condition | `prediction` |
|---|---|
| `avg_strength > prediction_threshold` | `"Bullish"` |
| `avg_strength < -prediction_threshold` | `"Bearish"` |
| otherwise | `"Neutral"` |

### 4.4 Prediction line geometry (last bar only)

```
Bullish: price_change = +|avg_strength| * (high - low) * 2
Bearish: price_change = -|avg_strength| * (high - low) * 2
Neutral: price_change = 0

line: (bar_index, close) -> (bar_index + line_length, close + price_change)
```

`high - low` refers to the current bar's range. A larger recent strength and a wider current bar both make the line steeper.

---

## 5. Visual outputs

| Element | Condition | Appearance |
|---|---|---|
| `plotshape` up triangle | Bullish and last bar | Green, below bar, tiny |
| `plotshape` down triangle | Bearish and last bar | Red, above bar, tiny |
| Line | Last bar | Green / red solid, gray dotted for Neutral, width 2 |
| Label | Last bar, at line end | Text `Next: <prediction>`, colored to match, white text |
| Table | Last bar, top right, 1x2 | Row 0 title, row 1 prediction with tinted background |

Old line and label objects are deleted with `line.delete` / `label.delete` before new ones are drawn. The table is created once with `var`.

---

## 6. Worked example

Settings: `len = 2`, `body_weight = 0.5`, `wick_weight = 0.1`, `vol_weight = 0.5`, `threshold = 0.05`. Assume `vol_factor = 1` for both candles.

- Bar[1]: green, body 10, range 14, so wick 4. Strength = (10*0.5 + 4*0.1) * 1 * 0.5 * (+1) = 2.7
- Bar[2]: red, body 4, range 6, so wick 2. Strength = (4*0.5 + 2*0.1) * 1 * 0.5 * (-1) = -1.1
- `avg_strength` = (2.7 - 1.1) / 2 = 0.8, which is above 0.05, so the result is **Bullish**.

---

## 7. Known issues and limitations

Agents should surface these when asked about reliability or when modifying the code.

1. **Scale dependence.** Strength is in raw price units, so a threshold of 0.05 behaves very differently on BTC, equities and forex. Fix by normalizing with ATR or close price.
2. **`ta.sma` inside a function called from a loop.** Pine expects `ta.*` calls to run on every bar in a consistent context. Here the SMA is applied to a value passed in at an offset (`volume[i]`), so `avg_vol` is not a clean rolling average and the compiler may warn. Fix by computing `vol_sma = ta.sma(volume, len)` once at top level and passing `volume[i] / vol_sma[i]`.
3. **`vol_weight` is a global scalar**, so it changes magnitudes and therefore threshold sensitivity, not the relative importance of volume.
4. **Wicks take candle color.** A long upper wick on a green candle usually signals rejection, yet it adds bullish strength here.
5. **No history.** Only the last bar is drawn, so the signal cannot be evaluated visually or backtested without changes.
6. **Realtime repaint.** The last bar updates as it forms, and the loop uses closed bars only, but `high - low` in the line slope uses the live bar, so the line shape changes intrabar.
7. **No validated edge.** Simple continuation rules like this tend to be close to coin-flip on their own. Never present output as financial advice or a guaranteed signal.

---

## 8. Guidance for agents modifying the script

Invariants to preserve unless the user asks otherwise:
- Keep `//@version=5` and `overlay=true`.
- Keep the loop range `1 to len` (excludes the forming bar).
- Keep delete-then-recreate handling for `line` and `label` on the last bar to avoid object buildup (Pine caps drawing objects).
- Keep `table` creation as `var`, with cell updates inside `barstate.islast`.

Safe, common change requests and where they go:

| Request | Change |
|---|---|
| Show signals on every bar | Remove `barstate.islast` from the `plotshape` conditions; do not do this for line/label without a drawing-object limit plan |
| Make threshold symbol-independent | Divide `avg_strength` by `ta.atr(14)` and retune default threshold (e.g. 0.1 to 0.3) |
| Add alerts | Add `alertcondition(prediction == "Bullish", ...)` and the Bearish equivalent |
| Fix volume handling | Hoist `ta.sma(volume, len)` to top level, pass `volume[i] / vol_sma[i]` |
| Change lookback weighting | Replace the plain average with a linearly decaying weight so recent candles count more |

Pine v5 reminders when editing:
- Use `:=` to reassign variables, `=` only on declaration.
- Ternaries on strings are fine, but avoid doing string comparisons per bar if converting to history plots; use an int state (1, -1, 0) instead.
- `plotshape` condition must be a series bool/float; `na` hides it.

---

## 9. Verification checklist

After any edit, confirm:
- [ ] Script compiles in the Pine Editor with no errors or new warnings.
- [ ] Neutral state appears when recent candles alternate in color with similar size.
- [ ] A run of large green candles on rising volume gives Bullish; the mirror case gives Bearish.
- [ ] Only one line and one label exist on the chart after many bar updates.
- [ ] Threshold behaves sensibly on at least two instruments of different price scale.
- [ ] Changing `len` does not break the volume factor (no division by zero; floors still applied).

---

## 10. How to describe this indicator to end users

Suggested wording:

> This indicator averages the signed size of the last few candles, scaled by volume, and calls the next candle Bullish, Bearish or Neutral based on a threshold. It reads recent momentum. It has not been backtested and should not be relied on as a prediction or as trading advice.