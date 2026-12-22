**English** · [繁體中文](results.zh-TW.md)

[Back to README](../README.md)

# Final results

Both trading bots, [trader](https://github.com/Hydr0neFN/trader) and DOWTrade, are stopped. This is the last snapshot, from 2026-11-18 17:15 ET. The job that refreshed it is off, so these numbers do not change.

| | Trader (Alpaca paper), retired 2026-10-10 | DOWTrade (MYM sim), stopped |
|---|---|---|
| Equity | $107,064.60 | $1,001,027.46 |
| Return | +7.06% (SPY +12.68%) | +4.11% |
| Net P&L | — | $+1,027.46 |
| Positions | 24 (frozen, not liquidated) | SHORT 3 |
| Day P&L | — | — |
| Total trades | — | 142 |

DOWTrade returns are quoted against $25,000 of risk capital, not the sim account's $1M broker fallback. The strategy risks $250 a trade, so a percentage of a million is meaningless.

## Control arm

`tools_baseline.py` replays a plain EMA(9/21) cross over the same 15-minute bars, with a 2×ATR stop, the same risk-based sizing and the same cost model. It has no trailing stop and no pyramiding.

| | Net P&L | Trades |
|---|---|---|
| EMA(9/21) control | **$-3,759.65** | 275 (26.2% win rate, -0.035R average) |
| LLM bot, re-priced under the same cost model | **$-1,264.18** | 148 round trips |

The cost model is one tick of adverse slippage per fill plus commission. The Net P&L row in the snapshot is as booked: it is account equity, so it includes the open position, and costs apply only to positions opened from 2026-09-09. The re-priced figure counts closed trades only. The difference between the two is larger than the costs can explain.

The script adds the slippage tick to every stored fill, including fills from 2026-09-09 on that already carry it, so the re-priced figure errs on the low side.

Neither sample is remotely large enough to be significant. This is a direction, not a result.
