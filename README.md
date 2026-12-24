**English** · [繁體中文](README.zh-TW.md)

# DOWTrade

Language models trading Micro E-mini Dow futures (MYM) on paper, with a Python layer that can say no. The account ended **+$1,027**. Count only the closed trades and charge them slippage and commission, and it is **-$1,264**. A plain moving-average cross given the same bars and costs lost **$3,760**.

> **Stopped, and paper only.** It was halted because only limited Gemini quota was available at the time. The last snapshot is from 2026-11-18. `PAPER_ONLY=True` and `BROKER_ENV="demo"` are hard-coded in `src/config.py` and checked at startup. No real money, no profitability claim.

<img src="docs/img/final-pnl.png" width="760" alt="Booked equity was up $1,027; the closed trades re-priced with costs lost $1,264; the EMA cross control lost $3,760">

None of these samples is large enough to be significant. The control arm tells me the models did better than a dumb rule on this stretch, which is a direction and nothing more. Details: [docs/results.md](docs/results.md).

## One 15-minute bar

```mermaid
flowchart TD
    B["15m ^DJI bar + features"] --> C["structure read: Claude"]
    C --> E["action: NIM models,<br/>then Gemini and other fallbacks"]
    E -. "record only" .-> R["risk audit: gpt-oss and others"]
    E --> X["cross filter<br/>SMA 20/50 on 15m and 1h"]
    X --> F["final_check in Python"]
    F --> S["simulated fill"]
    S --> DB["SQLite + dashboard"]
```

The features are ATR-14, SMA-200, a 20-bar Donchian channel and swing points. The diagram is the path of a new entry. A `close` skips both gates. A pyramid add has its own path: it needs an open profit, the cross filter and the contract and add caps, but it does not go through `final_check`.

The cross filter is a plain trend rule: the 15m trend must agree with the trade, and the 1h trend must not contradict it. The auditor's verdict is shown on `/decisions` but blocks nothing; it only repeated checks that code already makes.

## Rails no model can change

Module constants in `src/config.py`, not environment variables:

| Rail | Constant | Value |
|---|---|---|
| Daily loss limit | `MAX_DAILY_LOSS_USD` | $600 |
| Risk per trade | `FIXED_RISK_PER_TRADE_USD` | $250 |
| Open contracts | `MAX_OPEN_CONTRACTS` | 3 |

Also: a mandatory stop, 1 to 3×ATR wide on new entries, no averaging down, flat before the weekend. `tests/test_readme_rails.py` fails if this table drifts from the code.

## Two things that happened

**The feed went dark at the futures roll.** After the 2026-06-19 quarterly roll the bot stalled: it read `MYM=F`, the continuous micro-future symbol, which stopped updating. It now reads the Dow index `^DJI`, which never rolls, and still places orders as MYM.

**I swapped models by measuring them.** On a risk-audit benchmark (planted violations plus real bars, not in this repo) both NIM models caught 18 of 18 with no false positives, against 9 of 18 for Cloudflare's mistral-small. The Hugging Face DeepSeek leg returned 402 on every call and was removed.

## Run it

```bash
pip install -e ".[dev]"     # Python 3.11+
cp .env.example .env        # API keys and Tastytrade cert credentials
python -m src.main          # bot and dashboard on 127.0.0.1:8000
python -m pytest
```

`ANTHROPIC_API_KEY`, `GOOGLE_API_KEY` and the `TASTYTRADE_CERT_*` sandbox credentials are needed. NIM, a self-hosted fallback, Cloudflare and Claude via subscription are optional: [docs/setup.md](docs/setup.md). Provider chains, timeouts and the dashboard are in [docs/features.md](docs/features.md).

The broker sandbox rejects order placement for this account, so fills are simulated, and the cert account has no live-data entitlement.

## License

MIT. See [LICENSE](LICENSE).
