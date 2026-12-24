[English](README.md) · **繁體中文**

# DOWTrade

讓語言模型拿微型道瓊期貨（MYM）做模擬交易，後面再擺一層有否決權的 Python。帳戶最後是 **+$1,027**。只算已平倉的交易、再扣掉滑價和手續費，就變成 **-$1,264**。同一批 K 線、同一套成本，單純的均線交叉賠了 **$3,760**。

> **已停止，僅限模擬。** 停掉是因為當時能用的 Gemini 額度有限。最後一次快照是 2026-11-18。`src/config.py` 把 `PAPER_ONLY=True` 和 `BROKER_ENV="demo"` 寫死，啟動時會檢查。不碰真錢，我也沒說它能賺錢。

<img src="docs/img/final-pnl.png" width="760" alt="帳面淨值多了 $1,027；已平倉交易扣成本後賠 $1,264；EMA 交叉對照組賠 $3,760">

這幾個樣本都太小，談不上顯著。對照組只能說明這段期間模型做得比一條死規則好，看得出方向，僅此而已。細節見 [docs/results.zh-TW.md](docs/results.zh-TW.md)。

## 一根 15 分鐘 K 線進來後怎麼處理

```mermaid
flowchart TD
    B["15m ^DJI K 線與特徵"] --> C["結構判讀：Claude"]
    C --> E["決定動作：NIM 模型，<br/>再退到 Gemini 等備援"]
    E -. "只記錄" .-> R["風險審查：gpt-oss 等"]
    E --> X["交叉過濾<br/>15m 與 1h 的 SMA 20/50"]
    X --> F["Python 的 final_check"]
    F --> S["模擬成交"]
    S --> DB["SQLite 與儀表板"]
```

特徵包括 ATR-14、SMA-200、20 根 K 線的 Donchian 通道和波段高低點。圖裡畫的是新開倉的路徑。`close` 兩道關卡都不經過。加碼走另一條路：要有浮盈、通過交叉過濾、不超過口數和加碼次數上限，但不會進 `final_check`。

交叉過濾是一條單純的趨勢規則：15m 的趨勢要跟交易方向一致，1h 的趨勢不能相反。審查模型的裁決會顯示在 `/decisions`，但什麼都不擋，因為它檢查的東西程式本來就在檢查。

## 模型改不動的防護

寫在 `src/config.py` 的模組常數，環境變數蓋不掉：

| 防護 | 常數 | 值 |
|---|---|---|
| 每日虧損上限 | `MAX_DAILY_LOSS_USD` | $600 |
| 每筆風險 | `FIXED_RISK_PER_TRADE_USD` | $250 |
| 最大持倉口數 | `MAX_OPEN_CONTRACTS` | 3 |

另外還有：一定要設停損，新開倉的停損距離限 1 到 3×ATR，不准向下攤平，週末前平倉。這張表跟程式對不上時，`tests/test_readme_rails.py` 會失敗。

## 中途發生的兩件事

**轉倉那天行情沒了。** 2026-06-19 季度轉倉後機器人停擺：它讀的是微型期貨連續代碼 `MYM=F`，轉倉後就沒再更新。現在改讀道瓊指數 `^DJI`，指數沒有轉倉這回事，下單仍然用 MYM。

**換模型靠量的。** 風險審查基準測試（埋入的違規加真實 K 線，測試本身不在這個 repo）裡，兩個 NIM 模型 18 題違規全抓到、沒有誤報，Cloudflare 的 mistral-small 只抓到 9 題。Hugging Face 上的 DeepSeek 每次呼叫都回 402，整段拿掉了。

## 怎麼跑

```bash
pip install -e ".[dev]"     # Python 3.11+
cp .env.example .env        # API keys and Tastytrade cert credentials
python -m src.main          # bot and dashboard on 127.0.0.1:8000
python -m pytest
```

必填的是 `ANTHROPIC_API_KEY`、`GOOGLE_API_KEY` 和 `TASTYTRADE_CERT_*` 沙盒憑證。NIM、自架備援、Cloudflare、訂閱版 Claude 都是選配，見 [docs/setup.zh-TW.md](docs/setup.zh-TW.md)。供應商順序、逾時和儀表板見 [docs/features.zh-TW.md](docs/features.zh-TW.md)。

券商沙盒不接受這個帳號下單，所以成交是模擬的；cert 帳號也沒有即時行情權限。

## 授權

MIT，詳見 [LICENSE](LICENSE)。
