# scan_crypto

**Version 02** (`v2.0`) — Binance Futures auto-trader for demo and live accounts, with RSI + Bollinger Bands signals, position monitoring, and Telegram alerts.

## Strategy

- Timeframes: **15m** and **4h**
- Mode: `either` (a signal on either timeframe triggers an alert)
- RSI(14): BUY when RSI ≤ **5**, SELL when RSI ≥ **85**
- Bollinger Bands(20, 2): price must be at/below the lower band for BUY, at/above the upper band for SELL
- Alert cooldown: 240 minutes per symbol per direction
- Universe: all active Binance USDT-M/USDC-M and COIN-M perpetual futures

## Binance request load

The bot is deliberately light on the API:

- **One klines request per symbol.** It fetches 500 × 15m candles and derives
  the 4h series from them, instead of making a second request per symbol.
- Scans run every **300 seconds** (`SCAN_INTERVAL`) because signals only change
  when a 15m candle closes. A 60-second loop mostly repeats identical work.
- `CONCURRENCY` caps simultaneous symbol requests (default **12**).
- A shared backoff pauses all workers when Binance returns HTTP **429/418** or
  "too many requests", then retries.
- The position monitor runs every **60 seconds** by default; it can be disabled
  with `MONITOR_ENABLED=false` without affecting the exchange-side TP/SL
  brackets.

This keeps a full 600+ symbol scan well below Binance's futures request-weight
limit while still entering shortly after a signal candle closes.

## Trading

When a signal fires the bot opens an **isolated market position on the selected
Binance environment** (demo by default) and sends a Telegram alert:

| Setting | Default | Meaning |
|---|---|---|
| `TRADING_ENABLED` | `true` | Open positions on signals |
| `MARGIN_PCT` | `3` | Use 3% of the current quote balance as margin |
| `LEVERAGE` | `20` | Isolated leverage; automatically drops to the symbol's own max when lower |
| `TAKE_PROFIT_ROE_PCT` | `5` | Close at +5% return on the margin |
| `STOP_LOSS_MARGIN_PCT` | `100` | Maximum loss target; automatically tightened before the exchange liquidation price |
| `LIQUIDATION_BUFFER_PCT` | `0.3` | Keep the stop this % of entry before liquidation |
| `TRADING_QUOTE` | `USDT` | Only USDT-margined linear contracts are traded |
| `TRADE_TRADFI_PERPS` | `false` | Trade Binance TradFi perpetuals after signing their agreement; otherwise scan-only |
| `MAX_OPEN_POSITIONS` | `10` | Maximum number of concurrent positions (0 = unlimited) |
| `MAX_TOTAL_MARGIN_PCT` | `30` | Maximum % of balance used as margin in total (0 = unlimited) |
| `ALLOW_LIVE_TRADING` | `false` | Safety switch; live orders need this set to `true` |

Order handling:

- Position size = `balance × MARGIN_PCT% × LEVERAGE` (notional), sized from a
  fresh ticker immediately before the order is sent.
- A normal market order is used when the quantity fits Binance's
  `MARKET_LOT_SIZE` maximum. Otherwise the bot sends a marketable IOC limit
  order at the best bid/ask, or splits the entry into market-order chunks when
  even the limit size is too large (for example `MEME/USDT`).
- New entries stop at `MAX_OPEN_POSITIONS` or `MAX_TOTAL_MARGIN_PCT`, otherwise a
  burst of signals could use the entire balance at once.
- Take-profit is placed as an exchange-side **reduce-only LIMIT** order at the
  target price, so it can only fill at the target or better. A marketable
  `TAKE_PROFIT_MARKET` can slip through a thin order book and turn a +5% ROE
  target into a loss.
- Stop-loss is placed as a close-all `STOP_MARKET` order, so it triggers even
  while the scanner sleeps and is not limited by the market-order quantity cap.
  It is tightened when necessary to sit just before the exchange liquidation
  price, because `-100%` of margin is beyond liquidation once maintenance
  margin is included. `LIQUIDATION_BUFFER_PCT` controls that buffer.
- If the symbol already has an open position, no new entry is made.
- If the stop-loss cannot be placed, the position is flattened immediately. If
  only the TP limit fails, the stop-loss remains and the monitor handles the
  +5% ROE exit.
- Binance TradFi perpetuals (stocks, commodities, pre-IPO) are scan-only by
  default because Binance requires a one-time agreement that the API cannot
  accept. Sign it in Binance, then set `TRADE_TRADFI_PERPS=true` to trade them.
- Live mode never places orders unless `ALLOW_LIVE_TRADING=true`.

### Position monitor

A background task checks all open positions every **60 seconds**
(`MONITOR_INTERVAL`):

- Closes at **+5% ROE** (`TAKE_PROFIT_ROE_PCT`) or **-100% of margin**
  (`STOP_LOSS_MARGIN_PCT`) even if the exchange bracket does not fire.
- Cancels leftover TP limit and SL algo orders, then flattens the position in
  market-order chunks that respect the symbol's maximum.
- Also detects positions closed by the exchange bracket or by hand and reports
  them using the actual average fill price from the closing trades.
- Sends a Telegram close alert with entry, exit, PnL, ROE, margin, and the close
  reason. Telegram is still **not** sent for skipped signals (cap reached,
  position already open, COIN-M, order failure). When trading is disabled the
  bot falls back to signal-only alerts.

Alerts by themselves never place orders; only the trading block above does, and
it is limited to the configured environment.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in TELEGRAM_TOKEN and TELEGRAM_CHAT_ID
```

`.env` is gitignored. Real environment variables override values in `.env`.

By default the scanner uses **Binance Demo Trading** (`demo.binance.com`) for both USDT-M and COIN-M. Select the environment with `BINANCE_MODE=demo` or `BINANCE_MODE=live` in `.env`, or pass `--live` on the command line. Credentials are kept separate:

- `BINANCE_DEMO_API_KEY` / `BINANCE_DEMO_API_SECRET` — demo trading keys
- `BINANCE_LIVE_API_KEY` / `BINANCE_LIVE_API_SECRET` — live account keys

Public market data works without keys; keys are only used for authenticated/account calls. `.env` is gitignored, so neither key set is committed.

## Run

```bash
python scan_futures.py              # continuous scanning
python scan_futures.py --once       # single pass
python scan_futures.py --from-file  # only symbols in future_coins.txt
python scan_futures.py --live       # use live Binance instead of TESTNET (demo)
python scan_futures.py --backtest --bars 2000
python scan_futures.py --backtest --bars 2000 --symbols BTC/USDT ETH/USDT --out report.json
```

At startup, the script refreshes `future_coins.txt` from Binance and logs the scan universe to `scanning_logs.txt` (set `LOG_ALL_COINS=true` to list every symbol). After each pass it sleeps `SCAN_INTERVAL` seconds (default 300).

## Docker

```bash
docker compose up -d --build
docker compose logs -f
docker compose down

# backtest
docker compose -f docker-compose.backtest.yml run --rm backtest
```

Docker Compose bind-mounts `.env`, `future_coins.txt`, `scanning_logs.txt`, and `state.json` so runtime data persists on the host.

## Files

| File | Purpose |
|---|---|
| `scan_futures.py` | Scanner, signal logic, trading, Telegram alerts, and backtester |
| `Dockerfile` / `docker-compose.yml` | Container build and live scanning service |
| `docker-compose.backtest.yml` | Backtest service override |
| `requirements.txt` | Python dependencies |
| `.dockerignore` / `.gitignore` | Exclude secrets, runtime data, and cache |
| `.env.example` | Template for credentials, trading, and scan pacing |

Runtime-generated (gitignored): `.env`, `future_coins.txt`, `scanning_logs.txt`, `state.json`, `backtest_report.json`.
