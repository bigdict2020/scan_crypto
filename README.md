# scan_crypto

**Version 01** (`v0.1.0`) — Binance Futures scanner with RSI + Bollinger Bands confluence and Telegram alerts.

## Strategy

- Timeframes: **15m** and **4h**
- Mode: `either` (a signal on either timeframe triggers an alert)
- RSI(14): BUY when RSI ≤ **15**, SELL when RSI ≥ **85**
- Bollinger Bands(20, 2): price must be at/below the lower band for BUY, at/above the upper band for SELL
- Alert cooldown: 240 minutes per symbol per direction
- Universe: all active Binance USDT-M/USDC-M and COIN-M perpetual futures

Alerts only — the script never places orders.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env   # then fill in TELEGRAM_TOKEN and TELEGRAM_CHAT_ID
```

`.env` is gitignored. Real environment variables override values in `.env`.

## Run

```bash
python scan_futures.py              # continuous scanning
python scan_futures.py --once       # single pass
python scan_futures.py --from-file  # only symbols in future_coins.txt
python scan_futures.py --backtest --bars 2000
python scan_futures.py --backtest --bars 2000 --symbols BTC/USDT ETH/USDT --out report.json
```

At startup, the script refreshes `future_coins.txt` from Binance and logs every scanned coin to `scanning_logs.txt`. After each full pass it sleeps 60 seconds.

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
| `scan_futures.py` | Scanner, signal logic, Telegram alerts, and backtester |
| `Dockerfile` / `docker-compose.yml` | Container build and live scanning service |
| `docker-compose.backtest.yml` | Backtest service override |
| `requirements.txt` | Python dependencies |
| `.dockerignore` / `.gitignore` | Exclude secrets, runtime data, and cache |
| `.env.example` | Template for Telegram credentials |

Runtime-generated (gitignored): `.env`, `future_coins.txt`, `scanning_logs.txt`, `state.json`, `backtest_report.json`.
