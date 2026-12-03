#!/usr/bin/env python3
"""
Binance Futures scanner: RSI + Bollinger Bands confluence on 15m and 4h.

Install:
    pip install ccxt pandas numpy aiohttp

Configure (.env file next to this script, or real environment variables):
    TELEGRAM_TOKEN   - Telegram bot token from @BotFather
    TELEGRAM_CHAT_ID - your chat / channel id

Run:
    python scan_futures.py            # loop forever, scanning every SCAN_INTERVAL seconds
    python scan_futures.py --once     # single scan then exit (handy for cron)
    python scan_futures.py --from-file  # only scan symbols in future_coins.txt
    python scan_futures.py --live       # use LIVE Binance instead of Demo Trading

When a signal fires, the bot opens an isolated position on the selected
environment (demo by default): margin = MARGIN_PCT% of balance, take profit at
+TAKE_PROFIT_ROE_PCT% of the margin, stop loss at -STOP_LOSS_MARGIN_PCT% of the
margin. Existing positions are never re-entered. Telegram alerts on entry.

Backtest:
    python scan_futures.py --backtest --bars 2000
    python scan_futures.py --backtest --bars 2000 --symbols BTC/USDT ETH/USDT
    python scan_futures.py --backtest --bars 2000 --limit 50 --out report.json

Strategy (default SIGNAL_MODE = "either"):
    BUY  when EITHER timeframe has price at/below the lower Bollinger band
         AND RSI <= RSI_OVERSOLD.
    SELL when EITHER timeframe has price at/above the upper Bollinger band
         AND RSI >= RSI_OVERBOUGHT.

Set SIGNAL_MODE = "both" to require confirmation on both timeframes,
or use the 4h as a trend filter by setting SIGNAL_MODE = "trend".
"""

import argparse
import asyncio
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import aiohttp
    import ccxt.async_support as ccxt
    import numpy as np
    import pandas as pd
except ImportError as exc:  # pragma: no cover - friendly setup hint
    raise SystemExit(
        f"Missing dependency: {exc.name}\n"
        "Install with:\n"
        "  python -m pip install ccxt pandas numpy aiohttp\n"
        "If Python reports 'externally-managed-environment', use:\n"
        "  python -m pip install --user --break-system-packages ccxt pandas numpy aiohttp"
    ) from exc

# --------------------------------------------------------------------------- #
# CONFIG                                                                       #
# --------------------------------------------------------------------------- #
ENV_FILE = Path(__file__).with_name(".env")
COIN_LIST_FILE = Path(__file__).with_name("future_coins.txt")
LOG_FILE = Path(__file__).with_name("scanning_logs.txt")


def log(message: str) -> None:
    """Print a timestamped line and append it to scanning_logs.txt."""
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}"
    print(line, flush=True)
    try:
        with LOG_FILE.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    except OSError as exc:
        print(f"[WARN] Could not write to {LOG_FILE}: {exc}")


def load_env_file(path: Path = ENV_FILE) -> None:
    """Tiny .env loader (stdlib only). Real environment variables win over .env."""
    if not path.exists():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


load_env_file()

TELEGRAM_TOKEN = os.getenv("TELEGRAM_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# Binance environment: "demo" or "live". Legacy BINANCE_TESTNET is still honored.
BINANCE_MODE = os.getenv("BINANCE_MODE", "").strip().lower()
if BINANCE_MODE not in {"demo", "live"}:
    _legacy_testnet = os.getenv("BINANCE_TESTNET", "true").strip().lower() in {"1", "true", "yes", "on"}
    BINANCE_MODE = "demo" if _legacy_testnet else "live"

BINANCE_DEMO_API_KEY = os.getenv("BINANCE_DEMO_API_KEY", "") or os.getenv("BINANCE_API_KEY", "")
BINANCE_DEMO_API_SECRET = os.getenv("BINANCE_DEMO_API_SECRET", "") or os.getenv("BINANCE_API_SECRET", "")
BINANCE_LIVE_API_KEY = os.getenv("BINANCE_LIVE_API_KEY", "")
BINANCE_LIVE_API_SECRET = os.getenv("BINANCE_LIVE_API_SECRET", "")

TIMEFRAMES = ["15m", "4h"]
SIGNAL_MODE = "either"        # "both" | "either" | "trend"
RSI_PERIOD = 14
RSI_OVERSOLD = 5.0
RSI_OVERBOUGHT = 85.0
BB_PERIOD = 20
BB_STD = 2.0
# Only one klines request is made per symbol: the 4h series is aggregated from
# the 15m candles. 499 candles = ~124 hours, enough for 31 complete 4h candles.
# Staying at 499 keeps the Binance klines weight at 2 instead of 5 at 500.
SCAN_TIMEFRAME = "15m"
CANDLE_LIMIT = 499            # 100-500 candles => weight 2

# Signals only change when a 15m candle closes, so a fast loop mostly repeats
# identical requests. Five minutes keeps entries responsive without the load.
SCAN_INTERVAL = int(os.getenv("SCAN_INTERVAL", "300"))
CONCURRENCY = int(os.getenv("CONCURRENCY", "12"))
COOLDOWN_MINUTES = 240        # suppress repeat alerts for same symbol+direction

# Background position monitor. Exchange-side TP/SL brackets still protect the
# position when this is disabled; only the extra close alerts are lost.
MONITOR_ENABLED = os.getenv("MONITOR_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
MONITOR_INTERVAL = int(os.getenv("MONITOR_INTERVAL", "60"))  # seconds per check
LOG_ALL_COINS = os.getenv("LOG_ALL_COINS", "false").strip().lower() in {"1", "true", "yes", "on"}

QUOTES = {"USDT", "USDC", "BTC", "USD"}   # futures quotes to include
INCLUDE_INVERSE = True        # also scan COIN-M (inverse) futures
# Defaults to Binance Demo Trading. Set BINANCE_MODE=live in .env or pass
# --live on the command line to use the live market and LIVE credentials.
USE_TESTNET = BINANCE_MODE == "demo"

# --- Trading on the selected Binance environment --------------------------- #
# When a signal fires, open an isolated market position:
#   margin       = MARGIN_PCT % of the current quote balance
#   take profit  = +TAKE_PROFIT_ROE_PCT % of the margin (ROE)
#   stop loss    = -STOP_LOSS_MARGIN_PCT % of the margin (100 = lose the margin)
# Only USDT-margined linear contracts are traded. Live trading stays OFF
# unless ALLOW_LIVE_TRADING=true, so demo is the safe default.
TRADING_ENABLED = os.getenv("TRADING_ENABLED", "true").strip().lower() in {"1", "true", "yes", "on"}
ALLOW_LIVE_TRADING = os.getenv("ALLOW_LIVE_TRADING", "false").strip().lower() in {"1", "true", "yes", "on"}
MARGIN_PCT = float(os.getenv("MARGIN_PCT", "3"))                      # % of balance as margin
LEVERAGE = int(os.getenv("LEVERAGE", "20"))
TAKE_PROFIT_ROE_PCT = float(os.getenv("TAKE_PROFIT_ROE_PCT", "5"))    # +5% of margin
STOP_LOSS_MARGIN_PCT = float(os.getenv("STOP_LOSS_MARGIN_PCT", "100"))  # -100% of margin
# A -100% margin stop is beyond the liquidation price once maintenance margin
# is included. Keep the stop this far before the exchange's liquidation price.
LIQUIDATION_BUFFER_PCT = float(os.getenv("LIQUIDATION_BUFFER_PCT", "0.3"))
TRADING_QUOTE = os.getenv("TRADING_QUOTE", "USDT").strip().upper()
# Binance TradFi perpetuals (stocks, commodities, pre-IPO) require a one-time
# agreement that cannot be accepted through the API. Keep them scan-only until
# the account has signed it and this is explicitly enabled.
TRADE_TRADFI_PERPS = os.getenv("TRADE_TRADFI_PERPS", "false").strip().lower() in {"1", "true", "yes", "on"}
# Portfolio safety caps. Set either to 0 to disable that cap.
MAX_OPEN_POSITIONS = int(os.getenv("MAX_OPEN_POSITIONS", "10"))
MAX_TOTAL_MARGIN_PCT = float(os.getenv("MAX_TOTAL_MARGIN_PCT", "30"))  # % of balance in use


def trading_active() -> bool:
    """True when the bot is allowed to place orders in the current environment."""
    if not TRADING_ENABLED:
        return False
    return USE_TESTNET or ALLOW_LIVE_TRADING


def active_credentials() -> tuple[str, str]:
    """Return the API key/secret for the currently selected environment."""
    if USE_TESTNET:
        return BINANCE_DEMO_API_KEY, BINANCE_DEMO_API_SECRET
    return BINANCE_LIVE_API_KEY, BINANCE_LIVE_API_SECRET

STATE_FILE = Path(__file__).with_name("state.json")

# Backtest assumptions
BACKTEST_BARS_15M = 2000        # ~20 days of 15m history per symbol
BACKTEST_FEE = 0.0004           # taker fee per side (Binance futures)
BACKTEST_SLIPPAGE = 0.0005      # slippage per side
BACKTEST_STOP_LOSS = 0.03       # 3% from entry
BACKTEST_MAX_HOLD_BARS = 96     # force exit after 24h
BACKTEST_EXIT_AT_MIDDLE = True  # take profit when price reaches the 15m BB middle band
BACKTEST_COOLDOWN_BARS = 8      # no re-entry for 2h after an exit


def load_coin_list(path: Path = COIN_LIST_FILE) -> set[str] | None:
    """Read future_coins.txt (one ccxt symbol per line) if it exists."""
    if not path.exists():
        return None
    return {
        line.strip().upper()
        for line in path.read_text().splitlines()
        if line.strip() and not line.startswith("#")
    }


# --------------------------------------------------------------------------- #
# INDICATORS                                                                   #
# --------------------------------------------------------------------------- #
def wilder_rsi(closes: np.ndarray, period: int = 14) -> np.ndarray:
    """Wilder's RSI, with the first `period` values set to NaN."""
    closes = np.asarray(closes, dtype=float)
    delta = np.diff(closes, prepend=closes[0])
    gain = np.maximum(delta, 0.0)
    loss = np.maximum(-delta, 0.0)

    avg_gain = np.zeros_like(closes)
    avg_loss = np.zeros_like(closes)
    if len(closes) <= period:
        return np.full_like(closes, np.nan)

    avg_gain[period] = gain[1 : period + 1].mean()
    avg_loss[period] = loss[1 : period + 1].mean()
    for i in range(period + 1, len(closes)):
        avg_gain[i] = (avg_gain[i - 1] * (period - 1) + gain[i]) / period
        avg_loss[i] = (avg_loss[i - 1] * (period - 1) + loss[i]) / period

    rs = np.divide(avg_gain, avg_loss, out=np.zeros_like(avg_gain), where=avg_loss != 0)
    out = 100.0 - 100.0 / (1.0 + rs)
    # No losses in the window means RSI is 100, not the rs=0 result of 0.
    # A completely flat window is treated as neutral (50).
    out = np.where(avg_loss == 0, np.where(avg_gain == 0, 50.0, 100.0), out)
    out[:period] = np.nan
    return out


def bollinger(closes: np.ndarray, period: int = 20, mult: float = 2.0):
    """Return (upper, middle, lower) Bollinger bands (population std)."""
    s = pd.Series(np.asarray(closes, dtype=float))
    middle = s.rolling(period).mean().to_numpy()
    std = s.rolling(period).std(ddof=0).to_numpy()
    return middle + mult * std, middle, middle - mult * std


def timeframe_signal(df: pd.DataFrame, tf: str) -> dict | None:
    """Evaluate RSI + BB conditions for one timeframe using the last closed candle."""
    closes = df["close"].to_numpy(dtype=float)
    if len(closes) < max(RSI_PERIOD, BB_PERIOD) + 2:
        return None

    rsi = wilder_rsi(closes, RSI_PERIOD)
    upper, middle, lower = bollinger(closes, BB_PERIOD, BB_STD)

    i = -1  # last (closed) candle
    price, r, u, m, l = closes[i], rsi[i], upper[i], middle[i], lower[i]
    if any(np.isnan(v) for v in (r, u, m, l)):
        return None

    return {
        "tf": tf,
        "price": float(price),
        "rsi": float(r),
        "upper": float(u),
        "middle": float(m),
        "lower": float(l),
        "buy": bool(price <= l and r <= RSI_OVERSOLD),
        "sell": bool(price >= u and r >= RSI_OVERBOUGHT),
        "above_middle": bool(price > m),
        "below_middle": bool(price < m),
    }


def combine(signals: dict[str, dict]) -> str | None:
    """Combine timeframe signals into a single BUY / SELL / None decision."""
    s15 = signals.get("15m")
    s4 = signals.get("4h")
    if s15 is None or s4 is None:
        return None

    if SIGNAL_MODE == "both":
        if s15["buy"] and s4["buy"]:
            return "BUY"
        if s15["sell"] and s4["sell"]:
            return "SELL"
    elif SIGNAL_MODE == "either":
        if s15["buy"] or s4["buy"]:
            return "BUY"
        if s15["sell"] or s4["sell"]:
            return "SELL"
    elif SIGNAL_MODE == "trend":
        # 15m triggers the entry, 4h confirms direction via BB middle band + RSI.
        if s15["buy"] and s4["below_middle"] and s4["rsi"] < 50:
            return "BUY"
        if s15["sell"] and s4["above_middle"] and s4["rsi"] > 50:
            return "SELL"
    return None


# --------------------------------------------------------------------------- #
# STATE / ALERTS                                                               #
# --------------------------------------------------------------------------- #
def load_state() -> dict:
    try:
        return json.loads(STATE_FILE.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def save_state(state: dict) -> None:
    data = json.dumps(state)
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(data)
    try:
        tmp.replace(STATE_FILE)
    except OSError:
        # STATE_FILE is a bind-mounted file in Docker, so rename over it can
        # fail with EBUSY. Write in place instead.
        STATE_FILE.write_text(data)
        try:
            tmp.unlink()
        except OSError:
            pass


def can_alert(state: dict, symbol: str, direction: str, now: float) -> bool:
    last = state.get(symbol, {}).get(direction)
    return last is None or (now - last) >= COOLDOWN_MINUTES * 60


def format_alert(symbol: str, direction: str, signals: dict) -> str:
    icon = "🟢" if direction == "BUY" else "🔴"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    key = direction.lower()  # "buy" or "sell"
    triggered = [tf for tf in TIMEFRAMES if tf in signals and signals[tf].get(key)]
    if not triggered:
        triggered = [tf for tf in TIMEFRAMES if tf in signals]
    lines = [
        f"{icon} {direction} SIGNAL — {symbol}",
        f"Time: {ts}",
        f"Rule: RSI({RSI_PERIOD}) + BB({BB_PERIOD},{BB_STD}) on {' & '.join(triggered)} ({SIGNAL_MODE})",
        "",
    ]
    for tf in triggered:
        s = signals[tf]
        lines.append(
            f"[{tf}] price={s['price']:.6g}  RSI={s['rsi']:.1f}"
        )
    return "\n".join(lines)


async def send_telegram(session: aiohttp.ClientSession, text: str) -> None:
    for line in text.splitlines():
        log(line)
    if not TELEGRAM_TOKEN or not TELEGRAM_CHAT_ID:
        log("[WARN] Telegram not configured — alert logged locally only.")
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_TOKEN}/sendMessage"
    try:
        async with session.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": text},
            timeout=aiohttp.ClientTimeout(total=10),
        ) as resp:
            if resp.status != 200:
                log(f"[WARN] Telegram HTTP {resp.status}: {await resp.text()}")
    except Exception as exc:  # noqa: BLE001 - never let a failed alert kill the scan
        log(f"[WARN] Telegram send failed: {exc}")


# --------------------------------------------------------------------------- #
# TRADING                                                                      #
# --------------------------------------------------------------------------- #
def bracket_prices(direction: str, entry: float, leverage: int) -> tuple[float, float]:
    """Return (take_profit, stop_loss) prices from the ROE / margin targets."""
    tp_move = (TAKE_PROFIT_ROE_PCT / 100.0) / leverage
    sl_move = (STOP_LOSS_MARGIN_PCT / 100.0) / leverage
    if direction == "BUY":
        return entry * (1 + tp_move), entry * (1 - sl_move)
    return entry * (1 - tp_move), entry * (1 + sl_move)


def estimated_liquidation_price(direction: str, entry: float, leverage: int,
                                market: dict) -> float:
    """Approximate the liquidation price when the API does not return one."""
    info = market.get("info") or {}
    try:
        maintenance = float(info.get("maintMarginPercent") or 0) / 100.0
    except (TypeError, ValueError):
        maintenance = 0.0
    if leverage <= 0 or maintenance <= 0:
        return 0.0
    if direction == "BUY":
        return entry * (1 - 1.0 / leverage + maintenance)
    return entry * (1 + 1.0 / leverage - maintenance)


def stop_before_liquidation(direction: str, entry: float, stop: float,
                            liquidation: float, buffer: float) -> float | None:
    """Move `stop` before `liquidation` while keeping it on the entry side."""
    if liquidation <= 0:
        return stop
    if direction == "BUY":
        safe = liquidation + buffer
        if safe >= entry:
            return None
        return max(stop, safe)
    safe = liquidation - buffer
    if safe <= entry:
        return None
    return min(stop, safe)


def format_trade_alert(symbol: str, direction: str, trade: dict, signals: dict) -> str:
    icon = "🟢" if direction == "BUY" else "🔴"
    side = "LONG" if direction == "BUY" else "SHORT"
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    key = direction.lower()
    triggered = [tf for tf in TIMEFRAMES if tf in signals and signals[tf].get(key)]
    if not triggered:
        triggered = [tf for tf in TIMEFRAMES if tf in signals]
    lines = [
        f"{icon} {side} OPENED — {symbol}",
        f"Time: {ts}",
        f"Account: {'DEMO TRADING' if USE_TESTNET else 'LIVE'}",
        f"Entry: {trade['entry']:.6g}  Qty: {trade['amount']:g}",
        f"Margin: {trade['margin']:.2f} {TRADING_QUOTE} "
        f"({MARGIN_PCT:.1f}% of {trade['balance']:.2f})",
        f"Leverage: {trade['leverage']}x isolated  "
        f"Notional: {trade['notional']:.2f} {TRADING_QUOTE}",
        f"Take profit: {trade['tp']:.6g} (+{TAKE_PROFIT_ROE_PCT:g}% ROE)",
        f"Stop loss: {trade['sl']:.6g} "
        f"(-{trade.get('sl_roe', STOP_LOSS_MARGIN_PCT):.1f}% of margin)",
        f"Rule: RSI({RSI_PERIOD}) + BB({BB_PERIOD},{BB_STD}) on "
        f"{' & '.join(triggered)} ({SIGNAL_MODE})",
        "",
    ]
    for tf in triggered:
        s = signals[tf]
        lines.append(f"[{tf}] price={s['price']:.6g}  RSI={s['rsi']:.1f}")
    return "\n".join(lines)


def format_close_alert(symbol: str, position: dict, pnl: float, roe: float,
                       reason: str) -> str:
    side = "LONG" if (position.get("side") or "").lower() == "long" else "SHORT"
    icon = "✅" if pnl >= 0 else "❌"
    entry = float(position.get("entryPrice") or 0)
    exit_price = float(position.get("markPrice") or position.get("lastPrice") or 0)
    margin = float(position.get("initialMargin") or 0)
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    result = "PROFIT" if pnl >= 0 else "LOSS"
    return "\n".join([
        f"{icon} {side} CLOSED ({result}) — {symbol}",
        f"Time: {ts}",
        f"Account: {'DEMO TRADING' if USE_TESTNET else 'LIVE'}",
        f"Entry: {entry:.6g}  Exit: {exit_price:.6g}",
        f"PnL: {pnl:+.2f} {TRADING_QUOTE} ({roe:+.2f}% ROE)",
        f"Margin: {margin:.2f} {TRADING_QUOTE}",
        f"Reason: {reason}",
    ])


async def fetch_quote_balance(exchange) -> float:
    balance = await exchange.fetch_balance()
    return float((balance.get(TRADING_QUOTE) or {}).get("total") or 0.0)


def market_filter_value(market: dict, filter_type: str, key: str) -> float:
    for f in (market.get("info") or {}).get("filters") or []:
        if f.get("filterType") != filter_type:
            continue
        try:
            return float(f.get(key) or 0)
        except (TypeError, ValueError):
            return 0.0
    return 0.0


def is_tradfi_market(market: dict) -> bool:
    """True for Binance TradFi perpetuals that need a separate agreement."""
    info = market.get("info") or {}
    if str(info.get("contractType") or "").upper() == "TRADIFI_PERPETUAL":
        return True
    subtypes = info.get("underlyingSubType") or []
    return any("tradfi" in str(item).lower() for item in subtypes)


async def max_leverage_for(exchange, symbol: str, cap: int) -> int | None:
    """Return the highest leverage the symbol supports, capped at `cap`."""
    try:
        tiers = await exchange.fetch_leverage_tiers([symbol])
    except Exception:  # noqa: BLE001
        return None
    values = [float(t.get("maxLeverage") or 0) for t in (tiers.get(symbol) or [])]
    values = [v for v in values if v > 0]
    if not values:
        return None
    return max(1, min(cap, int(max(values))))


async def cancel_algo_orders(exchange, symbol: str) -> None:
    """Remove leftover conditional TP/SL orders for a symbol (safe when flat)."""
    if exchange.id != "binanceusdm" or not hasattr(exchange, "fapiPrivateGetOpenAlgoOrders"):
        return
    market = exchange.markets.get(symbol) or {}
    symbol_id = market.get("id")
    if not symbol_id:
        return
    try:
        orders = await exchange.fapiPrivateGetOpenAlgoOrders({"symbol": symbol_id})
    except Exception:  # noqa: BLE001
        return
    for order in orders:
        algo_id = order.get("algoId")
        if not algo_id:
            continue
        try:
            await exchange.fapiPrivateDeleteAlgoOrder({"algoId": algo_id})
        except Exception as exc:  # noqa: BLE001
            log(f"[WARN] {symbol}: could not cancel algo order {algo_id}: {exc}")


async def cancel_symbol_orders(exchange, symbol: str) -> None:
    """Cancel both regular (TP limit) and conditional (SL) orders."""
    try:
        await exchange.cancel_all_orders(symbol)
    except Exception:  # noqa: BLE001 - no open orders is normal
        pass
    await cancel_algo_orders(exchange, symbol)


async def close_position_market(exchange, symbol: str, side: str, amount: float) -> None:
    """Flatten a position in chunks that respect the market-order max.

    The true remaining size is re-read before every chunk, so partial fills,
    concurrent closes, and close-all TP/SL orders cannot desync the loop.
    """
    market = exchange.markets.get(symbol) or {}
    max_qty = market_filter_value(market, "MARKET_LOT_SIZE", "maxQty")
    # Accept both exchange position sides (long/short) and entry sides (buy/sell).
    close_side = "sell" if side in {"buy", "long"} else "buy"
    last_error: Exception | None = None

    for _ in range(20):
        live = [p for p in await exchange.fetch_positions([symbol])
                if p.get("symbol") == symbol
                and abs(float(p.get("contracts") or 0)) > 0]
        if not live:
            return
        remaining = abs(float(live[0].get("contracts") or 0))
        if remaining <= 0:
            return
        chunk = min(remaining, max_qty) if max_qty > 0 else remaining
        try:
            chunk = float(exchange.amount_to_precision(symbol, chunk))
        except Exception:  # noqa: BLE001
            chunk = float(chunk)
        if chunk <= 0:
            raise RuntimeError(
                f"cannot close {symbol}: remaining {remaining} is below the step size")
        try:
            await exchange.create_order(symbol, "market", close_side, chunk, None,
                                        {"reduceOnly": True})
            last_error = None
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            # Open TP/SL orders can make the exchange reject reduce-only
            # orders; remove them and retry with a fresh position snapshot.
            await cancel_symbol_orders(exchange, symbol)
        await asyncio.sleep(0.2)

    live = [p for p in await exchange.fetch_positions([symbol])
            if p.get("symbol") == symbol
            and abs(float(p.get("contracts") or 0)) > 0]
    if live:
        detail = (f": {type(last_error).__name__}: {last_error}"
                  if last_error else "")
        raise RuntimeError(
            f"{symbol}: position still open after close attempts{detail}")


# Serializes the check-then-open sequence so concurrent signals cannot exceed
# MAX_OPEN_POSITIONS / MAX_TOTAL_MARGIN_PCT.
TRADE_LOCK = asyncio.Lock()


async def open_position(exchange, symbol: str, direction: str, ref_price: float) -> dict:
    async with TRADE_LOCK:
        return await _open_position(exchange, symbol, direction, ref_price)


async def _open_position(exchange, symbol: str, direction: str, ref_price: float) -> dict:
    """Open an isolated market position with exchange-side TP and SL orders.

    Returns {"status": "opened"|"exists"|"skipped"|"failed", ...}.
    """
    market = exchange.markets.get(symbol) or {}
    if market.get("quote") != TRADING_QUOTE:
        return {"status": "skipped",
                "detail": f"only {TRADING_QUOTE}-margined contracts are traded"}
    if not TRADE_TRADFI_PERPS and is_tradfi_market(market):
        return {"status": "skipped",
                "detail": "TradFi perpetual — sign the Binance agreement and "
                          "set TRADE_TRADFI_PERPS=true to trade it"}

    try:
        positions = await exchange.fetch_positions()
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "detail": f"position check failed: {exc}"}

    def is_open(p: dict) -> bool:
        return abs(float(p.get("contracts") or 0)) > 0

    if any(p.get("symbol") == symbol and is_open(p) for p in positions):
        return {"status": "exists", "detail": "position already open"}

    open_positions = [p for p in positions if is_open(p)]
    if MAX_OPEN_POSITIONS > 0 and len(open_positions) >= MAX_OPEN_POSITIONS:
        return {"status": "skipped",
                "detail": f"max open positions ({MAX_OPEN_POSITIONS}) reached"}

    # We only get here when flat, so any leftover TP/SL orders are stale.
    await cancel_symbol_orders(exchange, symbol)

    try:
        balance = await fetch_quote_balance(exchange)
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed", "detail": f"balance check failed: {exc}"}

    margin = balance * MARGIN_PCT / 100.0
    if margin <= 0:
        return {"status": "failed", "detail": f"no {TRADING_QUOTE} balance"}

    used_margin = 0.0
    for p in open_positions:
        initial = float(p.get("initialMargin") or 0)
        if initial <= 0:
            initial = abs(float(p.get("notional") or 0)) / max(1, LEVERAGE)
        used_margin += initial
    if MAX_TOTAL_MARGIN_PCT > 0 and \
            used_margin + margin > balance * MAX_TOTAL_MARGIN_PCT / 100.0:
        return {"status": "skipped",
                "detail": f"total margin cap ({MAX_TOTAL_MARGIN_PCT:g}% of balance) reached"}

    try:
        try:
            await exchange.set_margin_mode("isolated", symbol)
        except Exception:  # already isolated, or cannot change with an open position
            pass
        leverage = LEVERAGE
        # Use the configured leverage when the symbol supports it, otherwise
        # fall back to that symbol's own maximum allowed leverage.
        symbol_max = await max_leverage_for(exchange, symbol, LEVERAGE)
        if symbol_max and symbol_max < leverage:
            leverage = symbol_max
        try:
            await exchange.set_leverage(leverage, symbol)
        except Exception:  # symbol caps leverage lower than configured
            fallback = await max_leverage_for(exchange, symbol, LEVERAGE)
            if not fallback:
                raise
            leverage = fallback
            await exchange.set_leverage(leverage, symbol)
    except Exception as exc:  # noqa: BLE001
        return {"status": "failed",
                "detail": f"leverage setup failed: {type(exc).__name__}: {exc}"}

    notional = margin * leverage
    # Size from the live price, not the (possibly minutes-old) signal candle.
    try:
        fresh = await exchange.fetch_ticker(symbol)
        ref_price = float(fresh.get("last") or fresh.get("mark") or ref_price)
    except Exception:  # noqa: BLE001
        pass
    target_amount = notional / ref_price
    try:
        target_amount = float(exchange.amount_to_precision(symbol, target_amount))
    except Exception:  # noqa: BLE001
        target_amount = float(target_amount)

    limits = market.get("limits") or {}
    min_amount = (limits.get("amount") or {}).get("min")
    min_cost = (limits.get("cost") or {}).get("min")
    market_max = market_filter_value(market, "MARKET_LOT_SIZE", "maxQty")
    limit_max = market_filter_value(market, "LOT_SIZE", "maxQty")
    lot_min = market_filter_value(market, "MARKET_LOT_SIZE", "minQty")
    if lot_min > 0:
        min_amount = lot_min if min_amount is None else max(float(min_amount), lot_min)
    if market_max <= 0:
        market_max = target_amount
    if limit_max <= 0:
        limit_max = target_amount

    if target_amount <= 0 or \
            (min_amount is not None and target_amount < float(min_amount)) or \
            (min_cost and target_amount * ref_price < float(min_cost)):
        return {"status": "skipped",
                "detail": f"order too small (notional {target_amount * ref_price:.2f} < min {min_cost})"}

    side = "buy" if direction == "BUY" else "sell"
    orders = []
    remaining = target_amount

    def qty(value: float) -> float:
        try:
            return float(exchange.amount_to_precision(symbol, value))
        except Exception:  # noqa: BLE001
            return float(value)

    async def market_chunks(left: float) -> float:
        while left > 0:
            chunk = qty(min(left, market_max))
            if chunk <= 0:
                break
            orders.append(await exchange.create_order(symbol, "market", side, chunk))
            left = qty(left - chunk)
        return left

    try:
        if target_amount <= market_max:
            orders.append(await exchange.create_order(symbol, "market", side, target_amount))
        else:
            # The per-order market max is too small for the 3% position. Limit
            # orders allow a much larger quantity, so cross the book with IOC.
            while remaining > 0:
                chunk = qty(min(remaining, limit_max))
                if chunk <= 0:
                    break
                try:
                    book = await exchange.fetch_order_book(symbol, 5)
                    if side == "buy":
                        best = float(book["asks"][0][0]) if book.get("asks") else ref_price
                        price = best * 1.002
                    else:
                        best = float(book["bids"][0][0]) if book.get("bids") else ref_price
                        price = best * 0.998
                    price = exchange.price_to_precision(symbol, price)
                    order = await exchange.create_order(
                        symbol, "limit", side, chunk, price,
                        {"timeInForce": "IOC"},
                    )
                except Exception as exc:  # noqa: BLE001
                    log(f"[WARN] {symbol}: marketable limit entry failed "
                        f"({type(exc).__name__}: {exc}); splitting market orders")
                    break
                orders.append(order)
                filled = float(order.get("filled") or 0)
                if filled <= 0:
                    break
                remaining = qty(remaining - min(filled, remaining))

            if remaining > 0:
                remaining = await market_chunks(remaining)
                if remaining > 0:
                    return {"status": "failed",
                            "detail": f"could not fill full position (short by {remaining:g})"}
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "-4411" in message or "tradfi-perps" in message.lower():
            return {"status": "skipped",
                    "detail": "TradFi-Perps agreement is not signed for this account"}
        return {"status": "failed",
                "detail": f"entry order failed: {type(exc).__name__}: {exc}"}

    # Read the real fill from the position so TP/SL are based on actual entry.
    live = []
    for attempt in range(3):
        try:
            live = [p for p in await exchange.fetch_positions([symbol])
                    if p.get("symbol") == symbol and abs(float(p.get("contracts") or 0)) > 0]
        except Exception as exc:  # noqa: BLE001
            log(f"[WARN] {symbol}: could not read filled position: {exc}")
        if live:
            break
        await asyncio.sleep(0.5)
    if not live:
        return {"status": "failed", "detail": "entry order did not fill"}

    entry = float(live[0].get("entryPrice") or ref_price)
    amount = abs(float(live[0].get("contracts") or target_amount))
    actual_margin = amount * entry / max(1, leverage)

    tp, sl = bracket_prices(direction, entry, leverage)
    liquidation = float(live[0].get("liquidationPrice") or 0)
    if liquidation <= 0:
        liquidation = estimated_liquidation_price(direction, entry, leverage, market)
    tick = float((market.get("precision") or {}).get("price") or 0)
    buffer = max(entry * LIQUIDATION_BUFFER_PCT / 100.0, tick * 5)
    safe_sl = stop_before_liquidation(direction, entry, sl, liquidation, buffer)
    if safe_sl is None:
        log(f"[WARN] {symbol}: liquidation {liquidation:.8g} is too close for a "
            f"safe stop; closing the new position")
        try:
            await close_position_market(exchange, symbol, side, amount)
            await cancel_symbol_orders(exchange, symbol)
        except Exception as exc:  # noqa: BLE001
            log(f"[WARN] {symbol}: emergency close failed: {exc}")
        return {"status": "failed",
                "detail": "liquidation too close to place a safe stop loss"}
    if abs(safe_sl - sl) > max(tick, 0.0):
        log(f"[INFO] {symbol}: SL tightened from {sl:.8g} to {safe_sl:.8g} "
            f"to stay before liquidation {liquidation:.8g}")
        sl = safe_sl

    trade = {
        "entry": entry,
        "amount": amount,
        "margin": actual_margin,
        "balance": balance,
        "notional": amount * entry,
        "leverage": leverage,
        "tp": tp,
        "sl": sl,
        "sl_roe": abs(sl - entry) / entry * leverage * 100.0,
        "order_id": orders[0].get("id") if orders else None,
    }

    close_side = "sell" if side == "buy" else "buy"

    # TP is a reduce-only LIMIT order: it can only fill at the target or at a
    # better price. A marketable TAKE_PROFIT_MARKET can slip through a thin
    # book and turn a +5% ROE target into a loss.
    tp_failed = None
    try:
        tp_price = exchange.price_to_precision(symbol, tp)
        tp_amount = qty(amount)
        if tp_amount <= 0:
            raise ValueError("zero take-profit quantity")
        await exchange.create_order(
            symbol, "limit", close_side, tp_amount, tp_price,
            {"timeInForce": "GTC", "reduceOnly": True},
        )
        trade["tp_order"] = "placed"
        trade["tp"] = float(tp_price)
    except Exception as exc:  # noqa: BLE001
        tp_failed = exc
        trade["tp_order"] = "failed"
        log(f"[WARN] {symbol}: could not place TP limit: "
            f"{type(exc).__name__}: {exc} — monitor will close at "
            f"+{TAKE_PROFIT_ROE_PCT:g}% ROE")

    # SL stays a close-all STOP_MARKET so it covers the whole position even
    # when its size is above the market-order maximum.
    sl_failed = None
    for attempt in range(2):
        try:
            sl_price = exchange.price_to_precision(symbol, sl)
            await exchange.create_order(
                symbol, "STOP_MARKET", close_side, None, None,
                {"stopLossPrice": sl_price, "closePosition": True,
                 "workingType": "MARK_PRICE"},
            )
            trade["sl_order"] = "placed"
            trade["sl"] = float(sl_price)
            sl_failed = None
            break
        except Exception as exc:  # noqa: BLE001
            sl_failed = exc
            trade["sl_order"] = "failed"
            if attempt == 0:
                log(f"[WARN] {symbol}: could not place SL order: "
                    f"{type(exc).__name__}: {exc}")

    if sl_failed is not None:
        log(f"[WARN] {symbol}: SL failed — flattening to avoid an unprotected position")
        try:
            await cancel_symbol_orders(exchange, symbol)
            await close_position_market(exchange, symbol, side, amount)
            detail = f"SL order failed, position closed: {sl_failed}"
        except Exception as close_exc:  # noqa: BLE001
            detail = f"SL order failed and close failed: {close_exc}"
        return {"status": "failed", "detail": detail}

    if tp_failed is not None:
        log(f"[WARN] {symbol}: position has SL only; TP will be handled by the monitor")
    return {"status": "opened", "trade": trade}


def position_roe(position: dict) -> float | None:
    """Return the position's return on margin (%) from entry and mark price."""
    side = position.get("side")
    try:
        entry = float(position.get("entryPrice") or 0)
        mark = float(position.get("markPrice") or position.get("lastPrice") or 0)
        if mark <= 0:
            mark = float((position.get("info") or {}).get("markPrice") or 0)
        leverage = float(position.get("leverage") or 0)
        if leverage <= 0:
            # Demo positions often report leverage=None. Derive the real
            # leverage from notional/margin so symbols capped below the
            # configured leverage do not trigger the monitor early.
            notional = abs(float(position.get("notional") or 0))
            margin = float(position.get("initialMargin") or 0)
            if notional > 0 and margin > 0:
                leverage = notional / margin
        if leverage <= 0:
            leverage = float(LEVERAGE)
        if entry > 0 and mark > 0 and leverage > 0:
            move = (mark - entry) / entry
            if side == "short":
                move = -move
            return move * leverage * 100.0
        margin = float(position.get("initialMargin") or 0)
        pnl = float(position.get("unrealizedPnl") or 0)
        if margin > 0:
            return pnl / margin * 100.0
    except (TypeError, ValueError):
        return None
    return None


async def realized_pnl_since(exchange, symbol: str, since_ms: int) -> float | None:
    """Net realized income for a symbol since a timestamp (PnL + fees)."""
    if exchange.id != "binanceusdm" or not hasattr(exchange, "fapiPrivateGetIncome"):
        return None
    market_id = (exchange.markets.get(symbol) or {}).get("id")
    if not market_id:
        return None
    try:
        rows = await exchange.fapiPrivateGetIncome({
            "symbol": market_id,
            "startTime": int(since_ms),
            "limit": 100,
        })
    except Exception:  # noqa: BLE001
        return None
    if not rows:
        return None
    total = 0.0
    for row in rows:
        try:
            total += float(row.get("income") or 0)
        except (TypeError, ValueError):
            pass
    return total


async def closing_fill_price(exchange, symbol: str, since_ms: int,
                             close_side: str) -> float | None:
    """Average fill price of the closing trades since a timestamp."""
    if exchange.id != "binanceusdm" or not hasattr(exchange, "fapiPrivateGetUserTrades"):
        return None
    market_id = (exchange.markets.get(symbol) or {}).get("id")
    if not market_id:
        return None
    try:
        rows = await exchange.fapiPrivateGetUserTrades({
            "symbol": market_id,
            "startTime": int(since_ms),
            "limit": 100,
        })
    except Exception:  # noqa: BLE001
        return None
    qty_total = 0.0
    cost_total = 0.0
    for row in rows or []:
        if str(row.get("side") or "").lower() != close_side:
            continue
        try:
            qty = float(row.get("qty") or row.get("amount") or 0)
            price = float(row.get("price") or 0)
        except (TypeError, ValueError):
            continue
        if qty > 0 and price > 0:
            qty_total += qty
            cost_total += qty * price
    if qty_total <= 0:
        return None
    return cost_total / qty_total


async def monitor_positions(exchange, session: aiohttp.ClientSession,
                            interval: float = 60.0) -> None:
    """Close positions at the ROE targets and alert on every close."""
    known: dict[str, dict] = {}

    while True:
        now_ms = int(time.time() * 1000)
        try:
            positions = await exchange.fetch_positions()
        except Exception as exc:  # noqa: BLE001
            log(f"[WARN] position monitor: {type(exc).__name__}: {exc}")
            await asyncio.sleep(interval)
            continue

        current: dict[str, dict] = {}
        for position in positions:
            try:
                contracts = abs(float(position.get("contracts") or 0))
            except (TypeError, ValueError):
                continue
            if contracts <= 0:
                continue
            snapshot = dict(position)
            snapshot["_seen_ms"] = now_ms
            current[position["symbol"]] = snapshot

        # A position that was open last pass but is gone now was closed by the
        # exchange bracket or manually. Send a close alert for it too.
        for symbol, old in list(known.items()):
            if symbol in current:
                continue
            try:
                still_open = [p for p in await exchange.fetch_positions([symbol])
                              if p.get("symbol") == symbol
                              and abs(float(p.get("contracts") or 0)) > 0]
            except Exception:  # noqa: BLE001
                continue
            if still_open:
                continue
            pnl = await realized_pnl_since(
                exchange, symbol, int(old.get("_seen_ms", now_ms - 60_000)))
            if pnl is None:
                pnl = float(old.get("unrealizedPnl") or 0)
            margin = float(old.get("initialMargin") or 0)
            roe = pnl / margin * 100.0 if margin > 0 else (position_roe(old) or 0.0)
            alert_position = dict(old)
            since_ms = int(old.get("_seen_ms", now_ms - 60_000))
            old_side = (old.get("side") or "").lower()
            close_side = "sell" if old_side == "long" else "buy"
            fill_price = await closing_fill_price(
                exchange, symbol, since_ms, close_side)
            if fill_price:
                alert_position["markPrice"] = fill_price
            else:
                try:
                    ticker = await exchange.fetch_ticker(symbol)
                    alert_position["markPrice"] = float(
                        ticker.get("last") or ticker.get("mark")
                        or alert_position.get("markPrice") or 0)
                except Exception:  # noqa: BLE001
                    pass
            await cancel_symbol_orders(exchange, symbol)
            await send_telegram(session, format_close_alert(
                symbol, alert_position, pnl, roe, "TP/SL bracket or external close"))
            exit_display = float(alert_position.get("markPrice") or 0)
            log(f"[CLOSE] {symbol}: closed by bracket or externally at "
                f"{roe:+.2f}% ROE (exit {exit_display:.6g})")
            known.pop(symbol, None)

        for symbol, position in current.items():
            known[symbol] = position

        for position in list(current.values()):
            roe = position_roe(position)
            if roe is None:
                continue
            if roe < TAKE_PROFIT_ROE_PCT and roe > -STOP_LOSS_MARGIN_PCT:
                continue

            symbol = position["symbol"]
            async with TRADE_LOCK:
                # Re-read under the lock so we never close twice.
                try:
                    live = [p for p in await exchange.fetch_positions([symbol])
                            if p.get("symbol") == symbol
                            and abs(float(p.get("contracts") or 0)) > 0]
                except Exception as exc:  # noqa: BLE001
                    log(f"[WARN] {symbol}: monitor re-check failed: {exc}")
                    continue
                if not live:
                    known.pop(symbol, None)
                    continue
                current_position = live[0]
                roe = position_roe(current_position)
                if roe is None or (
                        roe < TAKE_PROFIT_ROE_PCT and roe > -STOP_LOSS_MARGIN_PCT):
                    continue

                pnl = float(current_position.get("unrealizedPnl") or 0)
                margin = float(current_position.get("initialMargin") or 0)
                if pnl == 0 and margin > 0 and roe:
                    pnl = margin * roe / 100.0
                reason = (f"Take profit (+{TAKE_PROFIT_ROE_PCT:g}% ROE)"
                          if roe >= TAKE_PROFIT_ROE_PCT
                          else f"Stop loss (-{STOP_LOSS_MARGIN_PCT:g}% ROE)")
                amount = abs(float(current_position.get("contracts") or 0))
                try:
                    # Remove the TP limit and any close-all SL first; open
                    # reduce-only orders can block the market close.
                    await cancel_symbol_orders(exchange, symbol)
                    await close_position_market(
                        exchange, symbol, current_position["side"], amount)
                    left = [p for p in await exchange.fetch_positions([symbol])
                            if p.get("symbol") == symbol
                            and abs(float(p.get("contracts") or 0)) > 0]
                    if left:
                        log(f"[WARN] {symbol}: monitor could not fully close, "
                            f"{left[0].get('contracts')} left")
                        continue
                    await cancel_symbol_orders(exchange, symbol)

                    alert_position = dict(current_position)
                    close_side = ("sell" if str(current_position.get("side")).lower() == "long"
                                  else "buy")
                    fill_price = await closing_fill_price(
                        exchange, symbol, int(time.time() * 1000) - 300_000, close_side)
                    if fill_price:
                        alert_position["markPrice"] = fill_price
                    await send_telegram(session, format_close_alert(
                        symbol, alert_position, pnl, roe, reason))
                    log(f"[CLOSE] {symbol}: {current_position['side']} closed at "
                        f"ROE {roe:+.2f}% ({pnl:+.2f} {TRADING_QUOTE})")
                    known.pop(symbol, None)
                except Exception as exc:  # noqa: BLE001
                    log(f"[WARN] {symbol}: monitor close failed: "
                        f"{type(exc).__name__}: {exc}")

        await asyncio.sleep(interval)


# --------------------------------------------------------------------------- #
# SCANNING                                                                     #
# --------------------------------------------------------------------------- #
TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}

# Shared pause so one rate-limit response slows every concurrent worker, not
# only the coroutine that received it.
RATE_LIMIT_UNTIL = 0.0
RATE_LIMIT_HINTS = ("429", "418", "too many", "rate limit", "banned", "-1003")


def timeframe_ms(exchange, tf: str) -> int:
    try:
        return int(exchange.timeframe_to_msecs(tf))
    except Exception:  # noqa: BLE001
        return TF_MS.get(tf, 900_000)


def note_rate_limit(delay: float) -> None:
    global RATE_LIMIT_UNTIL
    RATE_LIMIT_UNTIL = max(RATE_LIMIT_UNTIL, time.monotonic() + delay)


async def wait_for_rate_limit() -> None:
    while True:
        wait = RATE_LIMIT_UNTIL - time.monotonic()
        if wait <= 0:
            return
        await asyncio.sleep(min(wait, 5))


def aggregate_ohlcv(df: pd.DataFrame, base_tf: str, target_tf: str) -> pd.DataFrame | None:
    """Build a higher timeframe from complete base-timeframe candles."""
    base_ms = TF_MS.get(base_tf)
    target_ms = TF_MS.get(target_tf)
    if not base_ms or not target_ms or target_ms <= base_ms or target_ms % base_ms:
        return None
    factor = target_ms // base_ms
    work = df.copy()
    work["bucket"] = (work["ts"].astype("int64") // target_ms) * target_ms
    counts = work.groupby("bucket")["ts"].count()
    complete = counts[counts == factor].index
    work = work[work["bucket"].isin(complete)]
    if work.empty:
        return None
    agg = work.groupby("bucket", sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    agg = agg.reset_index().rename(columns={"bucket": "ts"})
    return agg[["ts", "open", "high", "low", "close", "volume"]]


def to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


async def fetch_ohlcv(exchange, symbol: str, tf: str,
                      limit: int = CANDLE_LIMIT) -> pd.DataFrame | None:
    for attempt in range(3):
        await wait_for_rate_limit()
        try:
            rows = await exchange.fetch_ohlcv(symbol, tf, limit=limit)
            if not rows:
                return None
            # Drop the still-forming candle: never signal on incomplete data.
            if int(rows[-1][0]) + timeframe_ms(exchange, tf) > int(time.time() * 1000):
                rows = rows[:-1]
            if not rows:
                return None
            return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        except Exception as exc:  # noqa: BLE001
            message = str(exc).lower()
            if any(hint in message for hint in RATE_LIMIT_HINTS):
                delay = 30.0 * (attempt + 1)
                note_rate_limit(delay)
                log(f"[WARN] Binance rate limit on {symbol} {tf}; "
                    f"pausing requests for {delay:g}s")
            if attempt == 2:
                log(f"[WARN] {symbol} {tf}: {type(exc).__name__}: {exc}")
                return None
            await asyncio.sleep(1 + attempt)
    return None


async def scan_symbol(exchange, session, symbol, state, sem, now, trader=None) -> None:
    async with sem:
        base = await fetch_ohlcv(exchange, symbol, SCAN_TIMEFRAME)
        if base is None:
            return

        frames = {SCAN_TIMEFRAME: base}
        for tf in TIMEFRAMES:
            if tf == SCAN_TIMEFRAME:
                continue
            derived = aggregate_ohlcv(base, SCAN_TIMEFRAME, tf)
            if derived is None or derived.empty:
                return
            frames[tf] = derived

        signals = {}
        for tf in TIMEFRAMES:
            sig = timeframe_signal(frames[tf], tf)
            if sig is None:
                return
            signals[tf] = sig

        direction = combine(signals)
        if direction is None or not can_alert(state, symbol, direction, now):
            return

        # In trading mode, Telegram alerts are sent only for opened positions.
        if trading_active() and trader is not None:
            if exchange is not trader:
                return  # COIN-M symbols are scan-only; no signal alerts
            key = direction.lower()
            triggered = [tf for tf in TIMEFRAMES if signals[tf].get(key)] or list(signals)
            result = await open_position(trader, symbol, direction, signals[triggered[0]]["price"])
            status = result["status"]
            if status == "opened":
                trade = result["trade"]
                state.setdefault(symbol, {})[direction] = now
                await send_telegram(session, format_trade_alert(symbol, direction, trade, signals))
                log(f"[TRADE] {direction} {symbol} qty={trade['amount']:g} "
                    f"entry={trade['entry']:.6g} margin={trade['margin']:.2f} "
                    f"tp={trade['tp']:.6g} sl={trade['sl']:.6g}")
            elif status == "exists":
                log(f"[SKIP] {symbol}: {result['detail']} — no re-entry")
            else:
                log(f"[SKIP] {symbol}: {status}: {result['detail']}")
            return

        # Alert-only mode (trading disabled, or live without ALLOW_LIVE_TRADING).
        state.setdefault(symbol, {})[direction] = now
        await send_telegram(session, format_alert(symbol, direction, signals))
        log(f"[ALERT] {direction} {symbol}")


def make_exchange(cls, config: dict):
    """Create an exchange client; use Binance Demo Trading when enabled."""
    ex = cls(config)
    if USE_TESTNET:
        # Futures testnet is deprecated for authenticated endpoints in ccxt;
        # Binance Demo Trading (demo-fapi / demo-dapi) is the supported path.
        ex.enable_demo_trading(True)
    return ex


async def build_exchanges() -> list:
    base = {"enableRateLimit": True, "timeout": 20000}
    api_key, api_secret = active_credentials()
    if api_key and api_secret:
        base["apiKey"] = api_key
        base["secret"] = api_secret
    exchanges = [make_exchange(ccxt.binanceusdm, base)]  # USDT-M / USDC-M linear perpetuals
    if INCLUDE_INVERSE:
        exchanges.append(make_exchange(ccxt.binancecoinm, dict(base)))  # COIN-M inverse
    return exchanges


async def collect_symbols(exchanges) -> list[tuple]:
    pairs = []
    for ex in exchanges:
        await ex.load_markets()
        for symbol, market in ex.markets.items():
            if (
                market.get("contract")
                and market.get("swap")
                and market.get("active", True)
                and market.get("quote") in QUOTES
            ):
                pairs.append((ex, symbol))
    return pairs


def update_coin_list_file(pairs: list[tuple]) -> None:
    """Keep future_coins.txt in sync with all active Binance futures markets."""
    symbols = sorted({s for _, s in pairs})
    COIN_LIST_FILE.write_text("\n".join(symbols) + "\n")
    log(f"[INFO] Updated {COIN_LIST_FILE}: {len(symbols)} Binance futures coins")


def log_scanning_coins(pairs: list[tuple]) -> None:
    """Record the scan universe; per-symbol lines are opt-in via LOG_ALL_COINS."""
    symbols = sorted({s for _, s in pairs})
    log(f"[INFO] Coins in this scan: {len(symbols)}")
    if LOG_ALL_COINS:
        for symbol in symbols:
            log(f"  {symbol}")


async def write_coin_list() -> None:
    """Refresh future_coins.txt with all active Binance futures perpetuals."""
    exchanges = await build_exchanges()
    try:
        update_coin_list_file(await collect_symbols(exchanges))
    finally:
        await asyncio.gather(*(ex.close() for ex in exchanges))


async def run(once: bool = False, allowed: set[str] | None = None) -> None:
    exchanges = await build_exchanges()
    monitor_task = None
    try:
        pairs = await collect_symbols(exchanges)
        update_coin_list_file(pairs)  # always refresh the coin list before scanning
        if allowed:
            refreshed = load_coin_list()
            if refreshed is not None:
                allowed = refreshed
            pairs = [(ex, s) for ex, s in pairs if symbol_matches(s, allowed)]
        log_scanning_coins(pairs)
        log(f"[INFO] Scanning {len(pairs)} futures symbols on {', '.join(TIMEFRAMES)} "
            f"(one {SCAN_TIMEFRAME} request each; higher timeframes derived), "
            f"every {SCAN_INTERVAL}s, concurrency {CONCURRENCY}")

        state = load_state()
        sem = asyncio.Semaphore(CONCURRENCY)
        trader = next((ex for ex in exchanges if ex.id == "binanceusdm"), None)

        async with aiohttp.ClientSession() as session:
            if trading_active() and trader is not None and MONITOR_ENABLED:
                monitor_task = asyncio.create_task(
                    monitor_positions(trader, session, interval=MONITOR_INTERVAL))
                log(f"[INFO] Position monitor: ON — checking every {MONITOR_INTERVAL}s, "
                    f"closing at +{TAKE_PROFIT_ROE_PCT:g}% / "
                    f"-{STOP_LOSS_MARGIN_PCT:g}% ROE (SL capped before liquidation)")
            elif trading_active() and trader is not None:
                log("[INFO] Position monitor: OFF — exchange TP/SL brackets remain active")

            while True:
                now = time.time()
                await asyncio.gather(
                    *(scan_symbol(ex, session, sym, state, sem, now, trader) for ex, sym in pairs)
                )
                save_state(state)

                if once:
                    break
                log(f"[INFO] Scan complete. Sleeping {SCAN_INTERVAL}s ...")
                await asyncio.sleep(SCAN_INTERVAL)
    finally:
        if monitor_task is not None:
            monitor_task.cancel()
            try:
                await monitor_task
            except asyncio.CancelledError:
                pass
        await asyncio.gather(*(ex.close() for ex in exchanges))


# --------------------------------------------------------------------------- #
# BACKTEST                                                                     #
# --------------------------------------------------------------------------- #
IND_COLUMNS = ["rsi", "upper", "middle", "lower", "price",
               "buy", "sell", "above_middle", "below_middle"]


def signal_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Vectorized RSI + Bollinger columns for one timeframe."""
    closes = df["close"].to_numpy(dtype=float)
    rsi = wilder_rsi(closes, RSI_PERIOD)
    upper, middle, lower = bollinger(closes, BB_PERIOD, BB_STD)
    out = df[["open", "high", "low", "close"]].copy()
    out["rsi"] = rsi
    out["upper"] = upper
    out["middle"] = middle
    out["lower"] = lower
    out["price"] = closes
    out["buy"] = (closes <= lower) & (rsi <= RSI_OVERSOLD)
    out["sell"] = (closes >= upper) & (rsi >= RSI_OVERBOUGHT)
    out["above_middle"] = closes > middle
    out["below_middle"] = closes < middle
    return out


def prepare_backtest_frame(df15: pd.DataFrame, df4: pd.DataFrame) -> pd.DataFrame:
    """Align 4h signals onto 15m bars using only 4h candles already closed."""
    f15 = signal_frame(df15).rename(columns={c: f"{c}_15m" for c in IND_COLUMNS})
    f4 = signal_frame(df4)[IND_COLUMNS].rename(columns={c: f"{c}_4h" for c in IND_COLUMNS})

    # A 4h candle (open time t) is only known at t + 4h. Shifting its index to
    # the close time and using a backward as-of join prevents lookahead bias.
    f4.index = f4.index + pd.Timedelta(milliseconds=TF_MS.get("4h", 14_400_000))
    merged = pd.merge_asof(
        f15.sort_index(), f4.sort_index(),
        left_index=True, right_index=True, direction="backward",
    )
    return merged.dropna(subset=["rsi_4h"]).copy()


def combined_directions(df: pd.DataFrame) -> pd.Series:
    b15, s15 = df["buy_15m"], df["sell_15m"]
    b4, s4 = df["buy_4h"], df["sell_4h"]
    if SIGNAL_MODE == "both":
        buy, sell = b15 & b4, s15 & s4
    elif SIGNAL_MODE == "either":
        buy, sell = b15 | b4, s15 | s4
    else:  # trend: 15m trigger, 4h trend confirmation
        buy = b15 & df["below_middle_4h"] & (df["rsi_4h"] < 50)
        sell = s15 & df["above_middle_4h"] & (df["rsi_4h"] > 50)
    out = pd.Series("", index=df.index, dtype=object)
    out[buy] = "BUY"
    out[sell] = "SELL"
    return out


def simulate_trades(df: pd.DataFrame, symbol: str) -> tuple[list[dict], list[float]]:
    """Long on BUY, short on SELL. Signals execute at the next bar's open."""
    fee, slip = BACKTEST_FEE, BACKTEST_SLIPPAGE
    trades: list[dict] = []
    equity, curve = 1.0, [1.0]
    position = None
    pending = None
    cooldown = -1
    n = len(df)
    idx = df.index
    warmup = max(RSI_PERIOD, BB_PERIOD) + 2

    def close_trade(exit_price: float, i: int, reason: str) -> None:
        nonlocal equity, position, cooldown
        if position is None:
            return
        p = position
        ret = (exit_price - p["entry"]) / p["entry"]
        if p["side"] == "SHORT":
            ret = -ret
        net = ret - 2 * fee
        equity *= (1 + net)
        trades.append({
            "symbol": symbol,
            "side": p["side"],
            "entry_time": str(p["ts"]),
            "entry": round(p["entry"], 8),
            "exit_time": str(idx[i]),
            "exit": round(exit_price, 8),
            "pnl_pct": round(net * 100, 3),
            "bars": i - p["i"],
            "reason": reason,
        })
        cooldown = i + BACKTEST_COOLDOWN_BARS
        position = None

    for i in range(n):
        row = df.iloc[i]
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])

        # Execute orders queued on the previous bar at this bar's open.
        if pending:
            action, value = pending
            if action == "ENTER" and position is None:
                side = value
                px = o * (1 + slip) if side == "LONG" else o * (1 - slip)
                position = {"side": side, "entry": px, "i": i, "ts": idx[i]}
            elif action == "EXIT" and position is not None:
                px = o * (1 - slip) if position["side"] == "LONG" else o * (1 + slip)
                close_trade(px, i, value)
            pending = None

        # Intrabar risk management.
        if position is not None:
            side = position["side"]
            stop = position["entry"] * (1 - BACKTEST_STOP_LOSS if side == "LONG"
                                        else 1 + BACKTEST_STOP_LOSS)
            target = float(row["middle_15m"])
            if side == "LONG":
                if l <= stop:
                    close_trade(stop * (1 - slip), i, "stop_loss")
                elif BACKTEST_EXIT_AT_MIDDLE and h >= target:
                    close_trade(max(target, c) * (1 - slip), i, "middle_band")
            else:
                if h >= stop:
                    close_trade(stop * (1 + slip), i, "stop_loss")
                elif BACKTEST_EXIT_AT_MIDDLE and l <= target:
                    close_trade(min(target, c) * (1 + slip), i, "middle_band")
            if position is not None and i - position["i"] >= BACKTEST_MAX_HOLD_BARS:
                close_trade(c * (1 - slip if side == "LONG" else 1 + slip), i, "max_hold")

        # Evaluate signal at close and queue it for the next bar.
        if i >= warmup and i < n - 1:
            d = row["direction"]
            if position is None:
                if d in ("BUY", "SELL") and i > cooldown:
                    pending = ("ENTER", "LONG" if d == "BUY" else "SHORT")
            elif (d == "SELL" and position["side"] == "LONG") or \
                 (d == "BUY" and position["side"] == "SHORT"):
                pending = ("EXIT", "opposite_signal")
        curve.append(equity)

    if position is not None:
        close_trade(float(df.iloc[-1]["close"]), n - 1, "end_of_data")
        curve[-1] = equity
    return trades, curve


def max_drawdown(curve: list[float]) -> float:
    peak, worst = curve[0], 0.0
    for v in curve:
        peak = max(peak, v)
        if peak > 0:
            worst = max(worst, (peak - v) / peak)
    return worst


async def fetch_ohlcv_history(exchange, symbol: str, tf: str, total: int) -> list:
    """Paginate `fetch_ohlcv` to get `total` candles (Binance caps at 1000/request)."""
    out: list = []
    since = None
    while len(out) < total:
        want = min(1000, total - len(out))
        batch = None
        for attempt in range(3):
            try:
                batch = await exchange.fetch_ohlcv(symbol, tf, since=since, limit=want)
                break
            except Exception as exc:  # noqa: BLE001
                if attempt == 2:
                    raise RuntimeError(f"{symbol} {tf}: {exc}") from exc
                await asyncio.sleep(1 + attempt)
        if not batch:
            break
        out.extend(batch)
        if len(batch) < want:
            break
        since = batch[-1][0] + 1
    if out and int(out[-1][0]) + timeframe_ms(exchange, tf) > int(time.time() * 1000):
        out = out[:-1]
    return out[:total]


def symbol_matches(symbol: str, wanted: set[str]) -> bool:
    """Accept 'BTC/USDT:USDT', 'BTC/USDT' or 'BTCUSDT' from the CLI."""
    if symbol.upper() in wanted:
        return True
    pair = symbol.split(":")[0].upper()  # drop the settlement suffix
    return pair in wanted or pair.replace("/", "") in wanted


def print_report(results: list[tuple[str, list[dict], list[float]]]) -> dict:
    trades = [t for _, ts, _ in results for t in ts]
    log("=" * 68)
    log(f"BACKTEST RESULTS  |  {len(results)} symbols  |  {SIGNAL_MODE} mode  |  15m + 4h")
    log("=" * 68)
    if not trades:
        log("[WARN] No trades generated. Try SIGNAL_MODE='either' or lower RSI thresholds.")
        return {"symbols": len(results), "trades": 0}

    wins = [t for t in trades if t["pnl_pct"] > 0]
    losses = [t for t in trades if t["pnl_pct"] <= 0]
    gross_win = sum(t["pnl_pct"] for t in wins)
    gross_loss = abs(sum(t["pnl_pct"] for t in losses))
    min_len = min(len(c) for _, _, c in results)
    portfolio = [sum(c[i] for _, _, c in results) / len(results) for i in range(min_len)]
    total_return = (portfolio[-1] - 1) * 100

    log(f"Trades:          {len(trades)}  (long {sum(t['side']=='LONG' for t in trades)}, "
          f"short {sum(t['side']=='SHORT' for t in trades)})")
    log(f"Win rate:        {len(wins) / len(trades) * 100:.1f}%")
    log(f"Avg trade:       {sum(t['pnl_pct'] for t in trades) / len(trades):+.3f}%")
    log(f"Profit factor:   {gross_win / gross_loss if gross_loss else float('inf'):.2f}")
    log(f"Best / worst:    {max(t['pnl_pct'] for t in trades):+.2f}% / "
          f"{min(t['pnl_pct'] for t in trades):+.2f}%")
    log(f"Avg hold:        {sum(t['bars'] for t in trades) / len(trades):.1f} bars "
          f"({sum(t['bars'] for t in trades) / len(trades) * 0.25:.1f}h)")
    log(f"Portfolio return: {total_return:+.2f}%   Max drawdown: {max_drawdown(portfolio) * 100:.2f}%")
    log(f"Fees/slippage:   {BACKTEST_FEE:.4f}/{BACKTEST_SLIPPAGE:.4f} per side, "
          f"stop {BACKTEST_STOP_LOSS * 100:.1f}%, max hold {BACKTEST_MAX_HOLD_BARS} bars")

    by_reason: dict[str, list[float]] = {}
    for t in trades:
        by_reason.setdefault(t["reason"], []).append(t["pnl_pct"])
    log("Exits by reason:")
    for reason, pnls in sorted(by_reason.items()):
        log(f"  {reason:<18} n={len(pnls):<5} avg={sum(pnls)/len(pnls):+.3f}%")

    log("Top symbols by net PnL:")
    for sym, ts, _ in sorted(results, key=lambda r: sum(t["pnl_pct"] for t in r[1]), reverse=True)[:10]:
        s = sum(t["pnl_pct"] for t in ts)
        log(f"  {sym:<18} trades={len(ts):<4} pnl={s:+.2f}%")

    return {
        "symbols": len(results),
        "trades": len(trades),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 2),
        "avg_trade_pct": round(sum(t["pnl_pct"] for t in trades) / len(trades), 4),
        "profit_factor": round(gross_win / gross_loss, 3) if gross_loss else None,
        "portfolio_return_pct": round(total_return, 3),
        "max_drawdown_pct": round(max_drawdown(portfolio) * 100, 3),
        "trades_detail": trades,
    }


async def run_backtest(bars: int, symbols: list[str] | None = None,
                       limit: int | None = None, out: str | None = None,
                       allowed: set[str] | None = None) -> None:
    exchanges = await build_exchanges()
    try:
        pairs = await collect_symbols(exchanges)
        update_coin_list_file(pairs)  # always refresh the coin list before backtesting
        if allowed:
            refreshed = load_coin_list()
            if refreshed is not None:
                allowed = refreshed
            pairs = [(ex, s) for ex, s in pairs if symbol_matches(s, allowed)]
        if symbols:
            wanted = {s.strip().upper().replace("-", "/") for s in symbols}
            pairs = [(ex, s) for ex, s in pairs if symbol_matches(s, wanted)]
        if limit:
            pairs = pairs[:limit]
        if not pairs:
            log("[WARN] No matching futures symbols found.")
            return

        log_scanning_coins(pairs)
        log(f"[INFO] Backtesting {len(pairs)} symbols, {bars} x 15m bars "
              f"(~{bars * 0.25 / 24:.1f} days), mode={SIGNAL_MODE} ...")
        sem = asyncio.Semaphore(CONCURRENCY)
        done = {"n": 0}

        async def one(exchange, symbol: str):
            async with sem:
                try:
                    rows15 = await fetch_ohlcv_history(exchange, symbol, "15m", bars)
                    rows4 = await fetch_ohlcv_history(exchange, symbol, "4h", bars // 16 + 60)
                    if len(rows15) < bars * 0.9 or len(rows4) < 30:
                        return None
                    frame = prepare_backtest_frame(to_frame(rows15), to_frame(rows4))
                    if frame.empty:
                        return None
                    frame["direction"] = combined_directions(frame)
                    result = (symbol, *simulate_trades(frame, symbol))
                    done["n"] += 1
                    if done["n"] % 50 == 0:
                        log(f"[INFO] {done['n']}/{len(pairs)} done")
                    return result
                except Exception as exc:  # noqa: BLE001
                    log(f"[WARN] {symbol}: {type(exc).__name__}: {exc}")
                    return None

        results = [r for r in await asyncio.gather(*(one(ex, s) for ex, s in pairs)) if r]
    finally:
        await asyncio.gather(*(ex.close() for ex in exchanges))

    report = print_report(results)
    if out:
        Path(out).write_text(json.dumps(report, indent=2))
        log(f"[INFO] Report written to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="scan once and exit")
    parser.add_argument("--backtest", action="store_true", help="run historical backtest and exit")
    parser.add_argument("--bars", type=int, default=BACKTEST_BARS_15M,
                        help="number of 15m bars per symbol in the backtest")
    parser.add_argument("--symbols", nargs="+", default=None,
                        help="only backtest these symbols, e.g. BTC/USDT ETH/USDT")
    parser.add_argument("--limit", type=int, default=None, help="max symbols to backtest")
    parser.add_argument("--out", default=None, help="write backtest report to this JSON file")
    parser.add_argument("--from-file", action="store_true",
                        help="only scan symbols listed in future_coins.txt")
    parser.add_argument("--write-coins", action="store_true",
                        help="refresh future_coins.txt from Binance and exit")
    parser.add_argument("--live", action="store_true",
                        help="use LIVE Binance futures instead of TESTNET (demo)")
    args = parser.parse_args()
    if args.live:
        USE_TESTNET = False
        BINANCE_MODE = "live"
    log("=" * 70)
    log(f"[INFO] STARTUP — crypto-scan @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log(f"[INFO] Binance mode: {'DEMO TRADING (demo.binance.com)' if USE_TESTNET else 'LIVE'}")
    log(f"[INFO] Binance API key: {'configured' if active_credentials()[0] else 'not configured'}")
    if trading_active():
        log(f"[INFO] Trading: ON — margin {MARGIN_PCT:g}% of balance, {LEVERAGE}x isolated, "
            f"TP +{TAKE_PROFIT_ROE_PCT:g}% ROE, SL -{STOP_LOSS_MARGIN_PCT:g}% of margin, "
            f"max {MAX_OPEN_POSITIONS} positions / {MAX_TOTAL_MARGIN_PCT:g}% margin, "
            f"{TRADING_QUOTE}-margined only")
    else:
        log("[INFO] Trading: OFF — alerts only")
    log("=" * 70)
    if args.write_coins:
        asyncio.run(write_coin_list())
        raise SystemExit(0)
    allowed = load_coin_list() if args.from_file else None
    if args.from_file and allowed is None:
        raise SystemExit(f"[ERROR] {COIN_LIST_FILE} not found.")
    try:
        if args.backtest:
            asyncio.run(run_backtest(args.bars, args.symbols, args.limit, args.out, allowed))
        else:
            asyncio.run(run(once=args.once, allowed=allowed))
    except KeyboardInterrupt:
        log("[INFO] Stopped.")
