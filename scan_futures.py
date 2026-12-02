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

TIMEFRAMES = ["15m", "4h"]
SIGNAL_MODE = "either"        # "both" | "either" | "trend"
RSI_PERIOD = 14
RSI_OVERSOLD = 15.0
RSI_OVERBOUGHT = 85.0
BB_PERIOD = 20
BB_STD = 2.0
CANDLE_LIMIT = 200            # enough history for indicators

SCAN_INTERVAL = 60            # seconds between full scans
CONCURRENCY = 8               # parallel symbol requests
COOLDOWN_MINUTES = 240        # suppress repeat alerts for same symbol+direction

QUOTES = {"USDT", "USDC", "BTC", "USD"}   # futures quotes to include
INCLUDE_INVERSE = True        # also scan COIN-M (inverse) futures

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
    tmp = STATE_FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(STATE_FILE)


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
# SCANNING                                                                     #
# --------------------------------------------------------------------------- #
TF_MS = {"1m": 60_000, "5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000, "1d": 86_400_000}


def timeframe_ms(exchange, tf: str) -> int:
    try:
        return int(exchange.timeframe_to_msecs(tf))
    except Exception:  # noqa: BLE001
        return TF_MS.get(tf, 900_000)


def to_frame(rows: list) -> pd.DataFrame:
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts")


async def fetch_ohlcv(exchange, symbol: str, tf: str) -> pd.DataFrame | None:
    for attempt in range(3):
        try:
            rows = await exchange.fetch_ohlcv(symbol, tf, limit=CANDLE_LIMIT)
            if not rows:
                return None
            # Drop the still-forming candle: never signal on incomplete data.
            if int(rows[-1][0]) + timeframe_ms(exchange, tf) > int(time.time() * 1000):
                rows = rows[:-1]
            if not rows:
                return None
            return pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
        except Exception as exc:  # noqa: BLE001
            if attempt == 2:
                log(f"[WARN] {symbol} {tf}: {type(exc).__name__}: {exc}")
                return None
            await asyncio.sleep(1 + attempt)
    return None


async def scan_symbol(exchange, session, symbol, state, sem, now) -> None:
    async with sem:
        signals = {}
        for tf in TIMEFRAMES:
            df = await fetch_ohlcv(exchange, symbol, tf)
            if df is None:
                return
            sig = timeframe_signal(df, tf)
            if sig is None:
                return
            signals[tf] = sig

        direction = combine(signals)
        if direction is None or not can_alert(state, symbol, direction, now):
            return

        state.setdefault(symbol, {})[direction] = now
        await send_telegram(session, format_alert(symbol, direction, signals))
        log(f"[ALERT] {direction} {symbol}")


async def build_exchanges() -> list:
    base = {"enableRateLimit": True, "timeout": 20000}
    exchanges = [ccxt.binanceusdm(base)]  # USDT-M / USDC-M linear perpetuals
    if INCLUDE_INVERSE:
        exchanges.append(ccxt.binancecoinm(dict(base)))  # COIN-M inverse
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
    """Record every coin included in this scan into scanning_logs.txt."""
    symbols = sorted({s for _, s in pairs})
    log(f"[INFO] Coins in this scan ({len(symbols)}):")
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
    try:
        pairs = await collect_symbols(exchanges)
        update_coin_list_file(pairs)  # always refresh the coin list before scanning
        if allowed:
            refreshed = load_coin_list()
            if refreshed is not None:
                allowed = refreshed
            pairs = [(ex, s) for ex, s in pairs if symbol_matches(s, allowed)]
        log_scanning_coins(pairs)
        log(f"[INFO] Scanning {len(pairs)} futures symbols on {', '.join(TIMEFRAMES)}")

        state = load_state()
        sem = asyncio.Semaphore(CONCURRENCY)

        async with aiohttp.ClientSession() as session:
            while True:
                now = time.time()
                await asyncio.gather(
                    *(scan_symbol(ex, session, sym, state, sem, now) for ex, sym in pairs)
                )
                save_state(state)

                if once:
                    break
                log(f"[INFO] Scan complete. Sleeping {SCAN_INTERVAL}s ...")
                await asyncio.sleep(SCAN_INTERVAL)
    finally:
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
    args = parser.parse_args()
    log("=" * 70)
    log(f"[INFO] STARTUP — crypto-scan @ {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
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
