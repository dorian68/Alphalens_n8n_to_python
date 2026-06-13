from datetime import datetime, timedelta, timezone
from typing import Optional

import backtest_module as bm


def _make_bars(count: int = 40, start: Optional[datetime] = None):
    start_ts = start or datetime(2020, 1, 1, tzinfo=timezone.utc)
    bars = []
    price = 100.0
    for i in range(count):
        ts = start_ts + timedelta(hours=i)
        drift = 0.2 if i % 2 == 0 else -0.1
        open_p = price
        high = price + 0.5
        low = price - 0.5
        close = price + drift
        bars.append(
            bm.Bar(
                ts=ts,
                open=open_p,
                high=high,
                low=low,
                close=close,
                volume=1.0,
            )
        )
        price = close
    return bars


def test_backtest_metrics_block_present(tmp_path):
    parser = bm.build_arg_parser()
    args = parser.parse_args(
        [
            "--symbol",
            "TEST/USD",
            "--timeframe",
            "1h",
            "--gen-mode",
            "simple",
            "--forecast-mode",
            "off",
            "--horizons",
            "3",
            "--warmup-bars",
            "5",
            "--decision-every",
            "2",
            "--max-hold-bars",
            "3",
        ]
    )
    args.cache_dir = str(tmp_path / "cache")
    args.trades_json = ""
    args.trades_csv = ""
    args.record_runs = 0
    args.runs_dir = str(tmp_path / "runs")
    args.sizing_mode = "none"

    bars = _make_bars(40)
    trades, summary = bm._run_backtest_core(bars, args, write_outputs=False, record_runs=False)

    assert "metrics" in summary
    assert summary["metrics"]["n_trades"] == len(trades)


def _make_trade(pnl: float, entry_time: datetime, hold_hours: int = 1, r_multiple=None):
    return bm.TradeResult(
        as_of=entry_time,
        entry_time=entry_time,
        exit_time=entry_time + timedelta(hours=hold_hours),
        direction="long",
        entry=100.0,
        stop=95.0,
        take_profit=110.0,
        exit_price=100.0 + pnl,
        pnl=pnl,
        r_multiple=r_multiple,
        outcome="tp" if pnl > 0 else "sl",
        bars_held=hold_hours,
    )


def test_metrics_known_values():
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=365.25)
    trades = [
        _make_trade(100.0, start),
        _make_trade(-50.0, start + timedelta(days=10)),
        _make_trade(900.0, start + timedelta(days=20)),
    ]
    m = bm.compute_backtest_metrics(
        trades,
        initial_capital=100.0,
        backtest_start=start,
        backtest_end=end,
    )
    assert m["n_trades"] == 3
    assert m["win_rate"] == round(2 / 3, 6)
    assert m["net_pnl"] == 950.0
    assert m["gross_profit"] == 1000.0
    assert m["gross_loss"] == 50.0
    assert m["profit_factor"] == 20.0
    # Equity path: 100 -> 200 -> 150 -> 1050. The drawdown is 50 against a
    # prevailing peak of 200 => 25%, NOT 50/1050 (the old final-peak bug).
    assert m["max_drawdown"] == 50.0
    assert m["max_drawdown_pct"] == 0.25
    # Capital-based extras
    assert m["total_return_pct"] == 9.5
    assert abs(m["cagr"] - 9.5) < 1e-6  # exactly one year => cagr == total return
    assert m["trades_per_year"] == 3.0


def test_sortino_uses_downside_deviation():
    import math
    start = datetime(2020, 1, 1, tzinfo=timezone.utc)
    end = start + timedelta(days=365.25)
    trades = [
        _make_trade(50.0, start),
        _make_trade(-50.0, start + timedelta(days=5)),
    ]
    m = bm.compute_backtest_metrics(
        trades,
        initial_capital=1000.0,
        backtest_start=start,
        backtest_end=end,
    )
    # returns: 50/1000 = 0.05 then -50/1050
    r1 = 0.05
    r2 = -50.0 / 1050.0
    mean_ret = (r1 + r2) / 2.0
    downside = math.sqrt((min(r1, 0.0) ** 2 + min(r2, 0.0) ** 2) / 2.0)
    assert abs(m["sortino"] - mean_ret / downside) < 1e-6
    # annualization: 2 trades over exactly one year
    assert abs(m["sharpe_annual"] - m["sharpe"] * math.sqrt(2.0)) < 1e-6


def _bar(ts, open_p, high, low, close):
    return bm.Bar(ts=ts, open=open_p, high=high, low=low, close=close, volume=1.0)


def _ts(i):
    return datetime(2020, 1, 1, tzinfo=timezone.utc) + timedelta(hours=i)


def test_r_multiple_uses_initial_risk_after_trailing():
    # Long from 100, initial stop 95 (risk = 5). Price runs to 110, the
    # trailing stop moves to 106.25, then price falls and the trail is hit.
    # The exit is a profit: R must be +1.25, not sign-flipped by the moved stop.
    bars = [
        _bar(_ts(0), 100.0, 100.5, 99.5, 100.0),   # decision bar
        _bar(_ts(1), 100.0, 104.0, 99.0, 103.0),
        _bar(_ts(2), 103.0, 110.0, 101.0, 109.0),
        _bar(_ts(3), 109.0, 109.0, 106.0, 107.0),
    ]
    trade = bm.TradeSetup(direction="long", entry=100.0, stop=95.0, take_profits=[120.0])
    result = bm.simulate_trade(
        bars,
        entry_idx=0,
        trade=trade,
        max_hold_bars=10,
        fill_policy="sl_first",
        entry_mode="next_open",
        management={"breakeven_r": 0.5, "trail_r": 0.75},
    )
    assert result is not None
    assert result.outcome == "sl"
    assert abs(result.exit_price - 106.25) < 1e-9
    assert abs(result.pnl - 6.25) < 1e-9
    assert abs(result.r_multiple - 1.25) < 1e-9


def test_limit_fill_bar_tp_needs_close_confirmation():
    # Limit buy at 100. On the fill bar the high (112) exceeds the TP (110)
    # but the close (101) does not confirm: that extreme may have printed
    # before the entry was touched, so it must NOT count as a TP.
    bars = [
        _bar(_ts(0), 105.0, 106.0, 104.0, 105.0),  # decision bar
        _bar(_ts(1), 105.0, 112.0, 99.0, 101.0),   # fill bar (low touches 100)
        _bar(_ts(2), 101.0, 103.0, 95.5, 96.0),
    ]
    trade = bm.TradeSetup(direction="long", entry=100.0, stop=90.0, take_profits=[110.0])
    result = bm.simulate_trade(
        bars,
        entry_idx=0,
        trade=trade,
        max_hold_bars=2,
        fill_policy="sl_first",
        entry_mode="limit_window",
        entry_expiry_bars=2,
    )
    assert result is not None
    assert result.outcome == "timeout"
    assert result.exit_price == 96.0

    # Same setup but the close confirms beyond the TP -> TP is legitimate.
    bars_confirmed = [
        _bar(_ts(0), 105.0, 106.0, 104.0, 105.0),
        _bar(_ts(1), 105.0, 112.0, 99.0, 111.0),
    ]
    result2 = bm.simulate_trade(
        bars_confirmed,
        entry_idx=0,
        trade=trade,
        max_hold_bars=2,
        fill_policy="sl_first",
        entry_mode="limit_window",
        entry_expiry_bars=2,
    )
    assert result2 is not None
    assert result2.outcome == "tp"


def test_transaction_costs_reduce_pnl():
    bars = [
        _bar(_ts(0), 100.0, 100.5, 99.5, 100.0),
        _bar(_ts(1), 100.0, 106.0, 99.0, 105.0),   # TP 105 hit
    ]
    trade = bm.TradeSetup(direction="long", entry=100.0, stop=95.0, take_profits=[105.0])
    result = bm.simulate_trade(
        bars,
        entry_idx=0,
        trade=trade,
        max_hold_bars=5,
        fill_policy="sl_first",
        entry_mode="next_open",
        cost_per_side_frac=0.001,  # 10 bps per side
    )
    assert result is not None
    expected_pnl = 5.0 - (100.0 + 105.0) * 0.001
    assert abs(result.pnl - expected_pnl) < 1e-9
    assert abs(result.r_multiple - expected_pnl / 5.0) < 1e-9


def test_vol_target_sizing_is_annualized():
    import math
    # Synthetic bars with constant per-bar volatility.
    bars = []
    price = 100.0
    for i in range(40):
        nxt = price * (1.01 if i % 2 == 0 else 1.0 / 1.01)
        bars.append(_bar(_ts(i), price, max(price, nxt), min(price, nxt), nxt))
        price = nxt
    realized = bm._compute_realized_vol(bars, window=20)
    assert realized is not None and realized > 0
    info = bm.compute_position_size(
        sizing_mode="vol_target",
        entry_price=100.0,
        stop_price=95.0,
        capital=10000.0,
        risk_per_trade_pct=None,
        min_size=None,
        max_size=None,
        max_leverage=None,
        bars=bars,
        target_vol=0.15,
        vol_lookback=20,
        timeframe="1day",
        symbol="BTC/USD",
    )
    assert info["size"] is not None
    ann_factor = bm._bars_per_year("1day", "BTC/USD")
    expected_scale = 0.15 / (realized * math.sqrt(ann_factor))
    expected_size = (10000.0 / 100.0) * expected_scale
    assert abs(info["size"] - expected_size) < 1e-6
    # Sanity: a 15% annual target on ~19% annual realized vol must be < 1x,
    # nowhere near the ~sqrt(365) overshoot of the per-bar bug.
    assert info["leverage"] < 1.0
