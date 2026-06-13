import backtest_module as bm


# Long from entry=100. Hand-computed EVs (no costs):
#   A: p=0.60, tp=104, sl=98  -> EV = 0.6*4 - 0.4*2  = 1.60
#   B: p=0.75, tp=102, sl=98  -> EV = 0.75*2 - 0.25*2 = 1.00
#   C: p=0.45, tp=110, sl=97  -> EV = 0.45*10 - 0.55*3 = 2.85
CELL_A = {"target_prob": 0.60, "sl_sigma": 1.0, "tp_price": 104.0, "sl_price": 98.0}
CELL_B = {"target_prob": 0.75, "sl_sigma": 1.0, "tp_price": 102.0, "sl_price": 98.0}
CELL_C = {"target_prob": 0.45, "sl_sigma": 1.5, "tp_price": 110.0, "sl_price": 97.0}

SURFACE = {"status": "ok", "surface": {"grid": [CELL_A, CELL_B, CELL_C]}}


def test_moderate_picks_max_ev_above_prob_constraint():
    # moderate requires p >= 0.55: C (highest EV) is excluded, A wins.
    sel = bm.select_tp_sl_from_surface(
        SURFACE, direction="long", entry=100.0, risk_appetite="moderate"
    )
    assert sel is not None
    assert abs(sel["ev"] - 1.60) < 1e-9
    assert sel["stop"] == 98.0
    assert sel["take_profit"] == 104.0
    assert sel["prob"] == 0.60


def test_aggressive_unconstrained_picks_global_max_ev():
    sel = bm.select_tp_sl_from_surface(
        SURFACE, direction="long", entry=100.0, risk_appetite="aggressive"
    )
    assert sel is not None
    assert abs(sel["ev"] - 2.85) < 1e-9
    assert sel["stop"] == 97.0
    assert sel["take_profit"] == 110.0


def test_conservative_requires_high_probability():
    sel = bm.select_tp_sl_from_surface(
        SURFACE, direction="long", entry=100.0, risk_appetite="conservative"
    )
    assert sel is not None
    assert sel["prob"] == 0.75  # only B satisfies p >= 0.70
    assert abs(sel["ev"] - 1.00) < 1e-9


def test_costs_shift_selection_and_gate():
    # 50 bps per side -> round-trip cost = 2 * 100 * 0.005 = 1.0
    # A: 0.60 ; B: 0.00 (gated out, EV must be > 0) ; C: 1.85
    sel = bm.select_tp_sl_from_surface(
        SURFACE,
        direction="long",
        entry=100.0,
        risk_appetite="conservative",
        cost_per_side_frac=0.005,
    )
    assert sel is None  # B's EV nets to exactly 0 -> rejected by the EV gate

    sel2 = bm.select_tp_sl_from_surface(
        SURFACE,
        direction="long",
        entry=100.0,
        risk_appetite="aggressive",
        cost_per_side_frac=0.005,
    )
    assert sel2 is not None
    assert abs(sel2["ev"] - 1.85) < 1e-9


def test_ev_gate_rejects_negative_expectancy_surface():
    bad = {"surface": [{"prob": 0.30, "tp_price": 101.0, "sl_price": 95.0}]}
    # EV = 0.3*1 - 0.7*5 = -3.2 -> None
    assert (
        bm.select_tp_sl_from_surface(bad, direction="long", entry=100.0, risk_appetite="aggressive")
        is None
    )


def test_distance_and_sigma_schemas():
    by_distance = {"points": [{"prob": 0.60, "tp_distance": 4.0, "sl_distance": 2.0}]}
    sel = bm.select_tp_sl_from_surface(
        by_distance, direction="short", entry=100.0, risk_appetite="moderate"
    )
    assert sel is not None
    assert sel["stop"] == 102.0  # short: stop above entry
    assert sel["take_profit"] == 96.0
    assert abs(sel["ev"] - 1.60) < 1e-9

    by_sigma = {"cells": [{"p": 0.60, "tp_sigma": 2.0, "sl_sigma": 1.0}]}
    sel2 = bm.select_tp_sl_from_surface(
        by_sigma, direction="long", entry=100.0, risk_appetite="moderate", unit=2.0
    )
    assert sel2 is not None
    assert sel2["stop"] == 98.0
    assert sel2["take_profit"] == 104.0

    # sigma-only cells without a unit are unusable -> None
    assert (
        bm.select_tp_sl_from_surface(
            by_sigma, direction="long", entry=100.0, risk_appetite="moderate", unit=None
        )
        is None
    )


def test_wrong_side_price_levels_are_skipped():
    # A "long" cell whose TP sits below the entry is malformed -> skipped.
    bad_side = {"surface": [{"prob": 0.9, "tp_price": 98.0, "sl_price": 95.0}]}
    assert (
        bm.select_tp_sl_from_surface(bad_side, direction="long", entry=100.0, risk_appetite="aggressive")
        is None
    )


def test_build_trade_prefers_surface_and_falls_back_to_atr():
    candidate = {
        "direction": "long",
        "entry": 100.0,
        "confidence": 0.6,
        "horizon_bars": 12,
        "risk_appetite": "moderate",
        "model": None,
    }
    market_features = {"atr": 2.0}

    trade = bm._build_trade_from_candidate(
        candidate,
        symbol="BTC/USD",
        timeframe="1h",
        risk_appetite="moderate",
        market_features=market_features,
        forecast_data={},
        surface_data=SURFACE,
    )
    assert trade is not None
    assert trade.sl_tp_model["method"] == "surface_ev"
    assert trade.stop == 98.0
    assert trade.take_profits[0] == 104.0
    assert abs(trade.sl_tp_model["prob_tp_before_sl"] - 0.60) < 1e-9

    # Surface with no positive-EV cell -> ATR multiplier fallback.
    bad = {"surface": [{"prob": 0.30, "tp_price": 101.0, "sl_price": 95.0}]}
    trade2 = bm._build_trade_from_candidate(
        candidate,
        symbol="BTC/USD",
        timeframe="1h",
        risk_appetite="moderate",
        market_features=market_features,
        forecast_data={},
        surface_data=bad,
    )
    assert trade2 is not None
    assert trade2.sl_tp_model["method"] == "atr"


def test_native_matrix_schema_from_engine():
    # Real schema served by alphalens_forecast/api/surface_api.py:
    # SurfaceResponse{sigma_ref, entry_price, surface: SurfacePayload{
    #   target_probs[j], sl_sigma[i], tp_sigma[i][j]}} (sigma multiples).
    # entry=100, sigma_ref=0.01 -> 1 sigma = 1.0 price unit.
    # Points (prob, tp_dist, sl_dist) and EVs:
    #   (0.5, 2.0, 1.0) -> 0.50   (0.7, 1.0, 1.0) -> 0.40
    #   (0.5, 3.0, 2.0) -> 0.50   (0.7, 1.5, 2.0) -> 0.45
    response = {
        "status": "ok",
        "surface": {
            "symbol": "BTC/USD",
            "timeframe": "1h",
            "horizon_hours": 24.0,
            "sigma_ref": 0.01,
            "atr": 1.2,
            "entry_price": 100.0,
            "methodology": "research",
            "surface": {
                "target_probs": [0.5, 0.7],
                "sl_sigma": [1.0, 2.0],
                "tp_sigma": [[2.0, 1.0], [3.0, 1.5]],
            },
        },
    }
    sel = bm.select_tp_sl_from_surface(
        response, direction="long", entry=100.0, risk_appetite="moderate"
    )
    assert sel is not None
    # moderate (p >= 0.55): best is (0.7, tp 1.5, sl 2.0) with EV 0.45
    assert abs(sel["ev"] - 0.45) < 1e-9
    assert sel["prob"] == 0.7
    assert abs(sel["stop"] - 98.0) < 1e-9
    assert abs(sel["take_profit"] - 101.5) < 1e-9

    sel2 = bm.select_tp_sl_from_surface(
        response, direction="long", entry=100.0, risk_appetite="aggressive"
    )
    assert sel2 is not None
    assert abs(sel2["ev"] - 0.50) < 1e-9
    assert abs(sel2["stop"] - 99.0) < 1e-9
    assert abs(sel2["take_profit"] - 102.0) < 1e-9


def test_trade_from_forecast_invokes_surface_provider():
    forecast_data = {
        "data": {
            "payload": {
                "horizons": [
                    {"direction": "long", "h": 12, "entry_price": 100.0, "confidence": 0.6}
                ]
            }
        }
    }
    calls = []

    def provider(direction, entry, horizon_bars):
        calls.append((direction, entry, horizon_bars))
        return SURFACE

    trade = bm.trade_from_forecast(
        forecast_data,
        symbol="BTC/USD",
        timeframe="1h",
        risk_appetite="moderate",
        market_features={"atr": 2.0},
        surface_provider=provider,
    )
    assert calls == [("long", 100.0, 12)]
    assert trade is not None
    assert trade.sl_tp_model["method"] == "surface_ev"
    assert trade.stop == 98.0
    assert trade.take_profits[0] == 104.0
