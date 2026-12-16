import numpy as np

from quantlab.v2.overfit import deflated_sharpe, pbo_cscv
from quantlab.v2.portfolio import TEOptimizer


def test_pbo_on_pure_noise_is_near_half():
    vals = [pbo_cscv(np.random.default_rng(k).normal(0, 0.01, (1600, 12)), 8)["pbo"] for k in range(20)]
    assert 0.35 < np.mean(vals) < 0.65


def test_pbo_low_when_one_trial_truly_better():
    rng = np.random.default_rng(1)
    M = rng.normal(0, 0.01, (1600, 10))
    M[:, 0] += 0.003
    assert pbo_cscv(M, 8)["pbo"] < 0.1


def test_deflated_sharpe_penalizes_many_trials():
    rng = np.random.default_rng(2)
    r = rng.normal(0.0005, 0.01, 2000)
    few = deflated_sharpe(r, rng.normal(0, 0.005, 2))
    many = deflated_sharpe(r, rng.normal(0, 0.02, 200))
    assert many < few


def test_optimizer_respects_beta_te_and_shorts():
    t = ["SPY", "A", "B", "C"]
    cov = np.diag([1e-4, 2e-4, 2e-4, 2e-4]) + 5e-5
    beta = np.ones(4)  # equal betas: the beta band cannot crowd out either side
    opt = TEOptimizer(t, te=0.05, max_w=0.2, beta_bounds=[0.98, 1.02],
                      long_short={"max_short_name": 0.1, "max_short_total": 0.3, "borrow_bps": 50})
    w = opt.solve(np.array([0, 0.01, -0.01, 0.002]), beta, np.full(4, 6e-4), np.array([1.0, 0, 0, 0]),
                  np.ones(4, bool), cov)
    b = np.array([1.0, 0, 0, 0])
    assert abs(w.sum() - 1) < 1e-6
    assert 0.98 - 1e-4 <= w @ beta <= 1.02 + 1e-4
    assert np.sqrt((w - b) @ cov @ (w - b) * 252) <= 0.05 + 1e-4
    assert w[1] > 0 and w[2] < 0 and w[2] >= -0.1 - 1e-6


def test_horizon_settings_match_preregistration():
    from quantlab.config import load_config
    from quantlab.lab.build import horizon_cfg, out_path
    from quantlab.v2.portfolio import _refit_every

    for h in (1, 5, 21):
        c = horizon_cfg(load_config(), h)
        assert c["model"]["label_horizon"] == c["portfolio"]["hold_horizon_days"] == c["portfolio"]["signal_halflife"] == h
    assert [_refit_every(h) for h in (1, 5, 21)] == [20, 4, 1]
    assert out_path(5).name == "lab.json" and out_path(21).name == "lab_h21.json"


def test_borrow_charge_scales_with_rebalance_interval():
    """Correction 2: the optimizer charges borrow for the h sessions a short is held."""
    from quantlab.v2.portfolio import TEOptimizer

    t = ["SPY", "A", "B"]
    ls = {"max_short_name": 0.1, "max_short_total": 0.3, "borrow_bps": 50}
    vals = []
    for h in (1, 5, 21):
        opt = TEOptimizer(t, te=0.05, max_w=0.2, beta_bounds=[0.9, 1.1], long_short=ls, hold_days=h)
        opt.wl.value, opt.ws.value = np.zeros(3), np.array([0.0, 0.1, 0.0])
        for p, v in ((opt.alpha, np.zeros(3)), (opt.cost, np.zeros(3)), (opt.w0, opt.w.value)):
            p.value = v
        vals.append(-float(opt.prob.objective.value))
    assert np.allclose(vals, [0.005 / 252 * h * 0.1 for h in (1, 5, 21)])
