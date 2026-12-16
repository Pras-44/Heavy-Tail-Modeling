import math
import numpy as np


def solve_tsallis(centers, density, counts, gamma=-1.0, fixed_q=None, fixed_w_min=750.0):
    """Fits P(W) = A * [1 + (q - 1) * phi * (W - W_min)^(1 - gamma)]^(-1 / (q - 1)) over W >= W_min."""
    w_min = float(centers[np.argmax(density)]) if fixed_w_min is None else float(fixed_w_min)
    mask = (centers >= w_min) & (counts >= 3)
    if np.sum(mask) < 4:
        mask = centers >= w_min

    w_fit, log_p = centers[mask], np.log(density[mask])
    dw = w_fit - w_min
    anchor = float(np.median(dw[dw > 0])) if np.any(dw > 0) else 1.0
    coord_scale = anchor ** (1.0 - gamma)
    u_fit = (dw ** (1.0 - gamma)) / coord_scale

    if fixed_q is None:
        q_grid = np.concatenate([np.linspace(0.75, 0.995, 30), np.linspace(1.005, 2.95, 140)])
        phi_grid = np.logspace(-3.0, 2.0, 140)
    else:
        q_grid = np.array([float(fixed_q)], dtype=np.float64)
        phi_grid = np.logspace(-4.0, 3.0, 500)

    q_c, phi_c = q_grid[:, None, None], phi_grid[None, :, None]
    u_r, lp_r = u_fit[None, None, :], log_p[None, None, :]

    bracket = 1.0 + (q_c - 1.0) * phi_c * u_r
    valid = np.all(bracket > 1e-12, axis=-1)
    shape = np.where(valid[..., None], -np.log(np.maximum(bracket, 1e-12)) / (q_c - 1.0), 0.0)
    log_a = np.mean(lp_r - shape, axis=-1, keepdims=True)  # Project out log(A) analytically for each (q, phi) pair to reduce 3D search to 2D
    mse = np.where(valid, np.mean((lp_r - (log_a + shape)) ** 2, axis=-1), np.nan)

    i, j = np.unravel_index(np.nanargmin(mse), mse.shape)
    q = float(q_grid[i])
    phi = float(phi_grid[j]) / coord_scale
    scale_a = float(np.exp(log_a[i, j, 0]))
    r_sq = 1.0 - (float(mse[i, j]) * len(log_p)) / float(np.sum((log_p - np.mean(log_p)) ** 2))

    beta = (1.0 - gamma) / (q - 1.0) if q > 1.01 else np.nan
    nu = beta - 1.0 if beta > 1.0 else np.nan
    return q, phi, beta, nu, w_min, r_sq, scale_a


def fit_q_gaussian_mle(returns):
    """ MLE for a centered two-sided q-Gaussian (gamma = -1) on returns r_t."""
    mu = float(np.median(returns))
    x = returns - mu
    x2 = x ** 2

    q_grid = np.linspace(1.01, 2.50, 150)
    qm1 = q_grid - 1.0

    # Vectorized bisection for exact 1D MLE phi(q) across all q_grid values
    lo = np.full_like(q_grid, 1e-12)
    hi = np.full_like(q_grid, 1e12)
    for _ in range(70):
        mid = np.sqrt(lo * hi)
        u = qm1[:, None] * mid[:, None] * x2[None, :]
        score = np.mean(u / (1.0 + u), axis=1)
        lo = np.where(score < 0.5 * qm1, mid, lo)
        hi = np.where(score >= 0.5 * qm1, mid, hi)

    phi_hat = np.sqrt(lo * hi)
    # Exact log-normalization via Beta(1/2, 1/(q-1) - 1/2) for the two-sided q-Gaussian
    inv_qm1 = 1.0 / qm1
    log_beta = np.array([math.lgamma(0.5) + math.lgamma(a - 0.5) - math.lgamma(a) for a in inv_qm1])
    log_a = 0.5 * np.log(qm1 * phi_hat) - log_beta

    u_opt = qm1[:, None] * phi_hat[:, None] * x2[None, :]
    log_lik = np.sum(log_a[:, None] - inv_qm1[:, None] * np.log1p(u_opt), axis=1)

    best_idx = int(np.argmax(log_lik))
    cubic_idx = int(np.argmin(np.abs(q_grid - 1.50)))

    def _pack(idx):
        q_val = float(q_grid[idx])
        beta_val = 2.0 / (q_val - 1.0)
        return {
            "mu": mu,
            "q": q_val,
            "phi": float(phi_hat[idx]),
            "scale_a": float(np.exp(log_a[idx])),
            "beta": beta_val,
            "nu": beta_val - 1.0,
            "log_lik": float(log_lik[idx]),
        }

    return _pack(best_idx), _pack(cubic_idx)


def analyze_market_returns(returns, volumes, imbalances):
    mle_fit, cubic_fit = fit_q_gaussian_mle(returns)

    # Hill tail-index estimator on top 5% of |r_t|
    abs_r = np.sort(np.abs(returns))[::-1]
    k = max(20, int(0.05 * len(abs_r)))
    nu_hill = float(1.0 / np.mean(np.log(abs_r[:k] / abs_r[k])))

    std_r = float(np.std(returns))
    kurt_excess = float(np.mean(((returns - np.mean(returns)) / std_r) ** 4) - 3.0)

    print("PHASE 2 MARKET RETURN SUMMARY (Rounds 1501–6000)")
    print("-" * 92)
    print(
        f"Return Std: {std_r:.4f} | Excess Kurtosis: {kurt_excess:.2f} | "
        f"Hill Tail Index ν_Hill (top 5%): {nu_hill:.3f}"
    )
    print(
        f"q-Gaussian MLE : q_r = {mle_fit['q']:.4f} | φ_r = {mle_fit['phi']:.3e} | "
        f"β_r = {mle_fit['beta']:.3f} | ν_r = {mle_fit['nu']:.3f} | LogLik = {mle_fit['log_lik']:.1f}"
    )
    print(
        f"Inverse-Cubic  : q_r = {cubic_fit['q']:.4f} | φ_r = {cubic_fit['phi']:.3e} | "
        f"β_r = {cubic_fit['beta']:.3f} | ν_r = {cubic_fit['nu']:.3f} | LogLik = {cubic_fit['log_lik']:.1f}"
    )
    print("-" * 92 + "\n")

    return {
        "returns": returns,
        "volumes": volumes,
        "imbalances": imbalances,
        "mle_fit": mle_fit,
        "cubic_fit": cubic_fit,
        "nu_hill": nu_hill,
        "kurt_excess": kurt_excess,
    }


def compute_log_histogram(wealth, num_bins=160):
    bins = np.logspace(np.log10(max(1e-2, wealth.min() * 0.8)), np.log10(wealth.max() * 1.25), num_bins)
    counts, edges = np.histogram(wealth, bins=bins)
    # Use geometric means for bin centers so power-law densities align cleanly on log-log axes
    centers = np.sqrt(edges[:-1] * edges[1:])
    density = counts / (len(wealth) * np.diff(edges))
    v = counts > 0
    return centers[v], density[v], counts[v]


def run_scaling_simulation(
    num_agents=150000,
    initial_wealth=750.0,
    gamma=-1.0,
    fixed_q_values=(1.25, 1.67, 2.0),
    seed=42,
):
    rng = np.random.default_rng(seed)
    half = num_agents // 2
    wealth = np.full(num_agents, initial_wealth, dtype=np.float64)
    epochs = {100, 500, 1500, 3000, 6000}
    history = {}

    # Phase 1: Unleveraged additive noise trading with strict $0.10 floor (Rounds 1–1500)
    for r in range(1, 1501):
        idx = rng.permutation(num_agents)
        g1, g2 = idx[:half], idx[half : 2 * half]
        flips = rng.choice((-1.0, 1.0), size=half)

        avail1 = np.maximum(0.0, wealth[g1] - 0.1)
        avail2 = np.maximum(0.0, wealth[g2] - 0.1)

        transfer = np.where(flips == 1.0, np.minimum(2.0, avail2), -np.minimum(2.0, avail1))
        wealth[g1] += transfer
        wealth[g2] -= transfer

        if r in epochs:
            history[r] = wealth.copy()

    # Phase 2: Multiplicative Capital Market Regime (Rounds 1501–6000)
    pos_frac = 0.60   # Traders deploy 60% of their equity per round
    sigma = 0.04      # 4.0% baseline asset volatility per round
    toxicity = 0.015  # Adverse selection: price impact from net order imbalance

    n_market_rounds = 4500
    market_returns = np.empty(n_market_rounds, dtype=np.float64)
    market_volumes = np.empty(n_market_rounds, dtype=np.float64)
    market_imbalances = np.empty(n_market_rounds, dtype=np.float64)

    for r in range(1501, 6001):
        sides = rng.choice((-1.0, 1.0), size=num_agents)
        raw_notional = wealth * pos_frac
        notional = np.where(raw_notional > 0.01, raw_notional, 0.0)

        signed_flow = sides * notional
        total_vol = float(np.sum(notional))
        net_imbalance = float(np.sum(signed_flow)) / max(total_vol, 1e-12)

        asset_return = float(np.clip(rng.normal(0.0, sigma) + toxicity * net_imbalance, -0.95, 0.95))

        step_idx = r - 1501
        market_returns[step_idx] = asset_return
        market_volumes[step_idx] = total_vol
        market_imbalances[step_idx] = net_imbalance

        # Cap single-round loss at equity above $0.01
        raw_pnl = signed_flow * asset_return
        max_loss = np.maximum(0.0, wealth - 0.01)
        trader_pnl = np.maximum(raw_pnl, -max_loss)

        wealth += trader_pnl

        if r in epochs:
            history[r] = wealth.copy()

    header = (
        f"{'ROUND':<7} | {'FIT MODE':<10} | {'W_min ($)':<9} | {'TSALLIS q':<9} | "
        f"{'STIFFNESS φ':<11} | {'PARETO β':<9} | {'STUD-t ν':<9} | {'LOG R²':<7}"
    )
    print(f"\n{'=' * len(header)}\n{header}\n{'=' * len(header)}")

    results = []
    for ep in sorted(history):
        w_mat = history[ep]
        centers, density, counts = compute_log_histogram(w_mat)

        q_targets = [None] if ep <= 1500 else list(fixed_q_values)
        for fq in q_targets:
            q, phi, beta, nu, w_min, r_sq, scale_a = solve_tsallis(
                centers,
                density,
                counts,
                gamma=gamma,
                fixed_q=fq,
                fixed_w_min=initial_wealth,
            )
            mode_lbl = "Fit q, φ" if fq is None else "Fixed q"
            b_s = f"{beta:.3f}" if not np.isnan(beta) else "N/A (q≈1)"
            n_s = f"{nu:.3f}" if not np.isnan(nu) else "N/A"
            print(
                f"{ep:<7} | {mode_lbl:<10} | {w_min:<9.2f} | {q:<9.4f} | "
                f"{phi:<11.3e} | {b_s:<9} | {n_s:<9} | {r_sq:<7.4f}"
            )
            results.append(
                {
                    "epoch": ep,
                    "mode": mode_lbl,
                    "w_min": w_min,
                    "q": q,
                    "phi": phi,
                    "beta": beta,
                    "nu": nu,
                    "r_squared": r_sq,
                    "scale_a": scale_a,
                }
            )

    print("=" * len(header) + "\n")
    market_stats = analyze_market_returns(market_returns, market_volumes, market_imbalances)
    return results, market_stats


if __name__ == "__main__":
    run_scaling_simulation()

#Pras Ἀπόλλων
