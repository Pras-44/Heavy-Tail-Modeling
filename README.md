# Heavy-Tail Modeling & Kinetic Market Simulation

Simulation of 150,000 trading agents across 6,000 rounds tracking how wealth and returns shift from Gaussian diffusion ($q \approx 1$) to Pareto power-law tails ($q > 1$). Includes a vectorized solver for generalized Tsallis $q$-distributions alongside profile MLE and Hill tail-index estimators for the simulated returns.

Interactive plots and full derivations are up at [aestheticentropy.com](https://aestheticentropy.com).

## Simulation Setup

* **Rounds 1–1,500 (Additive trading):** Agents start with $`\$750`$ and execute random pairwise $`\pm \$2`$ transfers (floored at $`\$0.10`$). transfers (floored at $\$0.10$). The wealth distribution relaxes into an exponential equilibrium ($q \approx 1$).
* **Rounds 1,501–6,000 (Multiplicative market):** Agents allocate $60\%$ of their equity each round into a shared risky asset. Round returns combine Gaussian noise ($\sigma = 4\%$) with price impact from net order imbalance (`toxicity = 0.015`), generating heavy-tailed returns and Pareto wealth condensation ($q > 1$).

## Estimation & Methods

Above $W \ge W_{\min}$, wealth density is modeled using a generalized Tsallis $q$-distribution:

$$P(W) = A \left[1 + (q - 1)\phi(W - W_{\min})^{1-\gamma}\right]^{-\frac{1}{q-1}}$$

For $q > 1$, the upper tail decays as a power law with Pareto exponent $\beta = \frac{1 - \gamma}{q - 1}$ and Student-$`t`$ degrees of freedom $\nu = \beta - 1$.

* `solve_tsallis`: Searches a $170 \times 140$ grid ($23{,}800$ $(q, \phi)$ pairs) in log-density space using median coordinate rescaling and an analytical projection for $\ln A$ to prevent numerical blowup near $q \to 1$.
* `fit_q_gaussian_mle` & `analyze_market_returns`: Runs a 70-step vectorized bisection for the profile MLE $\hat{\phi}(q)$ of a two-sided $q$-Gaussian ($\gamma = -1$) on Phase 2 returns, comparing it against a top-5% Hill estimator ($\nu_{\text{Hill}}$) and the inverse-cubic return law ($q = 1.50, \nu = 3.00$).

## Usage

```bash
pip install numpy
python simulation.py
