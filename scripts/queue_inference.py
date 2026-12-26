"""Queue inference from transaction timestamps.

Simulates a single-server market day with known arrival and service
rates, keeps only the departure (transaction completion) times, and
recovers the queue parameters with PyMC.

The observed gaps enter through a dims-aware ``pm.CustomDist`` with an
explicit ``logp`` (the two-branch busy/idle density) and a graph-based
``dist`` (the forward simulator), following the pattern from the
CustomDist logp post.

Produces the figures for the blog post, runs prior and posterior
predictive checks, and prints posterior summaries.

Run: uv run python scripts/queue_inference.py
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pymc as pm
import pymc.dims as pmd
import arviz as az
import pytensor
import pytensor.tensor as pt

# seed 3 produces a representative day (n=52 vs theory 52.5,
# mean gap 4.03 vs 4.0, idle fraction 0.77 vs 0.75)
RNG = np.random.default_rng(3)

# Time unit: minutes. Market day is 3.5 hours; a visit every
# 4 minutes on a typical day; mean service about 1 minute.
LAMBDA_TRUE = 15 / 60  # arrivals per minute (15 per hour)
SHAPE_TRUE = 2.0       # Gamma shape for service time
SCALE_TRUE = 0.5       # minutes, so mean service = 1 minute
DAY_MINUTES = 210

RHO_TRUE = LAMBDA_TRUE * SHAPE_TRUE * SCALE_TRUE
PI_TRUE = 1 - RHO_TRUE  # steady-state P(empty system at a departure)


class TransactionGaps:
    """CustomDist for interdeparture gaps of a single-server queue.

    The ``dist`` function is the forward simulator: exponential
    arrivals, Gamma service, FCFS service-start recursion. The ``logp``
    is the two-branch mixture density of a gap:

    - busy: the server was still busy after the previous departure, so
      the gap is a pure service time, Gamma(alpha, beta).
    - idle: the server had drained, so the gap is idle ~ Exp(lam)
      followed by a service time. The convolution with Gamma service
      has a closed form via the regularized lower incomplete gamma.

    Parameters are (alpha, beta, m) with m = 1 - lam * beta so the
    idle-branch integral is well defined. The mixture weight is the
    steady-state empty probability pi = 1 - rho = 1 - alpha * (1 - m).
    """

    @staticmethod
    def gap_dist(alpha, beta, m, size):
        """Forward simulator: build the graph for one queue day."""
        alpha = pt.as_tensor_variable(alpha)
        beta = pt.as_tensor_variable(beta)
        m = pt.as_tensor_variable(m)
        lam = (1 - m) / beta
        # the ndim probe passes a NoneConst (no ndim attribute) or a
        # 0-d dummy size; the real build passes a symbolic size vector
        is_probe = (
            size is None or not hasattr(size, "ndim") or size.ndim == 0
        )
        if is_probe:
            size = (2,)
            n_steps = None
        else:
            # real build: symbolic length, scan needs it explicitly
            n_steps = size[0]
        w = pm.Exponential.dist(lam, size=size)
        s = pm.Gamma.dist(alpha, beta, size=size)
        arrival = pt.cumsum(w)

        def step(v_i, s_i, x_prev):
            x_i = pt.maximum(v_i, x_prev) + s_i
            return x_i, x_i - x_prev

        scan_out = pytensor.scan(
            step, sequences=[arrival, s],
            outputs_info=[pt.as_tensor_variable(0.0, dtype="float64"), None],
            n_steps=n_steps,
            return_updates=False,
        )
        return scan_out[1]

    @staticmethod
    def gap_logp(value, alpha, beta, m):
        """Elementwise two-branch log density of the gaps."""
        def as_tensor(x):
            if isinstance(x, pmd.XTensorVariable):
                return pmd.tensor_from_xtensor(x)
            return pt.as_tensor_variable(x)

        y = as_tensor(value)
        alpha = as_tensor(alpha)
        beta = as_tensor(beta)
        m = as_tensor(m)
        lam = (1 - m) / beta
        c = m / beta
        log_busy = (
            (alpha - 1) * pt.log(y)
            - y / beta
            - pt.gammaln(alpha)
            - alpha * pt.log(beta)
        )
        log_idle = (
            pt.log(lam)
            - lam * y
            + pt.log(pt.gammainc(alpha, c * y))
            - alpha * pt.log(m)
        )
        pi = pt.clip(1 - alpha * (1 - m), 1e-5, 1 - 1e-5)
        branches = pt.stack(
            [pt.log1p(-pi) + log_busy, pt.log(pi) + log_idle], axis=0
        )
        return pt.logsumexp(branches, axis=0)

    @classmethod
    def dist(cls, alpha, beta, m, **kwargs):
        return pm.CustomDist.dist(
            alpha, beta, m, dist=cls.gap_dist, logp=cls.gap_logp, **kwargs
        )


def simulate_day(
    rng: np.random.Generator,
    lam: float,
    shape: float,
    scale: float,
    horizon: float,
) -> dict:
    """Simulate one FCFS single-server day in numpy (ground truth)."""
    n_max = int(lam * horizon * 3)
    arrivals = np.cumsum(rng.exponential(1 / lam, size=n_max))
    arrivals = arrivals[arrivals < horizon]
    service = rng.gamma(shape, scale, size=len(arrivals))
    departures = np.empty(len(arrivals))
    t_free = 0.0
    busy_start = np.zeros(len(arrivals), dtype=bool)
    for i, (a, s) in enumerate(zip(arrivals, service)):
        if a >= t_free:
            busy_start[i] = True
        departures[i] = max(a, t_free) + s
        t_free = departures[i]
    gaps = np.diff(departures, prepend=0.0)
    return {
        "arrivals": arrivals,
        "service": service,
        "departures": departures,
        "gaps": gaps,
        "busy_start": busy_start,
    }


def prior_predictive_check(pp, y: np.ndarray) -> None:
    """Check prior predictive ranges against the observed gaps."""
    q_levels = np.array([0.1, 0.25, 0.5, 0.75, 0.9])
    draws = pp.prior_predictive["gaps"].values.squeeze()
    prior_q = np.quantile(draws, q_levels, axis=1)  # (q, draw)
    obs_q = np.quantile(y, q_levels)

    print("prior predictive: gap quantiles (across prior draws)")
    for q, obs, lo, hi in zip(
        q_levels, obs_q, *np.percentile(prior_q, [5, 95], axis=1)
    ):
        flag = "" if lo <= obs <= hi else "  <-- outside prior 90%"
        print(f"  q{q:.2f}: observed {obs:6.2f} "
              f"prior 90% [{lo:7.2f}, {hi:7.2f}]{flag}")

    prior_alpha = pp.prior["alpha"].values.ravel()
    prior_ms = pp.prior["mean_service"].values.ravel()
    prior_rho = pp.prior["rho"].values.ravel()
    lam = prior_rho / prior_ms
    print("prior parameter ranges (90%):")
    for name, vals in [
        ("lam (per min)", lam),
        ("mean service (min)", prior_ms),
        ("rho", prior_rho),
    ]:
        lo, hi = np.percentile(vals, [5, 95])
        print(f"  {name}: [{lo:.3f}, {hi:.3f}]")


def main() -> None:
    day = simulate_day(RNG, LAMBDA_TRUE, SHAPE_TRUE, SCALE_TRUE, DAY_MINUTES)
    y = day["gaps"]
    n = len(y)
    print(f"transactions: {n}, rho_true: {RHO_TRUE:.3f}, "
          f"pi_true: {PI_TRUE:.3f}")

    coords = {"transaction": np.arange(n)}
    with pm.Model(coords=coords) as model:
        # domain-informed priors: visits mostly every few minutes
        # (median 4 between visits, 90% interval about 2.6 to 6.6,
        # rare quiet stretches beyond that), mean service between
        # about 30 seconds and 1.5 minutes
        alpha = pm.LogNormal("alpha", mu=np.log(2.0), sigma=0.5)
        mean_service = pm.LogNormal(
            "mean_service", mu=np.log(0.866), sigma=0.35
        )
        lam = pm.Truncated(
            "lam",
            pm.LogNormal.dist(mu=np.log(0.25), sigma=0.3),
            lower=1e-3,
            upper=1 / mean_service,
        )
        beta = pm.Deterministic("beta", mean_service / alpha)
        # traffic intensity: in (0, 1) by construction, since the
        # truncation enforces lam * mean_service < 1
        rho = pm.Deterministic("rho", lam * mean_service)
        # the idle branch requires lam * beta < 1, i.e. rho < alpha;
        # the clip is a numeric guard the posterior stays far from
        m = pm.Deterministic(
            "m", pt.clip(1 - lam * beta, 1e-3, 1 - 1e-3)
        )
        obs = pmd.as_xtensor(y, dims=("transaction",))
        pm.CustomDist(
            "gaps", alpha, beta, m,
            dist=TransactionGaps.gap_dist,
            logp=TransactionGaps.gap_logp,
            observed=obs,
            dims=("transaction",),
        )
        pp = pm.sample_prior_predictive(draws=500, random_seed=42)
    prior_predictive_check(pp, y)

    with model:
        idata = pm.sample(
            draws=2000,
            tune=1500,
            chains=2,
            random_seed=42,
            nuts_sampler="nutpie",
            target_accept=0.95,
        )
        ppc = pm.sample_posterior_predictive(idata, random_seed=42)

    summary = az.summary(
        idata, var_names=["lam", "mean_service", "rho", "alpha", "beta", "m"]
    )
    print(summary)
    print(f"r_hat max: {float(summary['r_hat'].max()):.3f}")

    # PPC figure: prior predictive fan vs observed gap quantiles
    fig, ax = plt.subplots(figsize=(6.5, 3.2), constrained_layout=True)
    q_levels = np.linspace(0.05, 0.95, 19)
    prior_q = np.quantile(
        pp.prior_predictive["gaps"].values.reshape(-1, n), q_levels,
        axis=1,
    )
    post_q = np.quantile(
        ppc.posterior_predictive["gaps"].values.reshape(-1, n), q_levels,
        axis=1,
    )
    obs_q = np.quantile(y, q_levels)
    ax.fill_between(
        q_levels, *np.percentile(prior_q, [5, 95], axis=1),
        color="#cccccc", label="prior predictive 90%",
    )
    ax.fill_between(
        q_levels, *np.percentile(post_q, [5, 95], axis=1),
        color="#4c72b0", alpha=0.55, label="posterior predictive 90%",
    )
    ax.plot(q_levels, obs_q, "o", color="#c44e52", ms=5,
            label="observed gaps")
    ax.set_xlabel("quantile level")
    ax.set_ylabel("gap (minutes, log scale)")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.savefig("docs/blog/posts/images/queue-ppc.png", dpi=200)
    plt.close(fig)

    # Figure 1: the day as seen from the transaction record
    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9, 3.2), constrained_layout=True
    )
    t = np.concatenate([[0.0], day["departures"]])
    ax1.step(t, np.arange(n + 1), where="post", color="#333333", lw=1.2)
    starts = np.where(day["busy_start"])[0]
    bounds = np.concatenate([starts, [n]])
    for j in range(len(starts)):
        ax1.axvspan(day["arrivals"][bounds[j]], t[bounds[j + 1]],
                    color="#f5c26b", alpha=0.4, lw=0)
    ax1.set_xlabel("time (minutes)")
    ax1.set_ylabel("cumulative departures")
    ax1.set_title("Observed: departure times only")
    ax1.text(
        0.02, 0.95, "shaded = busy periods\n(never observed directly)",
        transform=ax1.transAxes, va="top", fontsize=8, color="#7a5b1e",
    )
    ax2.hist(y, bins=30, color="#4c72b0", edgecolor="white")
    ax2.set_xlabel("interdeparture gap (minutes)")
    ax2.set_ylabel("count")
    ax2.set_title(f"{n} gaps between transactions")
    fig.savefig("docs/blog/posts/images/queue-gap-structure.png", dpi=200)
    plt.close(fig)

    # Figure 2: parameter recovery
    fig, axes = plt.subplots(1, 3, figsize=(9, 2.8), constrained_layout=True)
    truths = {
        "lam": LAMBDA_TRUE,
        "mean_service": SHAPE_TRUE * SCALE_TRUE,
        "rho": RHO_TRUE,
    }
    labels = {
        "lam": "arrival rate (per min)",
        "mean_service": "mean service (min)",
        "rho": "traffic intensity",
    }
    for ax, (name, truth) in zip(axes, truths.items()):
        vals = idata.posterior[name].values.ravel()
        lo, hi = np.percentile(vals, [2.5, 97.5])
        ax.hist(vals, bins=60, color="#4c72b0", edgecolor="none")
        ax.axvline(truth, color="#c44e52", lw=2)
        ax.set_xlabel(labels[name])
        ax.set_yticks([])
        ax.text(
            0.97, 0.95, f"truth\n[{lo:.3f}, {hi:.3f}]",
            transform=ax.transAxes, ha="right", va="top", fontsize=8,
        )
    fig.savefig("docs/blog/posts/images/queue-recovery.png", dpi=200)
    plt.close(fig)
    print("figures written")


if __name__ == "__main__":
    main()
