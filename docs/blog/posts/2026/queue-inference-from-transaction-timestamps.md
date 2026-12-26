---
description: Recover arrival rate, service time, and traffic intensity of a single-server queue from nothing but transaction completion times, with a two-branch interdeparture model in PyMC's dims-aware CustomDist.
tags:
    - Python
    - PyMC
    - Data Analysis
comments: true
---

# Inferring a Queue from Transaction Timestamps

At our bakery stand — [3pm German
Baking](https://germanbakingasheville.com), my wife's German bakery at
the Asheville farmers markets — lines form. They build up in
waves, get chipped away at, and sometimes people walk off to look at
other vendors and loop back. The queue is real and it matters: it
decides whether we should pre-bag everything, whether a helper at the
till pays for itself, and how many sales we defer.

Here is the problem. None of that is recorded. The point-of-sale record
shows exactly one thing per sale: the moment the payment completed.
No arrival times, no service starts, no line lengths. Just a list of
timestamps.

This post recovers the queue from those timestamps alone: the arrival
rate, the mean service time, and the traffic intensity, with honest
uncertainty. The model goes through a `pm.CustomDist` with an explicit
`logp`, which makes it a direct sequel to
[CustomDist: Why Provide a logp?](https://williambdean.github.io/blog/posts/2026/customdist-why-provide-logp/)
: that post ended on the distributions where automatic log-density
derivation fails; convolutions are exactly such a case.

## The data is a departure process

A payment timestamp is a *departure*, not an arrival. For a
first-come-first-served single server, consecutive departures satisfy

$$
y_i = s_i + \max(0, a_i), \qquad a_i \sim \operatorname{Exp}(\lambda)
$$

where $y_i$ is the observed gap between transaction $i$ and $i-1$,
$s_i$ is customer $i$'s service time, and $a_i$ is the time from the
previous departure to the next arrival. The $\max$ splits everything
into two latent branches:

- **busy**: the server was still busy at the previous departure, so the
  next customer was already waiting. The gap is a pure service time.
- **idle**: the queue had drained. The gap is an exponential idle
  stretch followed by a service time.

Which branch produced a given gap is unobserved. A short gap is almost
certainly a service time; a long gap could be idle plus service, or one
slow customer. The whole inference problem lives in that ambiguity.

## The two-branch likelihood

Let service times be $\operatorname{Gamma}(\alpha, \beta)$ (flexible
enough for a stand where most transactions are quick but a family
assembling a mixed box is slow). Write
$\rho = \lambda \alpha \beta$, the traffic intensity, and
$m = 1 - \lambda \beta$, which keeps the idle-branch integral well
defined.

The **busy branch** is just the service density. The **idle branch** is
the convolution of $\operatorname{Exp}(\lambda)$ with the Gamma, which
has a closed form through the regularized lower incomplete gamma
$P(\alpha, x)$:

$$
f_{\text{idle}}(y)
= \lambda e^{-\lambda y} \, P\!\left(\alpha, \tfrac{m}{\beta} y\right) m^{-\alpha}
$$

As $y$ grows the idle branch decays at rate $\lambda$, so the long gaps
identify the arrival rate. The short gaps identify the service
distribution. And the mixture weight is not a free parameter: under
steady state, the probability a departure leaves the system empty is

$$
\pi = 1 - \rho
$$

so $\lambda$, $\alpha$, and $\beta$ jointly control *how often* the
idle branch should fire. That coupling is what makes three parameters
recovery-grade from a single day of data.

## A CustomDist for the gaps

This needs an explicit `logp` (the convolution has no
primitive-to-primitive transform for PyMC to trace), and the sampler
needs a `dist` for prior and posterior predictive checks. Same pattern
as the Skellam and BetaNegativeBinomial examples from the last post,
now with the dims-aware API: the observed data enters as an xtensor
with `dims=("transaction",)`, and the logp receives xtensor values that
are converted back to tensors.

```python title="The CustomDist: forward simulator plus two-branch logp"
class TransactionGaps:
    """Interdeparture gaps of an FCFS single-server queue."""

    @staticmethod
    def gap_dist(alpha, beta, m, size):
        """Forward simulator: arrivals, service, FCFS recursion."""
        alpha = pt.as_tensor_variable(alpha)
        beta = pt.as_tensor_variable(beta)
        m = pt.as_tensor_variable(m)
        lam = (1 - m) / beta
        # the ndim probe passes a NoneConst (no ndim attribute) or a
        # 0-d dummy size; the real build passes a symbolic vector
        is_probe = (
            size is None or not hasattr(size, "ndim") or size.ndim == 0
        )
        if is_probe:
            size = (2,)          # shape only needs the right ndim
            n_steps = None
        else:
            n_steps = size[0]    # scan needs a symbolic length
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
        y = pmd.tensor_from_xtensor(value)
        alpha = pmd.tensor_from_xtensor(alpha)
        beta = pmd.tensor_from_xtensor(beta)
        m = pmd.tensor_from_xtensor(m)
        lam = (1 - m) / beta
        c = m / beta
        log_busy = (
            (alpha - 1) * pt.log(y) - y / beta
            - pt.gammaln(alpha) - alpha * pt.log(beta)
        )
        log_idle = (
            pt.log(lam) - lam * y
            + pt.log(pt.gammainc(alpha, c * y))
            - alpha * pt.log(m)
        )
        pi = pt.clip(1 - alpha * (1 - m), 1e-5, 1 - 1e-5)
        branches = pt.stack(
            [pt.log1p(-pi) + log_busy, pt.log(pi) + log_idle], axis=0
        )
        return pt.logsumexp(branches, axis=0)
```

Two implementation details worth calling out, since neither is
documented anywhere I could find:

- **The probe**: `rv_op` calls `dist` twice. First for shape inference,
  with a `NoneConst` placeholder as the size (no `ndim` attribute, not
  Python `None`!). The dist must tolerate that and return anything with
  the right number of dimensions. Second with a symbolic size vector,
  whose length the scan needs explicitly as `n_steps`.
- **Scan's return signature**: with multiple outputs, `pytensor.scan`
  still returns `(outputs, updates_dict)` by default, so a casual
  `_, gaps = pytensor.scan(...)` silently assigns the *updates dict* to
  `gaps`. `return_updates=False` makes the intent explicit.

The model itself keeps priors on interpretable quantities, with
$\lambda$, $\beta$, and $m$ derived:

```python title="The model"
coords = {"transaction": np.arange(n)}
with pm.Model(coords=coords) as model:
    alpha = pm.LogNormal("alpha", mu=np.log(2.0), sigma=0.5)
    # mean service between about 30 seconds and 1.5 minutes
    mean_service = pm.LogNormal("mean_service", mu=np.log(0.866), sigma=0.35)
    # visits mostly every few minutes (median 4 between visits, 90%
    # interval about 2.6 to 6.6), truncated at the stability limit
    # lam * mean_service < 1
    lam = pm.Truncated(
        "lam",
        pm.LogNormal.dist(mu=np.log(0.25), sigma=0.3),
        lower=1e-3,
        upper=1 / mean_service,
    )
    beta = pm.Deterministic("beta", mean_service / alpha)
    # traffic intensity: in (0, 1) by construction
    rho = pm.Deterministic("rho", lam * mean_service)
    # the idle branch requires lam * beta < 1, i.e. rho < alpha
    m = pm.Deterministic("m", pt.clip(1 - lam * beta, 1e-3, 1 - 1e-3))
    obs = pmd.as_xtensor(y, dims=("transaction",))
    pm.CustomDist(
        "gaps", alpha, beta, m,
        dist=TransactionGaps.gap_dist,
        logp=TransactionGaps.gap_logp,
        observed=obs,
        dims=("transaction",),
    )
    idata = pm.sample(
        draws=2000, tune=1500, chains=2,
        nuts_sampler="nutpie", target_accept=0.95,
    )
```

Two structural notes. First, the truncation on $\lambda$ does real
work: a market stand that never drains would pile up an unbounded
queue, so $\rho = \lambda \cdot \text{mean service} < 1$ is domain
knowledge, and building it into the parameterization keeps the
posterior clean (clipping $\rho$ instead put an ugly atom of prior
mass exactly at the boundary). Second, the idle branch's integral
needs $\lambda \beta < 1$, which reduces to $\rho < \alpha$; the clip
on $m$ is a numeric guard the posterior stays far away from.

## Prior predictive checks

Before trusting any posterior, the prior predictive has to put
transactions in reasonable ranges. The check is simple: draw 500 prior
datasets, compare their gap quantiles to the observed ones.

!!! note "Setup for the worked example"

    One simulated market day: 3.5 hours, a visit every 4 minutes
    (homogeneous), Gamma(2, 0.5) service in minutes, so mean service
    is 1 minute. 52 transactions, which is a typical day. The truth is
    $\lambda = 0.25$ per minute, mean service 1.0 minute,
    $\rho = 0.25$. The analysis sees only the 52 gaps.

```
prior predictive: gap quantiles (across prior draws)
  q0.10: observed   0.87 prior 90% [   0.34,   12.24]
  q0.25: observed   1.47 prior 90% [   0.88,   16.78]
  q0.50: observed   2.86 prior 90% [   2.05,   22.48]
  q0.75: observed   5.63 prior 90% [   3.59,   32.50]
  q0.90: observed   9.28 prior 90% [   5.86,   42.98]

prior parameter ranges (90%):
  lam (per min):      [0.149, 0.440]
  mean service (min): [0.506, 1.542]
  rho:                [0.107, 0.478]
```

Every observed quantile lands inside the prior 90% band, and the prior
ranges encode what we actually know about a market day: visits mostly
every few minutes (2.6 to 6.6 between visits at the 90% level, with
rare quiet stretches beyond that), mean service between about 30
seconds and 1.5 minutes. The check earned its keep here: the first
draft of the prior was so wide that it happily admitted 30-minute
stretches between visits, which no active market day produces. That is
not a detail, it is exactly the information the likelihood is weakest
on, so it belongs in the prior rather than in a vague hope that the
data will figure it out.

The band is still wide at the top quantiles, and that is honest: with
52 gaps per day, a single long exponential idle stretch swings a day's
90th percentile, so the prior predictive of that statistic genuinely
does range that wide. The log scale on the figure keeps that in
proportion. The same figure with the posterior predictive shows the
fit tightening around the data:

![Prior and posterior predictive quantile bands against observed gap quantiles](../images/queue-ppc.png)

## What comes out

![Posterior over arrival rate, mean service, and traffic intensity, with the true values](../images/queue-recovery.png)

From 52 gaps, with no arrival data and no service times:

| Parameter | Truth | Posterior mean | 95% interval |
|---|---|---|---|
| $\lambda$ (per min) | 0.25 | 0.248 | [0.190, 0.310] |
| mean service (min) | 1.00 | 0.99 | [0.493, 1.725] |
| $\rho$ | 0.25 | 0.244 | [0.115, 0.440] |

All three come back on target from a typical day of 52 transactions.
$\lambda$ and the mean service are the tight ones. $\rho$ is honest
about being harder: it is a compound of the other two, and its 95%
interval still spans a fourfold range, which is exactly the kind of
uncertainty a single day can carry.

The structure the model never sees is worth a picture. The left panel
shows the day with busy periods shaded, known here because the data is
simulated. The analysis gets only the right panel:

![The simulated day with busy periods shaded, and the 52 observed gaps](../images/queue-gap-structure.png)

The waves in the departure curve, the drains, the chip-away periods:
all of that is implicit in those 52 numbers, and the posterior recovers
the parameters that produced it.

## What this can and cannot see

- **Waves.** The worked example uses a homogeneous arrival rate. Real
  market days have bursts, and under bursty arrivals the steady-state
  weight $\pi = 1 - \rho$ mislabels gaps. The natural next step is
  $\lambda(t)$ with a spline, keeping the same two-branch likelihood
  per gap.
- **Per-gap independence.** Treating each gap's branch as an
  independent mixture draw ignores that drains are sticky: idle gaps
  cluster at the end of busy periods. The exact treatment samples the
  latent arrival process, as in Shestopaloff and Neal (2014). For
  point estimates the approximation works; for queue-length
  distributions it would not.
- **Cash.** Any sale not in the transaction record inflates the
  apparent gap between the surrounding transactions, which biases the
  service time upward. Ringing cash through the same terminal, or a
  per-interval tally, fixes this at the source.
- **Looping.** A customer who walks off and comes back just departs
  later, so the departure-based model absorbs them naturally. What it
  cannot see is the *balked* customer who never transacts.
- **Basket-dependent service.** Swapping the Gamma for a regression on
  basket size is the payoff for a real deployment, since that is what
  makes the pre-bagging question answerable.

## The literature knows this problem

Inferring queue behavior from transactional data is an established
research direction, just not a PyMC-packaged one:

- Larson (1990), [The Queue Inference Engine](https://pubsonline.informs.org/doi/10.1287/mnsc.36.5.586)
  : queue statistics from transactional data under a Poisson arrival
  assumption, built for ATMs and bank tellers.
- [Shestopaloff and Neal (2014)](https://arxiv.org/abs/1401.5548):
  exact Bayesian inference for the M/G/1 queue given only interdeparture
  times, with the arrivals as latent variables.
- [Sutton and Jordan (2011)](https://projecteuclid.org/journals/annals-of-applied-statistics/volume-5/issue-1/Bayesian-inference-for-queueing-networks-and-modeling-of-internet-services/10.1214/10-AOAS392.full)
  : the same philosophy generalized to queueing networks with missing
  arrival and departure times.

The two-branch model here is the tractable corner of that space:
closed-form branches, three parameters, one MCMC run. The full latent
process is the upgrade path if the approximation ever becomes the
bottleneck.

## Next steps

The worked example is synthetic, on purpose: no business numbers
crossed into this post. The real application, applying this to actual
market-day exports where every day has different weather, different
waves, and different baskets, is where the basket-dependent service
time and $\lambda(t)$ earn their keep. The `CustomDist` machinery is
the same; only the priors get richer.
