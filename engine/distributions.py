"""Probability distribution definitions used by the simulation engine.

All samplers are pure functions: given the same numpy random Generator state
they are deterministic, and they never touch the network or filesystem. Each
sampler returns a plain ``numpy.ndarray`` of the requested ``size``.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import numpy as np


def _rng_or_default(rng: np.random.Generator | None) -> np.random.Generator:
    """Return the given Generator, or a fresh default one if not provided."""
    return rng if rng is not None else np.random.default_rng()


def lognormal(
    mu: float,
    sigma: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a lognormal distribution parameterized by the underlying
    normal's mean (``mu``) and standard deviation (``sigma``).

    Useful for skewed, strictly-positive quantities such as token counts.
    """
    rng = _rng_or_default(rng)
    return rng.lognormal(mean=mu, sigma=sigma, size=size)


def negbinom(
    r: float,
    p: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a negative binomial distribution.

    ``r`` is the number of successes (numpy's ``n`` parameter) and ``p`` is
    the per-trial success probability. Good for overdispersed count data such
    as turns-per-run or retry counts.
    """
    rng = _rng_or_default(rng)
    return rng.negative_binomial(n=r, p=p, size=size)


def beta(
    a: float,
    b: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample from a Beta(a, b) distribution over [0, 1].

    Useful for naturally bounded fractions such as cache hit rate or retry
    rate.
    """
    rng = _rng_or_default(rng)
    return rng.beta(a, b, size=size)


def beta_scaled(
    a: float,
    b: float,
    low: float,
    high: float,
    size: int,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Sample a Beta(a, b) distribution rescaled to ``[low, high]``.

    Intended for reasoning multipliers (e.g. a multiplier that should stay
    within a plausible band like [1.0, 6.0]) and other bounded, non-[0,1]
    quantities.
    """
    rng = _rng_or_default(rng)
    return low + rng.beta(a, b, size=size) * (high - low)


def constant(value: float, size: int, rng: np.random.Generator | None = None) -> np.ndarray:
    """Return an array of ``size`` filled with ``value``.

    Not one of the four required samplers, but registered with
    ``build_sampler`` so that fixed parameters (e.g. a literal
    ``system_tokens`` count) can flow through the same callable(size)
    interface used everywhere else in the engine.
    """
    return np.full(size, float(value), dtype=float)


# Maps a "dist" spec name to the sampler function implementing it.
_SAMPLERS: Mapping[str, Callable[..., np.ndarray]] = {
    "lognormal": lambda spec, size, rng: lognormal(spec["mu"], spec["sigma"], size, rng),
    "negbinom": lambda spec, size, rng: negbinom(spec["r"], spec["p"], size, rng),
    "beta": lambda spec, size, rng: beta(spec["a"], spec["b"], size, rng),
    "beta_scaled": lambda spec, size, rng: beta_scaled(
        spec["a"], spec["b"], spec["low"], spec["high"], size, rng
    ),
    "constant": lambda spec, size, rng: constant(spec["value"], size, rng),
}


def build_sampler(
    spec: Mapping[str, Any],
    rng: np.random.Generator | None = None,
) -> Callable[[int], np.ndarray]:
    """Build a ``callable(size) -> np.ndarray`` sampler from a spec dict.

    ``spec`` is a mapping such as ``{"dist": "lognormal", "mu": 6.0,
    "sigma": 0.8}``. The ``rng`` (a ``numpy.random.Generator``) is bound to
    the returned callable so callers control reproducibility by passing a
    seeded Generator; if omitted, a fresh unseeded default Generator is used.
    """
    try:
        dist_name = spec["dist"]
    except (KeyError, TypeError) as exc:
        raise ValueError(f"Distribution spec must be a dict with a 'dist' key, got: {spec!r}") from exc

    try:
        sampler_fn = _SAMPLERS[dist_name]
    except KeyError as exc:
        raise ValueError(
            f"Unknown distribution '{dist_name}'. Supported: {sorted(_SAMPLERS)}"
        ) from exc

    def sampler(size: int) -> np.ndarray:
        return sampler_fn(spec, size, rng)

    return sampler

