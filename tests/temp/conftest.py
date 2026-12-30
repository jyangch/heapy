"""Shared pytest fixtures for heapy.temp tests."""

import numpy as np
import pytest


def _fred_profile(time, t0=0.0, rise=0.5, decay=1.5, shape=1.5, amp=200.0):
    """FRED pulse used by the MVT construction tests."""

    left = amp * np.exp(-((np.abs(time - t0) / rise) ** shape))
    right = amp * np.exp(-((np.abs(time - t0) / decay) ** shape))

    return np.where(time < t0, left, right)


@pytest.fixture
def rng():
    """Create a deterministic generator for each event simulation."""

    return np.random.default_rng(450001)


@pytest.fixture
def fred_events(rng):
    """Raw event arrival-time arrays for pp/pgMVT construction tests."""

    t1, t2, dt = -10.0, 20.0, 0.004
    bkg_rate = 10.0
    n_bkg = rng.poisson(bkg_rate * (t2 - t1))
    bkg_times = np.sort(rng.uniform(t1, t2, size=n_bkg))

    fine = np.linspace(t1, t2, 200_000)
    profile = np.clip(_fred_profile(fine), 0, None)
    cdf = np.cumsum(profile)
    cdf /= cdf[-1]
    n_src = max(int(profile.sum() * (fine[1] - fine[0])), 3000)
    src_times = np.interp(rng.uniform(size=n_src), cdf, fine)

    return src_times, bkg_times, t1, t2, dt, 0.0
