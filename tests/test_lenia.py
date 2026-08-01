import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np  # noqa: E402

from ca.lenia import Lenia               # noqa: E402
from core.config import LeniaConfig      # noqa: E402


def test_kernel_is_normalized():
    sim = Lenia(LeniaConfig(seed=0))
    assert np.isclose(sim.kernel.sum(), 1.0)
    assert np.all(sim.kernel >= 0.0)


def test_state_stays_clipped():
    sim = Lenia(LeniaConfig(seed=1))
    for _ in range(60):
        sim.step()
        assert sim.grid.min() >= 0.0
        assert sim.grid.max() <= 1.0
        assert np.all(np.isfinite(sim.grid))


def test_same_seed_is_deterministic():
    a = Lenia(LeniaConfig(seed=7))
    b = Lenia(LeniaConfig(seed=7))
    for _ in range(40):
        a.step()
        b.step()
    assert np.allclose(a.grid, b.grid)


def test_alive_params_stay_bounded_and_nonzero():
    # The default parameters sit on a known-alive point: the field must neither
    # die out nor saturate the whole grid.
    sim = Lenia(LeniaConfig(seed=2))
    cells = sim.h * sim.w
    for _ in range(200):
        sim.step()
    m = sim.mass()
    assert m > 0.05 * cells      # did not die
    assert m < 0.6 * cells       # did not blow up to fill the grid


def test_narrow_growth_dies():
    # Too narrow a growth window (with a dense soup) collapses to nothing.
    sim = Lenia(LeniaConfig(seed=2, growth_sigma=0.010, init_density=1.0))
    for _ in range(200):
        sim.step()
    assert sim.mass() < 1.0
