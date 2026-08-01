"""M2 continuous cellular automaton — Lenia.

Conway's Life generalized to continuous state, space, and time: real-valued
cells, a smooth ring-shaped convolution kernel, and a smooth growth function.
The result is lifelike self-organizing structure.

    A ← clip(A + dt · G(K * A), 0, 1)

The world is a torus, so the neighbor sum `K * A` is a *circular* convolution —
which is exactly an FFT multiply. We precompute the kernel's FFT once and reuse
it every step (the M2 hot path), no scipy needed.
"""
import numpy as np

from core.config import LeniaConfig


class Lenia:
    def __init__(self, config: LeniaConfig):
        self.cfg = config
        self.h, self.w = config.height, config.width
        self.dt = config.dt
        self.rng = np.random.default_rng(config.seed)
        self.kernel = self._build_kernel()
        self.kernel_fft = np.fft.rfft2(np.fft.ifftshift(self.kernel))
        self.grid = self._init_grid()

    # --- kernel + growth ------------------------------------------------
    def _kernel_core(self, r):
        """Smooth bump peaking at r=0.5, zero at r=0 and r=1 (Lenia exponential)."""
        with np.errstate(divide="ignore", invalid="ignore"):
            core = np.exp(4.0 - 1.0 / (r * (1.0 - r)))
        return np.where((r > 0.0) & (r < 1.0), core, 0.0)

    def _build_kernel(self):
        R = self.cfg.kernel_radius
        ys = np.arange(self.h) - self.h // 2
        xs = np.arange(self.w) - self.w // 2
        Y, X = np.meshgrid(ys, xs, indexing="ij")
        dist = np.sqrt(X * X + Y * Y) / R
        K = self._kernel_core(dist)
        return K / K.sum()

    def _growth(self, u):
        m, s = self.cfg.growth_mu, self.cfg.growth_sigma
        return 2.0 * np.exp(-((u - m) ** 2) / (2.0 * s * s)) - 1.0

    # --- initial state --------------------------------------------------
    def _init_grid(self):
        cfg = self.cfg
        grid = np.zeros((self.h, self.w))
        if cfg.init == "gaussian":
            ys = np.arange(self.h) - self.h // 2
            xs = np.arange(self.w) - self.w // 2
            Y, X = np.meshgrid(ys, xs, indexing="ij")
            sigma = self.cfg.kernel_radius
            grid = np.exp(-(X * X + Y * Y) / (2.0 * sigma * sigma))
            return grid
        # random soup in a central patch
        ph = int(self.h * cfg.init_patch)
        pw = int(self.w * cfg.init_patch)
        y0, x0 = (self.h - ph) // 2, (self.w - pw) // 2
        grid[y0:y0 + ph, x0:x0 + pw] = self.rng.random((ph, pw)) * cfg.init_density
        return np.clip(grid, 0.0, 1.0)

    # --- one update -----------------------------------------------------
    def step(self):
        potential = np.fft.irfft2(
            self.kernel_fft * np.fft.rfft2(self.grid), s=(self.h, self.w)
        )
        self.grid = np.clip(self.grid + self.dt * self._growth(potential), 0.0, 1.0)

    def mass(self):
        return float(self.grid.sum())
