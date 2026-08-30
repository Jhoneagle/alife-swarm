"""M7 interactive web export: Boids flocking, playable in the browser.

Packaged for the web with pygbag (pygame -> WebAssembly):

    pip install pygbag
    pygbag web/main.py        # open the printed localhost URL; it also builds web/build/

pygbag needs an `async def main()` that yields once per frame (`await
asyncio.sleep(0)`), so the browser event loop keeps running. Everything is in this
one file and uses only pygame + numpy (both available under pygbag) — a self-
contained mirror of `src/core/simulation.py` so the WASM bundle has no repo-layout
dependency. Live "sliders" are keys: tune the three rule weights and watch the
alignment order parameter respond — flip emergence on and off in the browser.
"""
import asyncio

import numpy as np
import pygame

WIDTH, HEIGHT = 900, 640
N = 180
SEED = 1
MAX_SPEED = 4.0
MAX_FORCE = 0.15
PERCEPTION = 60.0
SEPARATION = 25.0

BG = (12, 12, 16)
BIRD = (140, 200, 240)
HUD = (200, 210, 225)


def _limit(vecs, m):
    n = np.linalg.norm(vecs, axis=1, keepdims=True)
    scale = np.minimum(1.0, m / np.where(n > 1e-9, n, 1.0))
    return vecs * scale


def _normalize(vecs, m):
    n = np.linalg.norm(vecs, axis=1, keepdims=True)
    safe = np.where(n > 1e-9, n, 1.0)
    return np.where(n > 1e-9, vecs / safe * m, 0.0)


class Boids:
    """Vectorized all-pairs Boids — the same three local rules as the desktop sim."""
    def __init__(self, seed):
        rng = np.random.default_rng(seed)
        self.pos = rng.uniform([0, 0], [WIDTH, HEIGHT], (N, 2))
        angle = rng.uniform(0, 2 * np.pi, N)
        self.vel = np.stack([np.cos(angle), np.sin(angle)], axis=1) * MAX_SPEED
        self.w_sep, self.w_align, self.w_coh = 1.6, 1.0, 1.0

    def step(self):
        diff = self.pos[:, None, :] - self.pos[None, :, :]      # i - j
        dist2 = (diff * diff).sum(-1)
        np.fill_diagonal(dist2, np.inf)
        near = (dist2 < PERCEPTION * PERCEPTION).astype(float)
        counts = near.sum(1, keepdims=True)
        safe = np.where(counts > 0, counts, 1.0)

        avg_vel = (near @ self.vel) / safe                     # alignment target
        align = _limit(_normalize(avg_vel, MAX_SPEED) - self.vel, MAX_FORCE)
        avg_pos = (near @ self.pos) / safe                     # cohesion target
        coh = _limit(_normalize(avg_pos - self.pos, MAX_SPEED) - self.vel, MAX_FORCE)

        close = (dist2 < SEPARATION * SEPARATION).astype(float)
        denom = np.where(np.isinf(dist2), 1.0, np.maximum(dist2, 1e-9))
        repel = (close[:, :, None] * diff / denom[:, :, None]).sum(1)
        sep = _limit(_normalize(repel, MAX_SPEED) - self.vel, MAX_FORCE)

        acc = self.w_sep * sep + self.w_align * align + self.w_coh * coh
        self.vel = _limit(self.vel + acc, MAX_SPEED)
        self.pos = (self.pos + self.vel) % [WIDTH, HEIGHT]     # wrap-around world

    def order(self):
        speeds = np.linalg.norm(self.vel, axis=1)
        total = speeds.sum()
        return float(np.linalg.norm(self.vel.sum(0)) / total) if total else 0.0


def _draw(screen, font, sim):
    screen.fill(BG)
    heading = np.arctan2(sim.vel[:, 1], sim.vel[:, 0])
    for (x, y), h in zip(sim.pos, heading):
        tip = (x + np.cos(h) * 8, y + np.sin(h) * 8)
        left = (x + np.cos(h + 2.5) * 5, y + np.sin(h + 2.5) * 5)
        right = (x + np.cos(h - 2.5) * 5, y + np.sin(h - 2.5) * 5)
        pygame.draw.polygon(screen, BIRD, [tip, left, right])
    lines = [
        f"alignment order = {sim.order():0.2f}   (0 = disorder, 1 = perfect flock)",
        f"separation [S/X] {sim.w_sep:0.2f}   alignment [A/Z] {sim.w_align:0.2f}   cohesion [D/C] {sim.w_coh:0.2f}",
        "R reset   —   set alignment to 0 and watch the flock dissolve",
    ]
    for i, text in enumerate(lines):
        screen.blit(font.render(text, True, HUD), (12, 12 + i * 20))


def _key(sim, key):
    step = 0.2
    if key == pygame.K_a:
        sim.w_align += step
    elif key == pygame.K_z:
        sim.w_align = max(0.0, sim.w_align - step)
    elif key == pygame.K_s:
        sim.w_sep += step
    elif key == pygame.K_x:
        sim.w_sep = max(0.0, sim.w_sep - step)
    elif key == pygame.K_d:
        sim.w_coh += step
    elif key == pygame.K_c:
        sim.w_coh = max(0.0, sim.w_coh - step)


async def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Boids — ALife/Swarm (web)")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 16)

    sim = Boids(SEED)
    seed = SEED
    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    seed += 1
                    sim = Boids(seed)
                else:
                    _key(sim, event.key)
        sim.step()
        _draw(screen, font, sim)
        pygame.display.flip()
        clock.tick(60)
        await asyncio.sleep(0)              # hand control back to the browser each frame
    pygame.quit()


if __name__ == "__main__":
    asyncio.run(main())
