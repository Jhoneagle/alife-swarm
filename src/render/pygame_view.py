"""Rendering, kept fully separate from the simulation so runs can go headless.

`Renderer` draws boids onto an offscreen surface and needs no display — it is
what the headless exporter uses to capture frames. `PygameView` wraps it in an
interactive window for the live demo.
"""
import math

import numpy as np
import pygame

BACKGROUND = (10, 12, 18)
BOID_COLOR = (120, 200, 255)
HUD_COLOR = (180, 200, 220)


class Renderer:
    """Draws the flock onto an offscreen `pygame.Surface` — no window required."""

    def __init__(self, width, height):
        if not pygame.get_init():
            pygame.init()
        self.width = int(width)
        self.height = int(height)
        self.surface = pygame.Surface((self.width, self.height))
        try:
            self.font = pygame.font.SysFont("consolas", 16)
        except Exception:
            self.font = None

    def render(self, pos, vel, hud=""):
        self.surface.fill(BACKGROUND)
        heading = np.arctan2(vel[:, 1], vel[:, 0])
        for (x, y), a in zip(pos, heading):
            self._draw_boid(x, y, a)
        if hud and self.font is not None:
            label = self.font.render(hud, True, HUD_COLOR)
            self.surface.blit(label, (10, 10))
        return self.surface

    def to_rgb_array(self):
        """Current frame as an (H, W, 3) uint8 array for gif/mp4 export."""
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def _draw_boid(self, x, y, a, size=6.0):
        tip = (x + math.cos(a) * size, y + math.sin(a) * size)
        left = (x + math.cos(a + 2.5) * size, y + math.sin(a + 2.5) * size)
        right = (x + math.cos(a - 2.5) * size, y + math.sin(a - 2.5) * size)
        pygame.draw.polygon(self.surface, BOID_COLOR, [tip, left, right])


class PygameView:
    """Interactive window for the live demo; delegates drawing to `Renderer`."""

    def __init__(self, width, height, title="Boids - ALife/Swarm M0"):
        pygame.init()
        self.screen = pygame.display.set_mode((int(width), int(height)))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.renderer = Renderer(width, height)

    def poll_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def draw(self, pos, vel, hud="", fps=60):
        surface = self.renderer.render(pos, vel, hud)
        self.screen.blit(surface, (0, 0))
        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
