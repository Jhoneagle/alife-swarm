"""Rendering for the M3 forager — kept separate from the sim so evolution runs
headless. ForageRenderer draws to an offscreen surface; ForageView wraps it in an
interactive window. Food pellets glow; the agent is a triangle pointing along its
heading; obstacles are grey discs.
"""
import math

import numpy as np
import pygame

BACKGROUND = (12, 12, 16)
OBSTACLE = (70, 74, 82)
FOOD = (120, 220, 150)
FOOD_GLOW = (36, 66, 44)
AGENT = (240, 210, 120)
HUD_COLOR = (200, 210, 225)


class ForageRenderer:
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

    def render(self, sim, hud=""):
        self.surface.fill(BACKGROUND)
        for c, r in zip(sim.centers, sim.radii):
            pygame.draw.circle(self.surface, OBSTACLE, (int(c[0]), int(c[1])), int(r))
        for f in sim.food:
            fx, fy = int(f[0]), int(f[1])
            pygame.draw.circle(self.surface, FOOD_GLOW, (fx, fy), 16)
            pygame.draw.circle(self.surface, FOOD, (fx, fy), 6)
        self._draw_agent(sim)
        if hud and self.font is not None:
            self.surface.blit(self.font.render(hud, True, HUD_COLOR), (10, 10))
        return self.surface

    def to_rgb_array(self):
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def _draw_agent(self, sim):
        x, y = float(sim.pos[0]), float(sim.pos[1])
        h = sim.heading
        size = sim.cfg.agent_radius
        tip = (x + math.cos(h) * size * 1.7, y + math.sin(h) * size * 1.7)
        left = (x + math.cos(h + 2.4) * size, y + math.sin(h + 2.4) * size)
        right = (x + math.cos(h - 2.4) * size, y + math.sin(h - 2.4) * size)
        pygame.draw.polygon(self.surface, AGENT, [tip, left, right])


class ForageView:
    def __init__(self, width, height, title="NEAT Forager - ALife/Swarm M3"):
        pygame.init()
        self.screen = pygame.display.set_mode((int(width), int(height)))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.renderer = ForageRenderer(width, height)

    def poll_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def draw(self, sim, hud="", fps=60):
        surface = self.renderer.render(sim, hud)
        self.screen.blit(surface, (0, 0))
        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
