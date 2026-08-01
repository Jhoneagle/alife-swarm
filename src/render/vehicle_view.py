"""Rendering for the M1 subsumption vehicle — kept separate from the sim so runs
go headless. VehicleRenderer draws to an offscreen surface; VehicleView wraps it
in an interactive window. The vehicle is tinted by its currently active layer so
you can *see* which competence is in control.
"""
import math

import numpy as np
import pygame

BACKGROUND = (12, 12, 16)
OBSTACLE = (70, 74, 82)
LIGHT_CORE = (255, 226, 140)
HUD_COLOR = (200, 210, 225)
LAYER_COLOR = {
    "avoid": (255, 110, 110),
    "seek": (140, 220, 160),
    "wander": (140, 180, 240),
    "idle": (160, 160, 160),
}


class VehicleRenderer:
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
        self._draw_light(sim)
        for c, r in zip(sim.centers, sim.radii):
            pygame.draw.circle(self.surface, OBSTACLE, (int(c[0]), int(c[1])), int(r))
        self._draw_vehicle(sim)
        if hud and self.font is not None:
            self.surface.blit(self.font.render(hud, True, HUD_COLOR), (10, 10))
        return self.surface

    def to_rgb_array(self):
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))

    def _draw_light(self, sim):
        lx, ly = int(sim.light[0]), int(sim.light[1])
        for radius, color in ((95, (38, 36, 22)), (58, (72, 66, 34)), (28, (160, 142, 62))):
            pygame.draw.circle(self.surface, color, (lx, ly), radius)
        pygame.draw.circle(self.surface, LIGHT_CORE, (lx, ly), 12)

    def _draw_vehicle(self, sim):
        x, y = float(sim.pos[0]), float(sim.pos[1])
        h = sim.heading
        size = sim.cfg.vehicle_radius
        color = LAYER_COLOR.get(sim.active_layer, (200, 200, 200))
        tip = (x + math.cos(h) * size * 1.6, y + math.sin(h) * size * 1.6)
        left = (x + math.cos(h + 2.4) * size, y + math.sin(h + 2.4) * size)
        right = (x + math.cos(h - 2.4) * size, y + math.sin(h - 2.4) * size)
        pygame.draw.polygon(self.surface, color, [tip, left, right])


class VehicleView:
    def __init__(self, width, height, title="Subsumption Vehicle - ALife/Swarm M1"):
        pygame.init()
        self.screen = pygame.display.set_mode((int(width), int(height)))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.renderer = VehicleRenderer(width, height)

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
