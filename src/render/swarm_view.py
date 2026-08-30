"""Rendering for the M4 ant swarm — kept separate from the sim so runs go
headless. The two pheromone fields are drawn as a colour wash (home = warm, food
= green) so the self-organising trail is visible; ants ride on top, tinted by
whether they're searching or carrying. SwarmRenderer draws offscreen;
SwarmView wraps it in an interactive window.
"""
import numpy as np
import pygame

NEST_COLOR = (90, 150, 255)
FOOD_COLOR = (120, 230, 130)
SEARCHING = (170, 175, 185)
CARRYING = (245, 220, 90)
HUD_COLOR = (200, 210, 225)


class SwarmRenderer:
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

    def _field_surface(self, sim):
        fmax = sim.field.field_max
        home = np.clip(sim.field.home / fmax, 0.0, 1.0)
        food = np.clip(sim.field.food / fmax, 0.0, 1.0)
        rgb = np.zeros((sim.field.gh, sim.field.gw, 3))
        rgb[..., 0] = home * 210 + food * 20           # warm home trail
        rgb[..., 1] = food * 200 + home * 90           # green food trail
        rgb[..., 2] = food * 70 + home * 30
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        small = pygame.surfarray.make_surface(rgb.transpose(1, 0, 2))  # (gw, gh, 3)
        return pygame.transform.scale(small, (self.width, self.height))

    def render(self, sim, hud=""):
        self.surface.fill((10, 10, 14))
        self.surface.blit(self._field_surface(sim), (0, 0))
        pygame.draw.circle(self.surface, NEST_COLOR,
                           (int(sim.nest[0]), int(sim.nest[1])), int(sim.cfg.nest_radius), 3)
        pygame.draw.circle(self.surface, FOOD_COLOR,
                           (int(sim.food[0]), int(sim.food[1])), int(sim.cfg.food_radius), 3)
        carrying = sim.carrying
        for p in sim.pos[~carrying]:
            self.surface.set_at((int(p[0]), int(p[1])), SEARCHING)
        for p in sim.pos[carrying]:
            pygame.draw.circle(self.surface, CARRYING, (int(p[0]), int(p[1])), 2)
        if hud and self.font is not None:
            self.surface.blit(self.font.render(hud, True, HUD_COLOR), (10, 10))
        return self.surface

    def to_rgb_array(self):
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))


class SwarmView:
    def __init__(self, width, height, title="Stigmergic Ant Swarm - ALife/Swarm M4"):
        pygame.init()
        self.screen = pygame.display.set_mode((int(width), int(height)))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.renderer = SwarmRenderer(width, height)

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
