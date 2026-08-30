"""Rendering for the M6 evolved creatures — kept separate from the physics so
evolution runs headless. CreatureRenderer draws the body (nodes + springs, muscles
highlighted) over a ground line, with a camera that scrolls to follow the creature
so its travel is visible; distance ticks scroll past to show it moving.
CreatureView wraps it in an interactive window.
"""
import numpy as np
import pygame

BACKGROUND = (14, 15, 20)
GROUND = (60, 64, 74)
TICK = (34, 36, 44)
STRUT = (150, 158, 170)
MUSCLE = (240, 130, 90)
NODE = (230, 232, 238)
HUD_COLOR = (200, 210, 225)


class CreatureRenderer:
    def __init__(self, width, height, scale=5.0):
        if not pygame.get_init():
            pygame.init()
        self.width = int(width)
        self.height = int(height)
        self.scale = float(scale)
        self.ground_y = self.height - 70
        self.surface = pygame.Surface((self.width, self.height))
        try:
            self.font = pygame.font.SysFont("consolas", 16)
        except Exception:
            self.font = None

    def _to_screen(self, wx, wy, cam_x):
        sx = (wx - cam_x) * self.scale + self.width / 2
        sy = self.ground_y - wy * self.scale
        return int(sx), int(sy)

    def render(self, body, hud=""):
        self.surface.fill(BACKGROUND)
        cam_x = float(body.com()[0])

        # scrolling distance ticks + ground
        span = self.width / self.scale
        first = int((cam_x - span / 2) // 50) * 50
        for k in range(int(span / 50) + 2):
            wx = first + k * 50
            sx, _ = self._to_screen(wx, 0, cam_x)
            pygame.draw.line(self.surface, TICK, (sx, 0), (sx, self.ground_y), 1)
            if self.font is not None:
                self.surface.blit(self.font.render(str(wx), True, TICK), (sx + 2, self.ground_y + 6))
        pygame.draw.line(self.surface, GROUND, (0, self.ground_y), (self.width, self.ground_y), 3)

        # springs (muscles current length shown by thickness), then nodes
        for s in range(len(body.springs)):
            i, j = body.springs[s]
            a = self._to_screen(body.pos[i, 0], body.pos[i, 1], cam_x)
            b = self._to_screen(body.pos[j, 0], body.pos[j, 1], cam_x)
            if body.is_muscle[s]:
                pygame.draw.line(self.surface, MUSCLE, a, b, 4)
            else:
                pygame.draw.line(self.surface, STRUT, a, b, 2)
        for p in body.pos:
            sx, sy = self._to_screen(p[0], p[1], cam_x)
            pygame.draw.circle(self.surface, NODE, (sx, sy), 5)

        if hud and self.font is not None:
            self.surface.blit(self.font.render(hud, True, HUD_COLOR), (10, 10))
        return self.surface

    def to_rgb_array(self):
        return np.transpose(pygame.surfarray.array3d(self.surface), (1, 0, 2))


class CreatureView:
    def __init__(self, width, height, title="Evolved Creatures - ALife/Swarm M6"):
        pygame.init()
        self.screen = pygame.display.set_mode((int(width), int(height)))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()
        self.renderer = CreatureRenderer(width, height)

    def poll_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def draw(self, body, hud="", fps=60):
        surface = self.renderer.render(body, hud)
        self.screen.blit(surface, (0, 0))
        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
