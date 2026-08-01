"""Rendering for the M2 Lenia field — kept separate from the sim so runs go
headless. `colorize` maps the [0,1] grid to RGB via a colormap (all the headless
exporter needs); `LeniaView` scales it into an interactive pygame window.
"""
import matplotlib
import numpy as np
import pygame

_CMAP = matplotlib.colormaps["magma"]


def colorize(grid):
    """Map a [0,1] field to an (H, W, 3) uint8 RGB image."""
    rgba = _CMAP(np.clip(grid, 0.0, 1.0))
    return (rgba[..., :3] * 255).astype(np.uint8)


class LeniaView:
    def __init__(self, width, height, scale=5, title="Lenia - ALife/Swarm M2"):
        pygame.init()
        self.scale = scale
        self.screen = pygame.display.set_mode((width * scale, height * scale))
        pygame.display.set_caption(title)
        self.clock = pygame.time.Clock()

    def poll_quit(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return True
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return True
        return False

    def draw(self, grid, fps=60):
        rgb = colorize(grid)
        # pygame surfarray wants (W, H, 3), so transpose the (H, W, 3) image.
        surf = pygame.surfarray.make_surface(np.transpose(rgb, (1, 0, 2)))
        surf = pygame.transform.scale(surf, self.screen.get_size())
        self.screen.blit(surf, (0, 0))
        pygame.display.flip()
        self.clock.tick(fps)

    def close(self):
        pygame.quit()
