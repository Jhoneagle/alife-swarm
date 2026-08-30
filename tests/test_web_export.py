import importlib.util
import os
import re
import sys

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # web sim uses pygame; render offscreen

ROOT = os.path.join(os.path.dirname(__file__), "..")


def test_gallery_links_all_resolve():
    # the project page must not ship broken image links: every ../media/... it
    # references has to exist on disk.
    with open(os.path.join(ROOT, "docs", "index.html"), encoding="utf-8") as handle:
        html = handle.read()
    refs = re.findall(r'src="\.\./media/([^"]+)"', html)
    assert refs, "expected the gallery to embed media"
    for name in refs:
        assert os.path.exists(os.path.join(ROOT, "media", name)), f"missing media: {name}"


def _load_web_main():
    spec = importlib.util.spec_from_file_location("web_main", os.path.join(ROOT, "web", "main.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)                 # __main__ guard keeps the game loop from running
    return module


def test_web_boids_flocks_and_toggles():
    import numpy as np
    web = _load_web_main()

    sim = web.Boids(seed=1)
    start = sim.order()
    for _ in range(250):
        sim.step()
    assert np.isfinite(sim.pos).all()
    assert sim.order() > start + 0.3                # alignment on -> a flock emerges

    flat = web.Boids(seed=1)
    flat.w_align = 0.0
    for _ in range(250):
        flat.step()
    assert flat.order() < 0.3                        # alignment off -> stays disordered
