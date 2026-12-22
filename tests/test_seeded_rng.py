"""PymunkProcess draws its thermal noise from its own seedable stream, not the process-global ``random``.

The jitter (inertial mode) and the Brownian kicks (overdamped mode) used the global ``random``, so a run could not be
repeated and two processes in one Python interfered with each other's draws.
"""
import random

import pytest

from viva_munk import core_import
from viva_munk.processes.multibody import PymunkProcess, build_microbe, make_rng

ENV = 200.0


def _trajectory(seed, brownian, ticks=25, interleave=None):
    p = PymunkProcess({'env_size': ENV, 'substeps': 10, 'brownian': brownian, 'jitter_per_second': 5.0,
                       'seed': seed}, core=core_import())
    rng = make_rng(1)  # the initial cell is the same every time: only the noise may differ
    aid, cell = build_microbe(rng, ENV, agent_id='c0', x=ENV / 2, y=ENV / 2, angle=0.3, length=2.0,
                              radius=0.5, density=0.02, velocity=(0, 0), speed_range=(0, 0))
    x = y = ENV / 2
    ang, path = 0.3, []
    for _ in range(ticks):
        if interleave:
            interleave()
        out = p.update({'segment_cells': {aid: {**cell, 'location': (x, y), 'angle': ang}}}, 1.0)
        d = out['segment_cells'][aid]
        dx, dy = d.get('location', (0.0, 0.0))
        x += dx
        y += dy
        ang += d.get('angle', 0.0)
        path.append((round(x, 9), round(y, 9), round(ang, 9)))
    return path


@pytest.mark.parametrize('brownian', [False, True])
def test_the_same_seed_gives_the_same_trajectory(brownian):
    assert _trajectory(7, brownian) == _trajectory(7, brownian)


@pytest.mark.parametrize('brownian', [False, True])
def test_a_different_seed_gives_a_different_trajectory(brownian):
    assert _trajectory(7, brownian) != _trajectory(8, brownian)


@pytest.mark.parametrize('brownian', [False, True])
def test_the_global_random_does_not_touch_a_seeded_process(brownian):
    """Reseeding or drawing from ``random`` between ticks (what another component in the same Python does)
    leaves a seeded process's trajectory unchanged."""
    quiet = _trajectory(7, brownian)
    noisy = _trajectory(7, brownian, interleave=lambda: (random.seed(random.random()), random.gauss(0, 1)))
    assert quiet == noisy


@pytest.mark.parametrize('brownian', [False, True])
def test_without_a_seed_runs_still_differ(brownian):
    assert _trajectory(None, brownian) != _trajectory(None, brownian)
