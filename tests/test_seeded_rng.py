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


def test_each_brownian_kick_is_a_new_draw():
    """One stream per process, advanced by every kick: a velocity function that restarted the seeded stream each tick
    would replay the same kick and still be 'reproducible'."""
    path = _trajectory(7, True)
    steps = {(round(b[0] - a[0], 9), round(b[1] - a[1], 9)) for a, b in zip(path, path[1:])}
    assert len(steps) > len(path) // 2, steps


_DEATHS_SCRIPT = """
import hashlib, json
from viva_munk import core_import
from viva_munk.processes.multibody import PymunkProcess

# A 5x5 sheet of overlapping circles (contacts: the solver's arbiter order follows the removal order) (what viva-multicell-blueprint-sim's MunkBackend drives), two cells dying in the
# same step every fifth tick, all noise from one seed.
p = PymunkProcess({'env_size': 50.0, 'substeps': 10, 'jitter_per_second': 50.0, 'damping_per_second': 0.85,
                   'seed': 5}, core=core_import())
agents = {str(i * 5 + j + 1): {'type': 'circle', 'location': (10.0 + i * 5, 10.0 + j * 5), 'velocity': (0.0, 0.0),
                               'angle': 0.0, 'radius': 2.82, 'mass': 25.0, 'inertia': 0.0}
          for i in range(5) for j in range(5)}
for tick in range(30):
    if tick % 5 == 4:
        for k in [str(2 + tick % 20), str(3 + (tick * 3) % 20)]:
            agents.pop(k, None)
    out = p.update({'circle_particles': {k: dict(v) for k, v in agents.items()}}, 1.0)['circle_particles']
    for k, d in out.items():
        a = agents[k]
        dx, dy = d.get('location', (0.0, 0.0))
        a['location'] = (a['location'][0] + dx, a['location'][1] + dy)
        dvx, dvy = d.get('velocity', (0.0, 0.0))          # the caller carries the velocity forward, as the backend does
        a['velocity'] = (a['velocity'][0] + dvx, a['velocity'][1] + dvy)
        a['angle'] += d.get('angle', 0.0)
print(hashlib.md5(json.dumps({k: [repr(float(c)) for c in a['location']] for k, a in sorted(agents.items())}).encode()).hexdigest())
"""


def test_several_deaths_in_one_step_are_reproducible_across_processes():
    import os
    import subprocess
    import sys

    def digest(hashseed):
        env = {**os.environ, 'PYTHONHASHSEED': hashseed}
        done = subprocess.run([sys.executable, '-c', _DEATHS_SCRIPT], capture_output=True, text=True, env=env, check=True)  # noqa: S603
        return done.stdout.strip().splitlines()[-1]

    digests = {h: digest(h) for h in ('1', '2', '3', 'random')}
    assert len(set(digests.values())) == 1, digests
