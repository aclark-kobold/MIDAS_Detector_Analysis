"""
Surface array: accidental (random) coincidences in a downbore-triggered readout.

One file, numpy only. Computes Table I1 (Appendix I) of the Surface Array
Detector Concept Design.

Setup
  - The downbore detector (non-directional) records a muon at time t_mu = 0 and
    triggers a readout of every surface hit within +/- W/2 of it.
  - Each surface detector fires at random at R events per second, so the number
    of random hits in the window is Poisson with mean lam = N_det * R * W.
  - Detectors are spread uniformly over a circle of radius ARRAY_RADIUS_M, with
    the borehole at the centre and the downbore detector DEPTH_M below it.

Timing test (front fit including the muon time)
  A shower front is a plane moving at c along the shower axis. For a direction
  u (unit vector pointing up toward the source, zenith <= THETA_MAX_DEG), the
  front reaches point x at t(x) = t0 - (u . x) / c. Fixing t(x_mu) = 0 at the
  downbore detector sets t0, so every surface hit has a predicted time.
  For each event we scan a grid of directions and count, for the best
  direction, how many random hits lie within +/- TOL_NS of their predicted
  time. An event with >= m such hits is a fake front with m surface hits + muon.

Outputs, per array size
  lam, P(>=3 random hits) (the trigger condition alone), and the fraction of
  all downbore triggers with a fake front of >= 2, 3 and 4 surface hits.

Run:   python accidental_coincidence_monte_carlo.py            (all sizes)
       python accidental_coincidence_monte_carlo.py 1000 1200  (chosen sizes)
Needs: numpy
Time:  about 2 to 3 minutes per array size (30,000 events, 0.25 deg grid).
"""
import math
import sys

import numpy as np

# ----------------------------------------------------------------------------
# Inputs (units in the comments)
# ----------------------------------------------------------------------------
C = 0.299792458              # speed of light, m/ns
RATE_HZ = 170.0              # random rate per surface detector, events/s (Appendix F)
WINDOW_NS = 20e3             # trigger window, +/- 10 us around the muon (ns)
TOL_NS = 100.0               # timing tolerance per hit (ns)
ARRAY_RADIUS_M = 1000.0      # array radius, 2 km diameter (m)
DEPTH_M = 1000.0             # downbore detector depth below the array centre (m)
THETA_MAX_DEG = 60.0         # largest zenith angle searched (deg)
GRID_STEP_DEG = 0.25         # direction grid step in zenith and azimuth (deg)
N_EVENTS = 30000             # simulated downbore triggers per array size
ARRAY_SIZES = [800, 1000, 1200, 1400, 1600]   # number of surface detectors


def direction_grid():
    """Unit vectors (pointing up toward the source) on a zenith/azimuth grid."""
    th = np.radians(np.arange(0.0, THETA_MAX_DEG + 1e-9, GRID_STEP_DEG))
    ph = np.radians(np.arange(0.0, 360.0, GRID_STEP_DEG))
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    TH, PH = TH.ravel(), PH.ravel()
    return np.stack([np.sin(TH) * np.cos(PH), np.sin(TH) * np.sin(PH), np.cos(TH)], 1)


def simulate(n_det, u, seed):
    """Fraction of triggers with a fake front of >= 2, 3, 4 surface hits."""
    rng = np.random.default_rng(seed)
    lam = n_det * RATE_HZ * WINDOW_NS * 1e-9
    # time the front reaches the downbore detector, relative to t0
    t_mu_rel = -(u @ np.array([0.0, 0.0, -DEPTH_M])) / C
    counts = {2: 0, 3: 0, 4: 0}
    for _ in range(N_EVENTS):
        k = rng.poisson(lam)
        if k < 2:
            continue
        # random hit positions (uniform over the disc) and times (uniform in the window)
        r = ARRAY_RADIUS_M * np.sqrt(rng.random(k))
        a = 2 * np.pi * rng.random(k)
        x = np.stack([r * np.cos(a), r * np.sin(a), np.zeros(k)], 1)
        t = (rng.random(k) - 0.5) * WINDOW_NS
        # predicted hit times for each direction, with the muon fixed at t = 0
        pred = -t_mu_rel[:, None] - (u @ x.T) / C
        n_ok = (np.abs(t[None, :] - pred) < TOL_NS).sum(1).max()
        for m in counts:
            counts[m] += n_ok >= m
    return lam, {m: v / N_EVENTS for m, v in counts.items()}


def main(sizes):
    u = direction_grid()
    print(f"{'Detectors':>9} {'lam':>5} {'P(>=3)':>7} {'2 hits':>8} {'3 hits':>8} {'4 hits':>9}")
    for n in sizes:
        lam, f = simulate(n, u, seed=n)
        p3 = 1 - math.exp(-lam) * (1 + lam + lam * lam / 2)
        print(f"{n:>9,} {lam:>5.1f} {p3:>7.0%} {f[2]:>8.1%} {f[3]:>8.2%} {f[4]:>9.3%}", flush=True)


if __name__ == "__main__":
    main([int(s) for s in sys.argv[1:]] or ARRAY_SIZES)
