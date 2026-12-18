"""
Light yield of one Midas surface array detector, bar design, in photoelectrons (pe).
Compares the baseline (one straight fiber per bar) with the looped alternative.

Detector: 20 extruded scintillator bars, each 1.0 m x 5 cm x 1 cm, with a TiO2
reflective coating and a center hole. A 1 mm Y-11 WLS fiber runs through the
hole of each bar. All fiber ends reach one onsemi MicroFC-60035-SMT SiPM
(6 x 6 mm, 35 um cells) through a straight fiber guide at the near end of the
bars; the SiPM sits at the bottom of the guide, below the bar stack.

  Baseline (single): one fiber per bar, far end mirrored, near end at the SiPM.
                     20 fibers, 20 ends at the SiPM.
  Alternative (looped): each fiber runs through one bar, makes a U-turn
                     (125 mm radius) and returns through the bar five over
                     (1-6 ... 5-10, 11-16 ... 15-20). 10 fibers, 20 ends.

Same light budget as the borehole spec sheet (Table 6 and Appendix D), except:
  - Pf, the fraction of scintillation light absorbed by the fiber, is
    simulated for a fiber at the center of a 5 cm x 1 cm bar with diffuse
    (TiO2) walls;
  - transport to the SiPM follows each design's fiber path.

Steps
  1. Energy deposited:      E = dE/dx * path, dE/dx = 2.0 MeV/cm
  2. Fiber capture Pf(x):   photon Monte Carlo across one bar
  3. Light per MeV:         k0(x) = Y * Pf(x) * eta * ft * kappa * PDE
  4. Transport to SiPM:     T(bar, z) for each design
  5. Photoelectrons:        n ~ Poisson(E * k0 * T); report the median
"""
import numpy as np

rng = np.random.default_rng(1)

# ---- Detector geometry (proposed) ----
NB = 20            # number of bars
BW = 0.05          # bar width, m
BT = 0.010         # bar thickness, m
L = 1.0            # bar length, m
D_FIB = 1.0e-3     # fiber diameter, m
OFF = 5            # looped design: fiber pairs bars OFF apart
U = np.pi * OFF * BW / 2          # fiber length in one U-turn (125 mm radius), m
Y_STACK = 0.057    # top inner wall to the top of the bar stack, m (drawing)
Y_SIPM = 1.179     # top inner wall to the SiPM, m (drawing)
G_X = 0.08         # fiber length across the guide and into the SiPM, m (estimate)

# ---- Light budget, same values as the borehole sheet (Table 6) ----
Y = 10_000         # scintillation photons per MeV (EJ-200 value)
ETA = 0.80         # fiber re-emission efficiency
FT = 0.108         # fraction trapped in the fiber, both directions
KAPPA = 0.90       # fiber bundle to SiPM coupling
PDE = 0.357        # MicroFC 35 um cells, 476 nm, 5.0 V overvoltage
LAM_F = 3.5        # fiber attenuation length, m
R_M = 0.85         # far-end mirror reflectivity (single design)
DEDX = 2.0         # MeV per cm, minimum ionizing
N_CELLS = 18_980   # microcells in the MicroFC-60035

# ---- Optical properties of the bar ----
RHO = 0.95         # diffuse reflectivity of the TiO2 coating
LAM_B = 3.8        # bulk attenuation length, m
ABS_FIB = 0.90     # chance a photon reaching the fiber is absorbed


def fiber_capture(x0, n=40_000):
    """Fraction of scintillation photons absorbed by the fiber, for light made
    at x0 (m) from the bar center line. The fiber (radius 0.5 mm) sits at the
    center of the cross section; the hole wall is treated as transparent. All
    outer surfaces reflect diffusely. Only the cross section (x, z) is
    tracked; path lengths are 3D."""
    rf = D_FIB / 2
    x = np.full(n, x0)
    z = rng.uniform(0, BT, n) - BT / 2            # z measured from the bar center
    # start outside the fiber
    inside = x**2 + z**2 < rf**2
    z[inside] = np.sign(z[inside] + 1e-12) * (rf + 1e-5)
    cz = rng.uniform(-1, 1, n)
    sx = np.sqrt(1 - cz**2) * np.cos(rng.uniform(0, 2 * np.pi, n))
    alive = np.ones(n, bool)
    caught = np.zeros(n, bool)
    while alive.any():
        i = np.flatnonzero(alive)
        # distance to the walls
        tz = np.where(cz[i] > 0, BT / 2 - z[i], z[i] + BT / 2) / np.maximum(np.abs(cz[i]), 1e-12)
        tx = np.where(sx[i] > 0, BW / 2 - x[i], x[i] + BW / 2) / np.maximum(np.abs(sx[i]), 1e-12)
        tw = np.minimum(tz, tx)
        # distance to the fiber circle (projected direction, 3D length)
        a2 = sx[i]**2 + cz[i]**2
        b = x[i] * sx[i] + z[i] * cz[i]
        c = x[i]**2 + z[i]**2 - rf**2
        disc = b**2 - a2 * c
        tf = np.where((disc > 0) & (b < 0), (-b - np.sqrt(np.maximum(disc, 0))) / np.maximum(a2, 1e-12), np.inf)
        hit_f = tf < tw
        t = np.where(hit_f, tf, tw)
        lost = rng.exponential(LAM_B, i.size) < t
        alive[i[lost]] = False
        keep = ~lost
        i, t, hit_f, tz_, tx_ = i[keep], t[keep], hit_f[keep], tz[keep], tx[keep]
        x[i] += t * sx[i]
        z[i] += t * cz[i]
        # fiber hit: absorbed, or passes on (no change of direction)
        absorbed = hit_f & (rng.random(i.size) < ABS_FIB)
        caught[i[absorbed]] = True
        alive[i[absorbed]] = False
        through = hit_f & ~absorbed
        # step through the fiber for photons not absorbed
        if through.any():
            j = i[through]
            a2j = sx[j]**2 + cz[j]**2
            bj = x[j] * sx[j] + z[j] * cz[j]
            x[j] += (-2 * bj / a2j + 1e-6) * sx[j]
            z[j] += (-2 * bj / a2j + 1e-6) * cz[j]
        wall = ~hit_f
        i, tz_, tx_ = i[wall], tz_[wall], tx_[wall]
        hit_z = tz_ <= tx_
        refl = rng.random(i.size) < RHO
        alive[i[~refl]] = False
        i, hit_z = i[refl], hit_z[refl]
        c_ = np.sqrt(rng.random(i.size))
        s_ = np.sqrt(1 - c_**2) * np.cos(rng.uniform(0, 2 * np.pi, i.size))
        zf, xf = i[hit_z], i[~hit_z]
        cz[zf] = np.where(cz[zf] > 0, -c_[hit_z], c_[hit_z]); sx[zf] = s_[hit_z]
        sx[xf] = np.where(sx[xf] > 0, -c_[~hit_z], c_[~hit_z]); cz[xf] = s_[~hit_z]
        z[i] = np.clip(z[i], -BT / 2, BT / 2); x[i] = np.clip(x[i], -BW / 2, BW / 2)
    return caught.mean()


def guide_length(i):
    """Fiber length from the near end of bar i to the SiPM, m (estimate)."""
    y = Y_STACK + (i + 0.5) * BW
    return G_X + (Y_SIPM - y)


def partner(i):
    """Looped design: bar sharing a fiber with bar i (0-based)."""
    return np.where(i % (2 * OFF) < OFF, i + OFF, i - OFF)


def transport(i, z, design):
    """Fraction of trapped light reaching the SiPM, for light made in bar i at
    distance z (m) from the near end. Half the trapped light goes each way."""
    g = guide_length(i)
    if design == "single":
        return 0.5 * np.exp(-(z + g) / LAM_F) + 0.5 * R_M * np.exp(-((L - z) + L + g) / LAM_F)
    p = partner(i)
    return 0.5 * np.exp(-(z + g) / LAM_F) + 0.5 * np.exp(-((L - z) + U + L + guide_length(p)) / LAM_F)


def fiber_length(design):
    """Total WLS fiber per detector, m (without spares or trimming)."""
    bars = np.arange(NB)
    if design == "single":
        return float(np.sum(L + guide_length(bars)))
    first = bars[bars % (2 * OFF) < OFF]
    return float(np.sum(2 * L + U + guide_length(first) + guide_length(first + OFF)))


PF_CACHE = {}


def pf_table():
    if "pf" not in PF_CACHE:
        xs = np.linspace(0, BW / 2 * 0.999, 21)
        PF_CACHE["xs"] = xs
        PF_CACHE["pf"] = np.array([fiber_capture(x) for x in xs])
    return PF_CACHE["xs"], PF_CACHE["pf"]


def run(design, n_tracks=400_000, slanted=False):
    xs, pf = pf_table()
    bar = rng.integers(0, NB, n_tracks)
    x = rng.uniform(0, BW / 2, n_tracks)
    z = rng.uniform(0, L, n_tracks)
    if slanted:
        cos_t = rng.random(n_tracks) ** 0.25      # cos^2 zenith on a flat detector
        path_cm = BT * 100 / cos_t
    else:
        path_cm = np.full(n_tracks, BT * 100)
    E = DEDX * path_cm
    k0 = Y * np.interp(x, xs, pf) * ETA * FT * KAPPA * PDE
    T = transport(bar, z, design)
    n = rng.poisson(E * k0 * T)
    # median per bar, to show the spread from the guide length
    per_bar = [np.median(n[bar == b]) for b in range(NB)]
    return dict(pf_center=pf[0], pf_edge=pf[-1], pf_mean=pf.mean(),
                k0_mean=Y * pf.mean() * ETA * FT * KAPPA * PDE,
                T_mean=T.mean(), T_min=T.min(), T_max=T.max(),
                median=np.median(n), p16=np.percentile(n, 16), p84=np.percentile(n, 84),
                p1=np.percentile(n, 1), bar_min=min(per_bar), bar_max=max(per_bar))


if __name__ == "__main__":
    for design in ("single", "looped"):
        print(f"== {design}: fiber per detector {fiber_length(design):.1f} m")
        for slanted in (False, True):
            r = run(design, slanted=slanted)
            tag = "cos^2 zenith" if slanted else "vertical"
            print(f"  {tag}: Pf over fiber {r['pf_center']:.3f}, at bar edge {r['pf_edge']:.3f}, mean {r['pf_mean']:.3f}; "
                  f"k0 {r['k0_mean']:.1f} pe/MeV; T mean {r['T_mean']:.2f} (range {r['T_min']:.2f}-{r['T_max']:.2f}); "
                  f"median {r['median']:.0f} pe (16-84%: {r['p16']:.0f}-{r['p84']:.0f}; 1st percentile {r['p1']:.0f}); "
                  f"bar medians {r['bar_min']:.0f}-{r['bar_max']:.0f}")
    n = 200
    print(f"SiPM saturation at {n} pe: {1 - N_CELLS * (1 - np.exp(-n / N_CELLS)) / n:.1%}")
