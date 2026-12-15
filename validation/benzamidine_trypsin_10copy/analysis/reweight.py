"""Reweight the trypsin + 10 BEN LiGaMD benchmark (ligamd-openmm).

Recovers the unbiased free energy profile, the standard-state binding free
energy and the unbiased k_off from the boosted trajectories.

Collective variable
-------------------
d = min over the 10 benzamidine molecules of the N1/N2 -- Asp189:CG distance,
i.e. how close the *nearest* ligand is to the S1 site.  The ten copies are
indistinguishable, so site occupancy -- not the identity of the occupant -- is
the physical coordinate.  Values come from analyze.py's per-replica
<run>_distances.csv (columns mol0_A .. mol9_A, already minimum-image).

Reweighting
-----------
Gaussian-approximated cumulant expansion to second order, the estimator used
for GaMD/LiGaMD (Miao, Sinko, Pierce, Hamelberg, Amaro, McCammon,
JCTC 2014, 10, 2677):

    p(A_j) = p*(A_j) <exp(beta dV)>_j / sum_i p*(A_i) <exp(beta dV)>_i
    ln <exp(beta dV)>_j = sum_k beta^k C_k / k!

with C1 = <dV>, C2 = var(dV), C3 the third cumulant, all evaluated inside bin
j.  First, second and third order are all computed so the truncation can be
checked; second order is the reported one.  The exponential average is also
computed -- it is the exact estimator but dominated by the few highest-dV
frames, so it is a diagnostic, not the answer.

Only production frames are used: the boost parameters are still being updated
during GaMD equilibration, so those frames are not drawn from a single
well-defined biased ensemble.

Binding free energy
-------------------
The site is bound for d < d_cut.  With N ligands in a box of volume V,

    K_a = (p_B / p_U) / [L],    [L] = (N - p_B) / (N_A V)
    dG0 = -kT ln(K_a * C0),     C0 = 1 M

Kinetics
--------
Kramers' rate theory, as in LiGaMD:

    k_off = k_off* (w_m w_b) / (w*_m w*_b) exp[-beta (dF_off - dF*_off)]

starred quantities from the modified (boosted) profile, unstarred from the
reweighted one.  w are curvatures of the free energy at the bound minimum and
at the barrier top (the mass prefactor cancels in the ratio), dF_off is the
barrier height measured from the bound minimum.  k_off* = 1 / <tau*>, the mean
boosted residence time.

usage: reweight.py --out DIR DIST_CSV [DIST_CSV ...]
       (each DIST_CSV must sit next to the run it came from, or pass --runs)
"""
import argparse
import csv
import os
import sys

import numpy as np

KB = 0.001987204259  # kcal/mol/K
NA = 6.02214076e23
COORD_INTERVAL = 5000  # steps between trajectory frames
N_LIGANDS = 10


# ---------------------------------------------------------------- input ----

def read_boost(path, keep_every=COORD_INTERVAL):
    """step -> total boost dV1+dV2, for steps on the trajectory grid."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            # leading empty field: [''  ntwx step E1 E2 w1 w2 dV1 dV2 k1 k2]
            if len(f) < 9:
                continue
            try:
                step = int(f[2])
            except ValueError:
                continue
            if step % keep_every:
                continue
            out[step] = float(f[7]) + float(f[8])
    return out


def read_cv(path):
    """(step, time_ns, production mask, CV) from an analyze.py distances CSV."""
    steps, t, prod, cv = [], [], [], []
    with open(path) as fh:
        for row in csv.DictReader(fh):
            steps.append(int(row['step']))
            t.append(float(row['time_ns']))
            prod.append(row['production'] in ('1', 'True', 'true'))
            cv.append(min(float(row['mol%d_A' % m]) for m in range(N_LIGANDS)))
    return (np.array(steps), np.array(t), np.array(prod, bool), np.array(cv))


def read_volume(path):
    """mean production box volume in nm^3, from analyze.py's summary.csv."""
    with open(path) as fh:
        for row in csv.DictReader(fh):
            yield float(row['volume_nm3'])


# ---------------------------------------------------------- reweighting ----

def cumulant_pmf(cv, dv, edges, kT, order=2):
    """Reweighted PMF (kcal/mol) on `edges`; NaN where a bin is empty."""
    idx = np.digitize(cv, edges) - 1
    nb = len(edges) - 1
    beta = 1.0 / kT
    logw = np.full(nb, np.nan)
    counts = np.zeros(nb)
    for j in range(nb):
        s = dv[idx == j]
        counts[j] = s.size
        if s.size < 2:
            continue
        c1 = s.mean()
        c2 = s.var(ddof=1)
        term = beta * c1
        if order >= 2:
            term += 0.5 * beta ** 2 * c2
        if order >= 3:
            m = s - c1
            c3 = (m ** 3).mean() * s.size ** 2 / max((s.size - 1) * (s.size - 2), 1)
            term += beta ** 3 * c3 / 6.0
        logw[j] = term
    ok = counts >= 2
    logp = np.full(nb, np.nan)
    logp[ok] = np.log(counts[ok] / counts[ok].sum()) + logw[ok]
    logp[ok] -= logp[ok].max()
    p = np.zeros(nb)
    p[ok] = np.exp(logp[ok])
    p /= p.sum()
    pmf = np.full(nb, np.nan)
    pmf[p > 0] = -kT * np.log(p[p > 0])
    pmf -= np.nanmin(pmf)
    return pmf, p, counts


def replica_weights(cv, dv, edges, kT, order=2):
    """Unbiased p(bin) for ONE replica, plus counts and the size of the third
    cumulant term (the truncation diagnostic).

    Each replica fixes its own E and k at the end of its own equilibration, so
    each is a different biased ensemble.  Frames from different replicas must
    not go into one histogram before reweighting: the per-bin dV distribution
    would be a mixture, the cumulant expansion assumes it is not, and the third
    cumulant blows up.
    """
    idx = np.digitize(cv, edges) - 1
    nb = len(edges) - 1
    beta = 1.0 / kT
    counts = np.zeros(nb)
    logw = np.full(nb, -np.inf)
    c3term = np.zeros(nb)
    for j in range(nb):
        s = dv[idx == j]
        counts[j] = s.size
        if s.size < 2:
            continue
        c1 = s.mean()
        c2 = s.var(ddof=1)
        term = beta * c1
        if order >= 2:
            term += 0.5 * beta ** 2 * c2
        m = s - c1
        n = s.size
        if n > 2:
            c3 = (m ** 3).sum() * n / ((n - 1) * (n - 2))
            c3term[j] = beta ** 3 * c3 / 6.0
        if order >= 3:
            term += c3term[j]
        logw[j] = term
    ok = counts >= 2
    p = np.zeros(nb)
    if ok.any():
        lg = np.log(counts[ok]) + logw[ok]
        lg -= lg.max()
        p[ok] = np.exp(lg)
        p /= p.sum()
    return p, counts, c3term


def exponential_pmf(cv, dv, edges, kT):
    """Exact (unexpanded) exponential-average reweighting -- diagnostic only."""
    idx = np.digitize(cv, edges) - 1
    nb = len(edges) - 1
    beta = 1.0 / kT
    w = np.exp(beta * (dv - dv.max()))
    p = np.zeros(nb)
    for j in range(nb):
        p[j] = w[idx == j].sum()
    p /= p.sum()
    pmf = np.full(nb, np.nan)
    pmf[p > 0] = -kT * np.log(p[p > 0])
    pmf -= np.nanmin(pmf)
    return pmf, p


def modified_pmf(cv, edges, kT):
    """PMF of the biased ensemble itself (no reweighting)."""
    counts, _ = np.histogram(cv, bins=edges)
    p = counts / counts.sum()
    pmf = np.full(len(p), np.nan)
    pmf[p > 0] = -kT * np.log(p[p > 0])
    pmf -= np.nanmin(pmf)
    return pmf, p


def anharmonicity(s, nbin=50):
    """Gamma of a distribution: S_gauss - S (0 for a Gaussian)."""
    if s.size < 10 or s.std() == 0:
        return np.nan
    h, e = np.histogram(s, bins=nbin, density=True)
    w = e[1] - e[0]
    h = h[h > 0]
    S = -(h * np.log(h) * w).sum()
    Sg = 0.5 * np.log(2 * np.pi * np.e * s.var())
    return Sg - S


# -------------------------------------------------------------- kinetics ----

def well_and_barrier(pmf, centers, bound_max, search_max):
    """(x_min, F_min, x_barrier, F_barrier) for the bound well and the first
    barrier out of it."""
    ok = np.isfinite(pmf)
    inw = ok & (centers <= bound_max)
    if not inw.any():
        return None
    i_min = np.flatnonzero(inw)[np.nanargmin(pmf[inw])]
    region = ok & (centers > centers[i_min]) & (centers <= search_max)
    if not region.any():
        return None
    i_bar = np.flatnonzero(region)[np.nanargmax(pmf[region])]
    return i_min, i_bar


def curvature(pmf, centers, i, half=3):
    """|d2F/dx2| from a parabola fit around index i (kcal/mol/A^2)."""
    lo, hi = max(i - half, 0), min(i + half + 1, len(pmf))
    x, y = centers[lo:hi], pmf[lo:hi]
    m = np.isfinite(y)
    if m.sum() < 3:
        return np.nan
    a = np.polyfit(x[m], y[m], 2)[0]
    return abs(2 * a)


# ------------------------------------------------------------------ main ----

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('csvs', nargs='+')
    ap.add_argument('--out', default='reweight_out')
    ap.add_argument('--runs', nargs='*', default=None,
                    help='run dirs holding gamd.log, in the same order')
    ap.add_argument('--temperature', type=float, default=300.0)
    ap.add_argument('--bin', type=float, default=0.25, help='CV bin width (A)')
    ap.add_argument('--cv-max', type=float, default=30.0)
    ap.add_argument('--bound-cut', type=float, default=3.7)
    ap.add_argument('--min-count', type=int, default=20)
    ap.add_argument('--dwell', type=float, default=5.0,
                    help='ns the site must stay empty to count as dissociated')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--summary', default=os.path.expanduser(
        '~/ligamd_bench/analysis/out6/summary.csv'),
        help="analyze.py summary.csv, for the mean production box volume")
    ap.add_argument('--seed', type=int, default=20261212)
    args = ap.parse_args()

    kT = KB * args.temperature
    os.makedirs(args.out, exist_ok=True)
    edges = np.arange(0.0, args.cv_max + args.bin, args.bin)
    centers = 0.5 * (edges[:-1] + edges[1:])

    runs = args.runs
    if not runs:
        runs = []
        for c in args.csvs:
            name = os.path.basename(c).split('_distances.csv')[0]
            runs.append(os.path.join(os.path.expanduser('~/ligamd_bench/tests'),
                                     name, 'output'))

    per = []
    for csv_path, run in zip(args.csvs, runs):
        name = os.path.basename(csv_path).split('_distances.csv')[0]
        steps, t, prod, cv = read_cv(csv_path)
        boost = read_boost(os.path.join(run, 'gamd.log'))
        dv = np.array([boost.get(s, np.nan) for s in steps])
        good = prod & np.isfinite(dv)
        miss = int((prod & ~np.isfinite(dv)).sum())
        per.append(dict(name=name, cv=cv[good], dv=dv[good], t=t[good],
                        cv_all=cv, t_all=t, prod=prod, missing=miss))
        print('%-22s %6d production frames, %d without a boost record, '
              'dV %6.2f +- %5.2f kcal/mol, anharmonicity %.3f'
              % (name, good.sum(), miss, dv[good].mean(), dv[good].std(),
                 anharmonicity(dv[good])), file=sys.stderr)

    cv_all = np.concatenate([p['cv'] for p in per])
    dv_all = np.concatenate([p['dv'] for p in per])
    nb = len(centers)
    R = len(per)

    # reweight each replica on its own, then average the unbiased densities
    # with equal weight (every replica is 500 ns of production)
    P = np.zeros((R, nb))
    C = np.zeros((R, nb))
    C3 = np.zeros((R, nb))
    P1 = np.zeros((R, nb))
    P3 = np.zeros((R, nb))
    for i, prep in enumerate(per):
        P[i], C[i], C3[i] = replica_weights(prep['cv'], prep['dv'], edges, kT, 2)
        P1[i], _, _ = replica_weights(prep['cv'], prep['dv'], edges, kT, 1)
        P3[i], _, _ = replica_weights(prep['cv'], prep['dv'], edges, kT, 3)

    def combine(Parr):
        q = Parr.sum(0) / R
        return q / q.sum() if q.sum() > 0 else q

    p2, p1, p3 = combine(P), combine(P1), combine(P3)
    counts = C.sum(0)

    def to_pmf(q):
        f = np.full(nb, np.nan)
        f[q > 0] = -kT * np.log(q[q > 0])
        f -= np.nanmin(f)
        return f

    pmf2, pmf1, pmf3 = to_pmf(p2), to_pmf(p1), to_pmf(p3)
    pmfx, _ = exponential_pmf(cv_all, dv_all, edges, kT)
    pmfm, pm = modified_pmf(cv_all, edges, kT)

    thin = counts < args.min_count
    for a in (pmf1, pmf2, pmf3, pmfx):
        a[thin] = np.nan
    for q in (p1, p2, p3):
        q[thin] = 0.0
        if q.sum() > 0:
            q /= q.sum()

    # ---- binding free energy
    vol_nm3 = float(np.mean(list(read_volume(args.summary))))
    V_L = vol_nm3 * 1e-24  # litres
    bound = centers < args.bound_cut

    def dG(p):
        pB = p[bound].sum()
        pU = 1.0 - pB
        if pB <= 0 or pU <= 0:
            return np.nan, np.nan
        conc = (N_LIGANDS - pB) / (NA * V_L)
        Ka = (pB / pU) / conc
        return -kT * np.log(Ka), conc

    dG2, conc = dG(p2)
    dGm, _ = dG(pm)

    # bootstrap over replicas
    rng = np.random.default_rng(args.seed)
    boot = []
    for _ in range(args.boot):
        pick = rng.integers(0, R, R)
        pb = P[pick].sum(0) / R
        cb = C[pick].sum(0)
        pb[cb < args.min_count] = 0.0
        if pb.sum() <= 0:
            continue
        pb = pb / pb.sum()
        g, _ = dG(pb)
        boot.append(g)
    boot = np.array([b for b in boot if np.isfinite(b)])

    # per-replica dG, and the size of the neglected third-cumulant term
    per_dG = []
    for i, prep in enumerate(per):
        q = P[i].copy()
        q[C[i] < args.min_count] = 0.0
        if q.sum() > 0:
            q = q / q.sum()
        g, _ = dG(q)
        w = C[i] >= args.min_count
        c3 = np.abs(C3[i][w]).max() * kT if w.any() else np.nan
        per_dG.append((prep['name'], g, c3,
                       float(prep['dv'].mean()), float(prep['dv'].std())))

    # ---- kinetics
    wb_r = well_and_barrier(pmf2, centers, args.bound_cut + 1.0, 15.0)
    wb_m = well_and_barrier(pmfm, centers, args.bound_cut + 1.0, 15.0)

    with open(os.path.join(args.out, 'pmf.csv'), 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['d_A', 'counts', 'pmf_modified', 'pmf_cum1', 'pmf_cum2',
                    'pmf_cum3', 'pmf_expavg'])
        for i, c in enumerate(centers):
            w.writerow(['%.3f' % c, int(counts[i]),
                        *['%.4f' % v if np.isfinite(v) else ''
                          for v in (pmfm[i], pmf1[i], pmf2[i], pmf3[i], pmfx[i])]])

    res = dict(kT=kT, vol_nm3=vol_nm3, conc=conc, dG2=dG2, dGm=dGm,
               boot=boot, pmf2=pmf2, pmfm=pmfm, pmf1=pmf1, pmf3=pmf3,
               pmfx=pmfx, centers=centers, counts=counts,
               wb_r=wb_r, wb_m=wb_m, per=per, edges=edges)
    np.save(os.path.join(args.out, 'reweight.npy'), res, allow_pickle=True)

    print()
    print('mean box volume      %.1f nm^3   -> [BEN] = %.4f M' % (vol_nm3, conc))
    print('dG_bind (reweighted) %7.2f kcal/mol' % dG2)
    if boot.size:
        print('   replica bootstrap  %.2f  (95%% CI %.2f .. %.2f, n=%d)'
              % (boot.mean(), np.percentile(boot, 2.5),
                 np.percentile(boot, 97.5), boot.size))
    print('dG_bind (biased, no reweighting) %7.2f kcal/mol' % dGm)
    print()
    print('%-22s %10s %12s %16s' % ('replica', 'dG kcal/mol', 'max |C3| term',
                                    'dV mean +- sd'))
    for name, g, c3, m, sd in per_dG:
        print('%-22s %10s %12.1f %9.2f +- %5.2f'
              % (name, '%.2f' % g if np.isfinite(g) else 'n/a', c3, m, sd))
    # how much does the answer depend on where the bound state is cut?
    print()
    print('dG_bind vs the bound-state cutoff (the PMF well runs to ~5 A):')
    print('   %8s %12s %10s %10s' % ('cut A', 'dG kcal/mol', 'p_bound', 'p_unbound'))
    scan = []
    for cut in np.arange(3.0, 7.01, 0.5):
        b = centers < cut
        pB = p2[b].sum()
        pU = 1.0 - pB
        if pB <= 0 or pU <= 0:
            continue
        cc = (N_LIGANDS - pB) / (NA * V_L)
        g = -kT * np.log((pB / pU) / cc)
        scan.append((cut, g, pB, pU))
        print('   %8.1f %12.2f %10.4g %10.4g' % (cut, g, pB, pU))
    with open(os.path.join(args.out, 'dg_vs_cutoff.csv'), 'w', newline='') as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(['bound_cutoff_A', 'dG_kcal_per_mol', 'p_bound', 'p_unbound'])
        for row in scan:
            wcsv.writerow(['%.1f' % row[0], '%.2f' % row[1],
                           '%.6g' % row[2], '%.6g' % row[3]])

    # ---- boosted residence time of the S1 site, from the same CV
    print()
    print('boosted residence of the S1 site (CV < %.1f A, %.0f ns dwell to call it '
          'empty):' % (args.bound_cut, args.dwell))
    taus = []
    for prep in per:
        cv_p, t_p = prep['cv'], prep['t']
        dt = np.median(np.diff(t_p))
        need = max(int(round(args.dwell / dt)), 1)
        empty = cv_p > args.bound_cut
        if empty[:need].all():
            print('   %-22s site already empty at production start (censored)'
                  % prep['name'])
            continue
        ev = None
        for i in range(len(empty) - need):
            if empty[i:i + need].all():
                ev = t_p[i] - t_p[0]
                break
        if ev is None:
            print('   %-22s still occupied at the end (censored)' % prep['name'])
            continue
        taus.append(ev)
        print('   %-22s tau* = %6.1f ns' % (prep['name'], ev))
    if taus:
        tau = float(np.mean(taus))
        koff_star = 1e9 / tau
        print('   mean tau* = %.1f ns over %d uncensored replicas  ->  '
              'k_off* = %.3e s^-1' % (tau, len(taus), koff_star))

    print()
    print('truncation check -- barrier out of the bound well, same bins:')
    for lbl, a in (('1st order', pmf1), ('2nd order', pmf2),
                   ('3rd order', pmf3), ('exp average', pmfx)):
        if not wb_r:
            continue
        i_min, i_bar = wb_r
        if np.isfinite(a[i_bar]) and np.isfinite(a[i_min]):
            print('   %-12s well %5.2f A   barrier %5.2f A   dF_off %6.2f'
                  % (lbl, centers[i_min], centers[i_bar], a[i_bar] - a[i_min]))
        else:
            print('   %-12s barrier not resolved' % lbl)
    if wb_r and wb_m:
        im_r, ib_r = wb_r
        im_m, ib_m = wb_m
        dF = pmf2[ib_r] - pmf2[im_r]
        dFm = pmfm[ib_m] - pmfm[im_m]
        cm_r, cb_r = curvature(pmf2, centers, im_r), curvature(pmf2, centers, ib_r)
        cm_m, cb_m = curvature(pmfm, centers, im_m), curvature(pmfm, centers, ib_m)
        ratio = np.sqrt((cm_r * cb_r) / (cm_m * cb_m))
        factor = ratio * np.exp(-(dF - dFm) / kT)
        print()
        print('Kramers reweighting of k_off')
        print('  modified   well %5.2f A  barrier %5.2f A  dF* = %6.2f kcal/mol'
              % (centers[im_m], centers[ib_m], dFm))
        print('  reweighted well %5.2f A  barrier %5.2f A  dF  = %6.2f kcal/mol'
              % (centers[im_r], centers[ib_r], dF))
        print('  curvature ratio (w_m w_b)/(w*_m w*_b) = %.3f' % ratio)
        print('  k_off / k_off* = %.3e' % factor)
        if taus:
            koff = koff_star * factor
            print('  k_off  = %.3e s^-1   ->  residence time %.3g s' % (koff, 1 / koff))
        # the same with the barrier taken at the onset of the bulk plateau
        reg = np.isfinite(pmf2) & (centers > centers[im_r]) & (centers <= 9.0)
        if reg.any():
            ib2 = np.flatnonzero(reg)[np.nanargmax(pmf2[reg])]
            dF2 = pmf2[ib2] - pmf2[im_r]
            f2 = np.sqrt((curvature(pmf2, centers, im_r) *
                          curvature(pmf2, centers, ib2)) / (cm_m * cb_m)) * \
                np.exp(-(dF2 - dFm) / kT)
            print('  with the barrier at the plateau onset (%.2f A, dF = %.2f): '
                  'k_off/k_off* = %.3e' % (centers[ib2], dF2, f2))
            if taus:
                print('                                                      '
                      '      -> residence %.3g s' % (1 / (koff_star * f2)))
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
        ax[0].plot(centers, pmfm, 'k-', lw=1.6, label='biased (as simulated)')
        ax[0].plot(centers, pmf1, color='0.6', lw=1.0, label='1st order')
        ax[0].plot(centers, pmf2, 'C3-', lw=1.8, label='2nd order (reported)')
        ax[0].plot(centers, pmf3, 'C0--', lw=1.0, label='3rd order')
        ax[0].plot(centers, pmfx, 'C2:', lw=1.2, label='exponential average')
        ax[0].set_xlim(2, 20)
        ax[0].set_xlabel('min BEN N--Asp189 CG distance (A)')
        ax[0].set_ylabel('free energy (kcal/mol)')
        ax[0].legend(fontsize=7)
        ax[0].set_title('reweighted PMF, 6 x 500 ns', fontsize=9)
        for i in range(R):
            q = P[i].copy()
            q[C[i] < args.min_count] = 0.0
            f = np.full(nb, np.nan)
            f[q > 0] = -kT * np.log(q[q > 0] / q.sum())
            f -= np.nanmin(f)
            ax[1].plot(centers, f, lw=1.0, label=per[i]['name'][-4:])
        ax[1].set_xlim(2, 20)
        ax[1].set_xlabel('min BEN N--Asp189 CG distance (A)')
        ax[1].set_ylabel('free energy (kcal/mol)')
        ax[1].legend(fontsize=7, ncol=2)
        ax[1].set_title('per replica (2nd order)', fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(args.out, 'pmf.png'), dpi=150)
    except Exception as e:
        print('plot skipped:', e)

    print()
    print('wrote %s' % os.path.join(args.out, 'pmf.csv'))


if __name__ == '__main__':
    main()
