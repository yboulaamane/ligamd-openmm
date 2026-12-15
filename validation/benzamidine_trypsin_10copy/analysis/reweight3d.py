"""3D reweighted ligand-occupancy map and standard-state binding free energy
for the trypsin + 10 BEN LiGaMD benchmark.

Why 3D
------
The 1D PMF along the BEN N--Asp189:CG distance (reweight.py) needs a dividing
surface between bound and unbound, and dG swings from -0.8 to -11.7 kcal/mol
as that surface moves from 3 to 7 A, with no plateau.  The 3D occupancy avoids
the choice: the binding constant is a volume integral,

    K_a = integral over the site of [g(r) - 1] d3r          [A^3]
    dG0 = -kT ln(K_a / V0),   V0 = 1661 A^3 (1 M)

where g(r) = rho(r) / rho_bulk is the ligand density relative to bulk.  Bulk
contributes g - 1 = 0, so enlarging the integration volume adds nothing once it
contains the site: the answer plateaus, and the plateau is the result.  This is
the standard site-occupancy construction and it is what Miao's LiGaMD paper
used (they report dG from a 3D PMF).

Coordinate
----------
Position of each benzamidine amidinium carbon (C7) relative to Asp189:CG,
minimum-imaged, then rotated into the protein frame by the Kabsch rotation that
superposes that frame's protein CA onto a reference.  All 10 copies contribute,
so the map is the ligand density around the site, not one molecule's path.

Reweighting
-----------
NOT per voxel.  The 2nd-cumulant term is 0.5 beta^2 C2 ~ 34 here, and its
sampling error is 0.5 beta^2 sigma^2 sqrt(2/n), so a voxel needs n > 2300
samples to pin the weight to within a factor of e.  A 0.8 A voxel in this data
holds 15-100, and a per-voxel expansion produces weights wrong by 10^3-10^5 --
the first version of this script put the density maximum at 15 A with
g = 2e11, which is noise, not binding.  reweight3d.py.pervoxel.bak keeps it.

Instead the weight is factorised through the radial distance r = |C7 - CG|,
which is where the dV dependence actually lives (the boost acts on the bound
ligand's interaction energy, not on where the free copies are).  logw(r) is
estimated per replica in 0.5 A radial shells, each holding 1e4-1e6 samples, and
every ligand position is then weighted by

    w = exp(logw(r) - logw_all)

before entering the 3D histogram.  Bulk voxels get w ~ 1 automatically, which
is the correct limit: out there the boost is independent of where the ligand
sits.  The reweighting content is therefore 1D; what 3D buys is the volume
integral, and that is what removes the dividing-surface arbitrariness.

usage: reweight3d.py --out DIR RUN_DIR [RUN_DIR ...]
"""
import argparse
import csv
import os
import sys

import numpy as np
import mdtraj as md

KB = 0.001987204259          # kcal/mol/K
V0 = 1660.5392               # A^3 per molecule at 1 M
COORD_INTERVAL = 5000
WATER = {"WAT", "HOH", "H2O", "T3P", "T4P", "SOL", "TIP3"}
HERE = os.path.dirname(os.path.abspath(__file__))
TOP_PDB = os.path.join(HERE, '..', 'inputs', 'trypsin_10ben.pdb')


def solute_topology():
    top = md.load_pdb(TOP_PDB).topology
    keep = [a.index for a in top.atoms if a.residue.name not in WATER]
    return top.subset(keep)


def read_boost(path, prod_start):
    """step -> dV1+dV2 on the trajectory grid, production frames only."""
    out = {}
    with open(path) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            f = line.rstrip('\n').split('\t')
            if len(f) < 9:
                continue
            try:
                step = int(f[2])
            except ValueError:
                continue
            if step % COORD_INTERVAL or step < prod_start:
                continue
            out[step] = float(f[7]) + float(f[8])
    return out


def kabsch_rotations(ca, ref):
    """R[f] rotates frame f's centred CA onto the centred reference."""
    x = ca - ca.mean(1, keepdims=True)
    y = ref - ref.mean(0, keepdims=True)
    R = np.empty((len(x), 3, 3))
    for f in range(len(x)):
        u, s, vt = np.linalg.svd(x[f].T @ y)
        d = np.sign(np.linalg.det(u @ vt))
        D = np.diag([1.0, 1.0, d])
        R[f] = (u @ D @ vt).T          # applies as r' = R @ r
    return R


def occupancy_logw(dmin, dv, kT, edges, min_count):
    """logw as a function of the site-occupancy distance, one value per frame.

    The boost is a property of the frame -- it is driven by the bound ligand's
    interaction energy -- so the conditioning variable is how far the NEAREST
    ligand is from Asp189, not where each individual copy happens to be.  It
    also has to be conditioned on something: the pooled dV distribution is a
    mixture of an occupied-site population (here 19.1 +- 3.8 kcal/mol) and an
    empty-site one (11.6 +- 3.3), and fitting one Gaussian to that mixture
    inflates C2 so much that logw_pooled exceeds logw of either component.
    Normalising by it crushes the whole map (reweight3d.py.pervoxel.bak).

    Bins below min_count take the value of the nearest bin that has enough.
    """
    beta = 1.0 / kT
    idx = np.clip(np.digitize(dmin, edges) - 1, 0, len(edges) - 2)
    nbin = len(edges) - 1
    out = np.full(nbin, np.nan)
    nper = np.zeros(nbin)
    for j in range(nbin):
        s = dv[idx == j]
        nper[j] = s.size
        if s.size >= min_count:
            out[j] = beta * s.mean() + 0.5 * beta ** 2 * s.var(ddof=1)
    good = np.flatnonzero(np.isfinite(out))
    if good.size == 0:
        raise SystemExit('no occupancy bin reached --min-count')
    for j in range(nbin):
        if not np.isfinite(out[j]):
            out[j] = out[good[np.argmin(np.abs(good - j))]]
    return out[idx], out, nper


def accumulate(run, top, ref_ca, edges, args, kT):
    """Frame-weighted 3D ligand-occupancy histogram for one replica."""
    name = os.path.basename(os.path.dirname(os.path.normpath(run)))
    prod_start = int(float(
        open(os.path.join(run, 'production-start-step.txt')).read().split()[0]))
    boost = read_boost(os.path.join(run, 'gamd.log'), prod_start)

    ca = top.select('protein and name CA')          # excludes the Ca2+ ion
    cg = top.select('resid 170 and name CG')
    assert len(cg) == 1 and str(top.atom(cg[0]).residue) == 'ASP171'
    bens = [r for r in top.residues if r.name == 'BEN']
    assert len(bens) == 10
    c7 = [a.index for r in bens for a in r.atoms if a.name == 'C7']
    n12, owner = [], []
    for k, r in enumerate(bens):
        for a in r.atoms:
            if a.name in ('N1', 'N2'):
                n12.append(a.index)
                owner.append(k)
    owner = np.array(owner)

    sel = np.unique(np.concatenate([ca, cg, np.array(c7), np.array(n12)]))
    pos = {a: i for i, a in enumerate(sel)}
    traj = md.load_dcd(os.path.join(run, 'output.dcd'), top=top,
                       atom_indices=sel)
    steps = (np.arange(traj.n_frames) + 1) * COORD_INTERVAL
    keep = np.array([s in boost for s in steps])
    traj = traj[keep]
    dv = np.array([boost[s] for s in steps[keep]])

    # site-occupancy CV: same definition as analyze.py / reweight.py
    dn = md.compute_distances(
        traj, np.array([[pos[a], pos[cg[0]]] for a in n12]), periodic=True) * 10.0
    dmin = dn.min(1)

    oedges = np.arange(0.0, args.occ_max + args.occ_bin, args.occ_bin)
    logw_f, logw_bin, nper = occupancy_logw(dmin, dv, kT, oedges,
                                            args.min_count)
    w = np.exp(logw_f - logw_f.max())          # scale only; cancels below

    pairs = np.array([[pos[cg[0]], pos[a]] for a in c7])
    disp = md.compute_displacements(traj, pairs, periodic=True) * 10.0
    ca_xyz = traj.xyz[:, [pos[a] for a in ca], :] * 10.0
    R = kabsch_rotations(ca_xyz, ref_ca)
    xyz = np.einsum('fij,fkj->fki', R, disp)

    nb = len(edges) - 1
    idx = np.stack([np.digitize(xyz[:, :, d], edges) - 1 for d in range(3)], -1)
    inside = np.all((idx >= 0) & (idx < nb), axis=-1)
    flat = ((idx[..., 0] * nb + idx[..., 1]) * nb + idx[..., 2])
    wf = np.broadcast_to(w[:, None], flat.shape)

    hw = np.zeros(nb ** 3)
    hb = np.zeros(nb ** 3)
    np.add.at(hw, flat[inside], wf[inside])
    np.add.at(hb, flat[inside], 1.0)

    # normalise on conserved ligand number: 10 copies in every frame, so the
    # total weight of all samples (on or off the grid) is the denominator
    vol = float(np.mean(traj.unitcell_volumes)) * 1000.0   # nm^3 -> A^3
    vbin = (edges[1] - edges[0]) ** 3
    Wtot = w.sum() * len(c7)
    g = (hw / Wtot) * vol / vbin
    gb = (hb / (len(dv) * len(c7))) * vol / vbin

    thin = int((nper < args.min_count).sum())
    print('%-22s %6d frames, dV %6.2f +- %5.2f, box %.0f A^3, %.1f%% of '
          'positions on the grid, %d/%d occupancy bins borrowed'
          % (name, len(dv), dv.mean(), dv.std(), vol,
             100 * inside.mean(), thin, len(nper)), file=sys.stderr)
    return dict(name=name, g=g, gb=gb, vol=vol, nframes=len(dv),
                logw_bin=logw_bin, nper=nper, oedges=oedges, dmin=dmin, dv=dv)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--out', default='rw3d')
    ap.add_argument('--temperature', type=float, default=300.0)
    ap.add_argument('--half', type=float, default=16.0, help='grid half width A')
    ap.add_argument('--bin', type=float, default=0.8)
    ap.add_argument('--occ-bin', type=float, default=0.5,
                    help='bin width of the site-occupancy CV (A)')
    ap.add_argument('--occ-max', type=float, default=40.0)
    ap.add_argument('--min-count', type=int, default=500,
                    help='frames an occupancy bin needs for its own logw')
    ap.add_argument('--boot', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=20261214)
    args = ap.parse_args()

    kT = KB * args.temperature
    os.makedirs(args.out, exist_ok=True)
    edges = np.arange(-args.half, args.half + args.bin, args.bin)
    nb = len(edges) - 1
    vbin = args.bin ** 3
    centers = 0.5 * (edges[:-1] + edges[1:])
    gx, gy, gz = np.meshgrid(centers, centers, centers, indexing='ij')
    r = np.sqrt(gx ** 2 + gy ** 2 + gz ** 2).ravel()

    full = md.load_pdb(TOP_PDB)
    top = solute_topology()
    ref = full.atom_slice([a.index for a in full.topology.atoms
                           if a.residue.name not in WATER])
    ref_ca = ref.xyz[0][top.select('protein and name CA')] * 10.0

    recs = [accumulate(run, top, ref_ca, edges, args, kT) for run in args.runs]
    G = np.stack([x['g'] for x in recs])
    Gb = np.stack([x['gb'] for x in recs])
    gmean, gbias = G.mean(0), Gb.mean(0)
    visited = Gb.sum(0) > 0          # voxels any ligand ever reached

    def Ka(g, rmax, subtract_bulk=True):
        m = (r <= rmax) & visited
        v = (g[m] - (1.0 if subtract_bulk else 0.0)) * vbin
        return float(v.sum())

    def dG(k):
        return -kT * np.log(k / V0) if k > 0 else np.nan

    print()
    print('K_a and dG vs the radius of the integration sphere')
    print('   %6s %13s %11s %13s %11s %10s' %
          ('R (A)', 'K_a', 'dG', 'K_a biased', 'dG biased', 'V_acc'))
    radii = np.arange(5.0, args.half + 0.01, 1.0)
    for rad in radii:
        vacc = float((visited & (r <= rad)).sum() * vbin)
        print('   %6.1f %13.5g %11.2f %13.5g %11.2f %10.0f'
              % (rad, Ka(gmean, rad), dG(Ka(gmean, rad)),
                 Ka(gbias, rad), dG(Ka(gbias, rad)), vacc))

    with open(os.path.join(args.out, 'ka_vs_radius.csv'), 'w', newline='') as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(['radius_A', 'Ka_A3', 'dG_kcal_per_mol',
                       'Ka_biased_A3', 'dG_biased_kcal_per_mol',
                       'accessible_volume_A3'])
        for rad in radii:
            wcsv.writerow(['%.1f' % rad, '%.6g' % Ka(gmean, rad),
                           '%.2f' % dG(Ka(gmean, rad)),
                           '%.6g' % Ka(gbias, rad),
                           '%.2f' % dG(Ka(gbias, rad)),
                           '%.0f' % float((visited & (r <= rad)).sum() * vbin)])

    rad_ref = args.half - 3.0
    outer = radii >= args.half - 6.0
    vals = np.array([dG(Ka(gmean, x)) for x in radii[outer]])
    print()
    print('plateau dG over R = %.0f-%.0f A: %.2f +- %.2f kcal/mol'
          % (radii[outer][0], radii[outer][-1], np.nanmean(vals),
             np.nanstd(vals)))

    rng = np.random.default_rng(args.seed)
    boot = [dG(Ka(G[rng.integers(0, len(recs), len(recs))].mean(0), rad_ref))
            for _ in range(args.boot)]
    boot = np.array([b for b in boot if np.isfinite(b)])
    if boot.size:
        print('replica bootstrap at R = %.0f A: %.2f  (95%% CI %.2f .. %.2f)'
              % (rad_ref, boot.mean(), np.percentile(boot, 2.5),
                 np.percentile(boot, 97.5)))
    print()
    for i, rec in enumerate(recs):
        print('   %-22s dG = %8s   (biased %6.2f)'
              % (rec['name'],
                 '%.2f' % dG(Ka(G[i], rad_ref)) if np.isfinite(
                     dG(Ka(G[i], rad_ref))) else 'n/a',
                 dG(Ka(Gb[i], rad_ref))))

    # ---- finite-occupancy (Langmuir) binding constant
    #
    # The volume integral above saturates: once the reweighted site occupancy
    # theta approaches 1, <N_site>/rho_bulk is pinned at V_box/N and carries no
    # information.  K_a = integral g dV is the dilute-limit form.  The general
    # one is
    #       K_a = theta / [ (1 - theta) rho_free ],  rho_free = (N - theta)/V
    # with theta the reweighted probability that the site is occupied.  States
    # are separated by a gap so neither population is set by frames sitting on
    # the dividing surface -- which is what made the 1D estimate swing.
    print()
    print('finite-occupancy K_a (gap definition), pooled over replicas')
    print('   %6s %6s %12s %13s %10s' %
          ('in A', 'out A', '1 - theta', 'K_a (A^3)', 'dG'))
    beta = 1.0 / kT
    for d_in in (3.5, 4.0, 4.5, 5.0):
        for d_out in (8.0, 10.0, 12.0):
            num = den = 0.0
            for rec in recs:
                dmin, dv = rec['dmin'], rec['dv']
                occ, emp = dmin < d_in, dmin > d_out
                if occ.sum() < 50 or emp.sum() < 50:
                    continue
                lo = beta * dv[occ].mean() + 0.5 * beta ** 2 * dv[occ].var(ddof=1)
                le = beta * dv[emp].mean() + 0.5 * beta ** 2 * dv[emp].var(ddof=1)
                # ratio of reweighted populations for this replica
                num += occ.sum() * np.exp(lo - le)
                den += emp.sum()
            if den == 0 or num == 0:
                continue
            ratio = num / den                      # theta / (1 - theta)
            theta = ratio / (1.0 + ratio)
            vol = float(np.mean([r['vol'] for r in recs]))
            rho_free = (10.0 - theta) / vol
            Ka_occ = ratio / rho_free
            print('   %6.1f %6.1f %12.3g %13.4g %10.2f'
                  % (d_in, d_out, 1 - theta, Ka_occ, dG(Ka_occ)))

    # ---- is the cumulant expansion converged?
    print()
    print('cumulant convergence, gap 4.0 / 10.0 A')
    print('   %-8s %6s %6s %5s %8s %8s %8s %10s %8s' %
          ('rep', 'state', 'n', 'sd dV', 'b*C1', 'b2C2/2', 'b3C3/6',
           'dV needed', 'dV max'))

    def cum(s, order):
        m = s - s.mean()
        n = s.size
        t = beta * s.mean()
        if order >= 2:
            t += 0.5 * beta ** 2 * s.var(ddof=1)
        if order >= 3:
            t += beta ** 3 * ((m ** 3).sum() * n / ((n - 1) * (n - 2))) / 6
        return t

    for rec in recs:
        for lab, m in (('occ', rec['dmin'] < 4.0), ('empty', rec['dmin'] > 10.0)):
            sv = rec['dv'][m]
            if sv.size < 50:
                print('   %-8s %6s %6d   (too few frames)'
                      % (rec['name'][-5:], lab, sv.size))
                continue
            d = sv - sv.mean()
            n = sv.size
            c3 = (d ** 3).sum() * n / ((n - 1) * (n - 2))
            print('   %-8s %6s %6d %5.2f %8.2f %8.2f %8.2f %10.1f %8.1f'
                  % (rec['name'][-5:], lab, n, sv.std(), beta * sv.mean(),
                     0.5 * beta ** 2 * sv.var(ddof=1), beta ** 3 * c3 / 6,
                     sv.mean() + beta * sv.var(), sv.max()))
    print('   "dV needed" is where exp(beta dV) p(dV) peaks -- the value the')
    print('   estimator extrapolates to.  Compare it with "dV max", the largest')
    print('   boost the run ever sampled.')

    print()
    print('   %-10s %13s %10s' % ('order', 'K_a (A^3)', 'dG'))
    orders = []
    for order in (0, 1, 2, 3):
        num = den = 0.0
        for rec in recs:
            occ, emp = rec['dmin'] < 4.0, rec['dmin'] > 10.0
            if occ.sum() < 50 or emp.sum() < 50:
                continue
            f = 0.0 if order == 0 else (cum(rec['dv'][occ], order)
                                        - cum(rec['dv'][emp], order))
            num += occ.sum() * np.exp(f)
            den += emp.sum()
        if den == 0:
            continue
        ratio = num / den
        th = ratio / (1 + ratio)
        vol = float(np.mean([r['vol'] for r in recs]))
        Ka_o = ratio / ((10.0 - th) / vol)
        orders.append((['biased', '1st', '2nd', '3rd'][order], order, Ka_o,
                       dG(Ka_o)))
        print('   %-10s %13.4g %10.2f'
              % (['biased', '1st', '2nd', '3rd'][order], Ka_o, dG(Ka_o)))
    with open(os.path.join(args.out, 'cumulant_orders.csv'), 'w', newline='') as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(['order', 'order_index', 'Ka_A3', 'dG_kcal_per_mol'])
        for lab, i, K, g in orders:
            wcsv.writerow([lab, i, '%.4g' % K, '%.2f' % g])

    np.savez_compressed(os.path.join(args.out, 'g3d.npz'),
                        G=G, Gb=Gb, edges=edges, visited=visited,
                        names=np.array([x['name'] for x in recs]),
                        vols=np.array([x['vol'] for x in recs]),
                        logw_bin=np.stack([x['logw_bin'] for x in recs]),
                        nper=np.stack([x['nper'] for x in recs]),
                        oedges=recs[0]['oedges'])
    print()
    print('wrote %s' % os.path.join(args.out, 'g3d.npz'))


if __name__ == '__main__':
    main()
