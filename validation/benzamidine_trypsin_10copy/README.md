# Benzamidine–trypsin: ten ligand copies, and what reweighting gives

Six replicas of the paper-faithful LiGaMD dual boost with ten benzamidine copies,
3.35 µs in total. The point of this benchmark was to answer two questions the
[earlier one](../benzamidine_trypsin/README.md) could not: do ligands come *back*, and can
a binding free energy be recovered from the biased trajectories?

Short answers: ligands leave reliably, come back once in 3.35 µs, and no — not from these
runs. The second half of this page explains how far off it is and why, because that is the
more useful result.

![Benzamidine leaving trypsin](figures/egress.gif)

## Setup

| | |
|---|---|
| Boost | `mixed-ligamd-dual` — ligand upper bound, second group lower bound |
| σ₀ | 2.0 (ligand) / 6.0 (second group) |
| Ligand | 10 × benzamidine, 0.0513 M; a free copy swaps in when it comes within 3.7 Å of Asp189 |
| Replicas | 6 × 558 ns (500 ns production each), seeds 1001–1006 |
| Conditions | 310 K, PME, 2 fs, HBonds constrained, RTX 4090 (~305 ns/day) |

**Why σ₀P = 2 and not the paper's 4.** The ligand energy in this implementation is
real-space only — it leaves out the long-range (PME reciprocal-space) part. That makes its
spread σ_V ≈ 3.3 kcal/mol instead of ≈ 6.5. Under the upper-bound threshold the boost
blows up as σ₀ approaches σ_V, so 4.0 was unusable and 2.0 was used instead, as Amber's
LiGaMD3 does. The consequence matters: a smaller σ₀ means a *stronger* boost, which is part
of why reweighting fails below.

## What happened

![Dissociation and boost](figures/dissociation_and_boost.png)

**All six replicas lose the crystallographic ligand**, at 288, 369, 67, 126, 44 and 51 ns.
In replicas 5 and 6 it happens before production even starts.

**One rebinding event in 3.35 µs** (replica 5), counting a return as ≥ 5 ns within 3.7 Å.
The reference implementation reports ligands rebinding repeatedly inside 1 µs. This gap is
the clearest deficiency the benchmark finds.

| Replica | Ligand left at (ns) | Pocket occupied (ns) | Total boost (kcal/mol) | Ligand boost |
|---|---:|---:|---:|---:|
| rep1 | 288 | 198 | 14.8 ± 4.9 | 7.0 |
| rep2 | 369 | 306 | 18.3 ± 5.5 | 10.2 |
| rep3 | 67 | 8 | 12.9 ± 3.5 | 5.0 |
| rep4 | 126 | 66 | 13.7 ± 4.3 | 5.9 |
| rep5 | 44 (equilibration) | 10 | 22.0 ± 4.0 | 14.1 |
| rep6 | 51 (equilibration) | 0 | 21.0 ± 3.7 | 13.3 |

**Do not count events from `ligand-swaps.log`.** A swap fires whenever copy 0 drifts and a
free copy happens to be nearer the pocket, so most swapped-in copies only brush it.
Replica 1 has 7 swap entries and 1 real dissociation.

## What reweighting gives

![Reweighted PMF](figures/reweighted_pmf.png)

Second-order cumulant expansion on production frames, **each replica reweighted
separately** — every replica fixes its own boost parameters at the end of its own
equilibration, so pooling frames first mixes different ensembles and breaks the expansion.

The free energy profile rises from the bound well to a bulk plateau near 12 kcal/mol. The
4.5–8 Å stretch between them is crossed too fast under the boost to converge, which is
where the estimators disagree by ±5 kcal/mol.

The binding free energy comes out at **−6.58 kcal/mol**, close to the experimental −6.2.
**That agreement is an accident**, and the figure below is the reason to distrust it.

![Reweighting limits](figures/reweighting_limits.png)

**A.** Move the line between "bound" and "unbound" from 3 to 7 Å and ΔG sweeps from −0.87
to −11.68 kcal/mol, with no flat region to settle on. A 3D volume integral removes that
dependence (ΔG shifts by 0.4 kcal/mol over R = 5–16 Å), but then saturates at a trivial
ceiling: after reweighting the pocket is occupied in essentially every frame.

**B.** Correcting for that saturation gives −10.0, −13.8 and −13.1 kcal/mol at first,
second and third cumulant order. It does not converge, and it is ~7 kcal/mol too strong.

**C.** The reason. The reweighting average is dominated by boost values of ~43 kcal/mol
when the pocket is occupied and ~29 when it is empty. The largest values replica 1 ever
sampled are 38 and 29. The estimator is extrapolating into a range the simulation never
visited, and more analysis cannot fix that.

**Kinetics.** Mean boosted residence 152 ns over the four usable replicas, so
k_off\* = 6.6 × 10⁶ s⁻¹. Kramers reweighting gives k_off = 0.24 s⁻¹, a residence time of
4 seconds, against ~600 s⁻¹ (≈ 1.7 ms) measured experimentally — four orders of magnitude
out. k_on cannot be obtained from one rebinding event.

## Why it fails, in one paragraph

Reweighting turns a biased population ratio into an unbiased one. It cannot create a ratio
that never equilibrated, and with six departures and one return there is none. On top of
that, the boost is strong enough that the correction depends on configurations the runs
never sampled. Both problems need more and better simulation, not better analysis.

## What would be needed

Ligands binding and unbinding repeatedly within each replica, and a weaker boost relative
to the sampled range — either σ₀P between 2 and 4, or a ligand energy that includes the
reciprocal-space term so σ_V is large enough for σ₀P = 4 to be usable, as in the original
work.

## Other things worth knowing

- Dissociation times here are *boosted* times, not physical residence times.
- The per-replica ligand boost is set by what happened during equilibration, so a replica
  that lost its ligand early ends up with a large boost. Cause and effect run backwards;
  do not read residence time off boost magnitude.
- Replica 6 contributes nothing to the free energy — it never occupies the pocket during
  production.

## Files

| | |
|---|---|
| `figures/egress.gif` | the animation above (replica 5) |
| `figures/dissociation_and_boost.*` | per-replica traces and boost by group |
| `figures/reweighted_pmf.*` | the free energy profile, all estimators |
| `figures/reweighting_limits.*` | the three panels above |
| `data/*.csv` | everything plotted: per-replica summary, traces at 0.5 ns, the PMF, ΔG against both definitions, cumulant terms, boost distributions |
| `analysis/` | `reweight.py`, `reweight3d.py`, and the exact run configuration |

Figures are also provided as editable SVG and vector PDF.

## Reproduce

```bash
python make_figures.py
```

Needs NumPy, pandas and Matplotlib; styling comes from `prism_graphpad.py` beside it.

The scripts in `analysis/` regenerate the data but need the raw trajectories, which are not
in the repository. Pass `--temperature 310` — these runs are not at 300 K.
