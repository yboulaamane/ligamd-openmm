# LiGaMD-OpenMM: Ligand-Gaussian Accelerated Molecular Dynamics

> A fork of the Miao Lab's `gamd-openmm`, extended to support **LiGaMD** — boosting the
> bound ligand's interaction energy on its own, so ligands unbind and rebind on simulated
> timescales instead of experimental ones.

Gaussian accelerated MD adds a harmonic boost potential that smooths the energy surface
without predefined reaction coordinates. Because the boost is near-Gaussian, the unbiased
free energy can in principle be recovered by reweighting. LiGaMD applies that selectively:
one boost on the bound ligand's non-bonded energy, a second on the rest of the system.

---

## Validation

![Benzamidine leaving trypsin](validation/benzamidine_trypsin_10copy/figures/egress.gif)

*Benzamidine leaving trypsin's S1 pocket under LiGaMD. Protein grey, Asp189 green, the ten
ligand copies teal and blue. Replica 5, 558 ns.*

**Does the ligand boost make ligands leave?** Yes; plain MD does not. Six replicas each,
same system and length, and the ranking holds at 6, 8 and 10 Å.

| Method | Replicas where the ligand left |
|---|---|
| Plain MD | 0 / 6 |
| GaMD (boost on the protein) | 1 / 6 |
| **LiGaMD (boost on the ligand)** | **6 / 6** |

![Method comparison](validation/benzamidine_trypsin/figures/benchmark_summary.png)

→ [full comparison](validation/benzamidine_trypsin/README.md)

**Can a binding free energy be recovered?** Not from these runs. In a longer benchmark
(six replicas, 3.35 µs, ten ligand copies) every replica loses its ligand but only **one
rebinds**, where the reference implementation sees ligands rebind repeatedly. Without
ligands going back and forth the bound/unbound ratio never settles, and the binding free
energy moves by more than 10 kcal/mol depending on where "bound" is said to end.

→ [reweighting benchmark](validation/benzamidine_trypsin_10copy/README.md)

Both ship processed data and the script that draws their figures, not trajectories.

## Installation

You need Linux, [conda](https://conda-forge.org/download/), and an NVIDIA GPU with driver 525 or newer (check with `nvidia-smi`).

```bash
git clone https://github.com/yboulaamane/ligamd-openmm.git
cd ligamd-openmm
conda env create -f environment.yml
conda activate ligamd
pip install -e . --no-deps
```

This installs OpenMM, the package and the `gamdRunner` command. A login node with no GPU can do the install. Keep `--no-deps`, because without it pip replaces conda's NumPy and OpenMM stops importing. Run `conda activate ligamd` in every new shell and job script.

**Check the install:**

```bash
pytest gamd/tests                 # anywhere
python -m openmm.testInstallation # on a GPU machine; CUDA must be listed
```

**For analysis (optional):**

```bash
conda install -n ligamd -c conda-forge ambertools
git clone https://github.com/MiaoLab20/PyReweighting.git
```

---

## Running a simulation

```bash
gamdRunner xml config.xml                 # CUDA, GPU 0
gamdRunner xml config.xml -p CUDA -d 1    # another GPU
gamdRunner xml config.xml -r              # restart from the last checkpoint
gamdRunner -h                             # all options
```

Conventional MD, equilibration and production all run in one execution. Prefer several
independent replicas, each with its own `<random-seed>` and output directory (`-o`), over
one long trajectory.

**Restart on the same GPU model.** OpenMM checkpoints are portable only between identical
hardware and software. `-r` verifies the restored state and refuses to continue if it looks
wrong, keeping a `.bak` copy — see [the reference](docs/ligamd-reference.md#restarting-a-run).

---

## Configuring LiGaMD

### Choose a boost type

| `<boost-type>` | Alias | What is boosted |
|---|---|---|
| `ligamd` | `lower-ligand` | Ligand non-bonded energy, lower-bound threshold |
| `upper-ligamd` | `upper-ligand` | Ligand non-bonded energy, upper-bound threshold |
| `ligamd-dual` | `lower-dual-ligand` | Ligand non-bonded energy + the remaining potential energy, lower bound (LiGaMD) |
| `upper-ligamd-dual` | `upper-dual-ligand` | Ligand non-bonded energy + the remaining potential energy, upper bound (LiGaMD) |
| `ligamd-dual-dihedral` | | Ligand non-bonded energy + all dihedrals, lower bound (older behaviour) |
| `upper-ligamd-dual-dihedral` | | Ligand non-bonded energy + all dihedrals, upper bound (older behaviour) |
| `mixed-ligamd-dual` | | As `ligamd-dual`, with the paper's thresholds: upper bound for the ligand boost, lower bound for the second boost |
| `ligamd2`, `upper-ligamd2` | | LiGaMD2 selective boost only (ligand + pocket), lower / upper bound |
| `ligamd2-dual`, `upper-ligamd2-dual` | | LiGaMD2: ligand + pocket essential energy + the remaining potential energy, both lower / both upper bound |
| `mixed-ligamd2-dual` | | LiGaMD2 with the paper's thresholds: upper bound for the selective boost, lower bound for the second |
| `ligamd3` | | LiGaMD3 triple boost with the paper's thresholds: ligand essential non-bonded (upper), remaining non-bonded (upper), all bonded (lower) |
| `lower-ligamd3` | | LiGaMD3 with the lower bound for all three boosts |

The dual modes follow the LiGaMD paper (Miao et al., *JCTC* 2020, 16, 5526): the first
boost acts on the bound ligand's non-bonded energy, the second on everything else. The
ligand boost drives dissociation; the second boost is what lets free copies rebind. All
three papers put the ligand boost on the **upper** bound, so use the `mixed-` types or
`ligamd3` to match them. The `-dihedral` types reproduce this fork's older behaviour,
where the second boost acted on torsions only.

### Select the ligand

`<timask1>` is required and takes an MDTraj selection, **not** an Amber mask:

```xml
<timask1>resname LIG</timask1>          <!-- not :LIG -->
```

Make it match every copy when running multiple ligands; the first matched residue is
copy 0 and the only one boosted. Moving the boost onto whichever copy is bound needs
`<swap-site>` — see [multiple ligand copies](docs/ligamd-reference.md#multiple-ligand-copies).

### Set `sigma0`

`<primary>` bounds the ligand boost's standard deviation, `<secondary>` the second
boost's, both in kcal/mol.

**Which direction is "stronger" depends on the threshold.** Under the lower bound a larger
`sigma0` boosts harder. Under the upper bound — the `upper-*` modes and the ligand boost in
the `mixed-*` modes the papers use — it is reversed:

```
k0'' = (1 - sigma0 / sigmaV) * (Vmax - Vmin) / (Vavg - Vmin)
```

A *smaller* `sigma0` boosts harder, and **`sigma0` must stay below `sigmaV`**, the standard
deviation of that group's energy reported in `gamd.log`. At `sigma0 = sigmaV` it diverges:
boosts of hundreds or thousands of kcal/mol with the force weight collapsing toward zero.
Lowering `sigma0` further makes that worse, not better. Read `sigmaV` from a short run
before choosing.

In the benzamidine–trypsin benchmark `sigmaV` was ~3.3 kcal/mol, so the paper's 4.0 sat
right at it and ran away; 2.0 was used instead. Stronger boosts also make reweighting
harder and eventually impossible — [the benchmark](validation/benzamidine_trypsin_10copy/README.md)
shows where that limit falls.

A complete configuration file is in [the reference](docs/ligamd-reference.md#a-complete-configuration).

---

## Outputs

| File | Contents |
|---|---|
| `output.dcd` | Trajectory |
| `gamd.log` | Per-frame boost potentials; input for PyReweighting |
| `state-data.log` | Potential/total energy, per-force energies, temperature, volume |
| `gamd-running.csv` | Boost statistics over time (Vmax, Vmin, Vavg, sigmaV, k0, k, threshold) per group |
| `gamd-restart.dat` | Boost statistics (Vmax, Vmin, Vavg, sigmaV) at the end of the run |
| `gamd_restart.checkpoint` | OpenMM checkpoint for `-r` (`.bak`: the checkpoint the last restart started from) |
| `platform-info.txt` | Platform, GPU and OpenMM version of the last start |
| `ligand-swaps.log` | Multi-copy runs only: step, copy swapped into the boosted slot, and both copies' distances to the site |

Reweight free-energy profiles from `gamd.log` with
[PyReweighting](https://github.com/MiaoLab20/PyReweighting). The column names come from the
general GaMD code and do not map onto LiGaMD's groups in the obvious way —
[how to read them](docs/ligamd-reference.md#reading-gamdlog).

---

## Reference

[docs/ligamd-reference.md](docs/ligamd-reference.md) covers what exactly is boosted and what
is not, multiple ligand copies and swapping, the LiGaMD2 pocket boost and LiGaMD3 triple
boost, a complete configuration file, and `gamd.log` column layouts.

---

## Questions

For usage questions:

- Use the `gamd-discuss` mailing list  
- Clearly mention you are using the **OpenMM version of GaMD**

Use GitHub Issues only for:

- Code/documentation problems  
- Feature requests  

---

## Authors and Contributors

### LiGaMD Integration

- Yassir Boulaamane  

### Original GaMD-OpenMM Authors (Miao Lab)

The following contributors participated directly in coding and validation (alphabetical order):

- Matthew Copeland  
- Hung Do  
- Keya Joshi  
- Yinglong Miao  
- Lane Votapka  
- Jinan Wang  

Thanks to everyone who has contributed feedback, bug reports, and improvements.

---

## Citing

If you use this LiGaMD-OpenMM implementation, please cite both the original GaMD-OpenMM paper and the LiGaMD methodology:

**Copeland, M.M., Do, H.N., Votapka, L., Joshi, K., Wang, J., Amaro, R., and Miao, Y. (2022)**  
*Gaussian accelerated molecular dynamics in OpenMM.*  
Journal of Physical Chemistry B, 126(31): 5810–5820.

**Miao, Y., et al. (2020)**  
*Ligand Gaussian accelerated molecular dynamics (LiGaMD): Characterization of ligand binding thermodynamics and kinetics.*  
Journal of Chemical Theory and Computation, 16(9): 5526–5547.

If you use the LiGaMD2 or LiGaMD3 boost types, also cite:

**Wang, J. and Miao, Y. (2023)**  
*Ligand Gaussian accelerated molecular dynamics 2 (LiGaMD2): Improved calculations of ligand binding thermodynamics and kinetics with closed protein pocket.*  
Journal of Chemical Theory and Computation, 19(3): 733–745.

**Wang, J. and Miao, Y. (2024)**  
*Ligand Gaussian accelerated Molecular Dynamics 3 (LiGaMD3): Improved calculations of binding thermodynamics and kinetics of both small molecules and flexible peptides.*  
Journal of Chemical Theory and Computation, 20(14): 5829–5841.
