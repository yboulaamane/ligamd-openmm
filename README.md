# LiGaMD-OpenMM: Ligand-Gaussian Accelerated Molecular Dynamics

> **Notice**  
> This repository is a modified fork of the original `gamd-openmm` developed by the Miao Lab.  
> It has been specifically engineered to support **LiGaMD (Ligand-Gaussian Accelerated Molecular Dynamics)**, enabling isolated boosting of ligand interactions and targeted dual-boost systems for enhanced sampling of ligand binding and unbinding pathways.

---

## Overview

Gaussian Accelerated Molecular Dynamics (GaMD) is a biomolecular enhanced sampling method that works by adding a harmonic boost potential to smooth the system potential energy surface. By constructing a boost potential that follows a Gaussian distribution, accurate reweighting of GaMD simulations is achieved using cumulant expansion to the second order.

GaMD has been demonstrated on three biomolecular model systems:

- Alanine dipeptide  
- A set of three RNA tetraloops  
- The ligand rbt203 binding to HIV-1 Tar RNA  

Without the need to set predefined reaction coordinates, GaMD enables unconstrained enhanced sampling of biomolecules. Furthermore, the free energy profiles obtained from reweighting allow identification of distinct low-energy states and quantitative characterization of protein folding and ligand binding pathways.

---

## LiGaMD Extension

With the addition of **LiGaMD**, this module allows researchers to:

- Selectively apply boost potentials to the **non-bonded interactions of a bound ligand**
- Pair ligand boosting with secondary boosts (e.g., protein dihedrals)
- Open binding pockets without risking solvent instability
- Enhance sampling of ligand binding and unbinding events

### Validation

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
ligands going back and forth the bound/unbound ratio never settles, and ΔG moves by more
than 10 kcal/mol depending on where "bound" is said to end.

→ [reweighting benchmark](validation/benzamidine_trypsin_10copy/README.md)

Both ship processed data and the script that draws their figures, not trajectories.

---|---|
| Plain MD | 0 / 6 |
| GaMD (boost on the protein) | 1 / 6 |
| **LiGaMD (boost on the ligand)** | **6 / 6** |

The ranking is the same whether "left" means 6, 8 or 10 Å.
→ [full comparison](validation/benzamidine_trypsin/README.md)

**Can a binding free energy be recovered from those runs?** Not from these ones. A longer
benchmark (six replicas, 3.35 µs total, ten ligand copies) shows every replica losing its
ligand but only **one rebinding event** in the whole set, where the reference
implementation sees ligands rebind repeatedly. Without ligands going back and forth, the
bound/unbound ratio the free energy is computed from never settles, and the numbers that
come out move by more than 10 kcal/mol depending on where you draw the line between
"bound" and "unbound". That benchmark measures how far off it is and why.
→ [reweighting benchmark](validation/benzamidine_trypsin_10copy/README.md)

So: the implementation accelerates ligand escape reliably. It does not yet give trustworthy
binding free energies or residence times.

---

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

## Running Simulations

Run GaMD/LiGaMD using your configuration file:

```bash
gamdRunner xml configuration-file.xml
```

On a SLURM cluster, put that in a job script. Partition and QoS names differ between clusters:

```bash
#!/bin/bash
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ligamd
gamdRunner xml configuration-file.xml
```

An example repository is available:

### gamd-openmm-examples

This contains:

- Example data files  
- Example configuration files  
- Validation instructions  
- Command-line usage guidance  

> **Note:**  
> `gamdRunner` currently supports running conventional MD, equilibration, and production stages as part of a single execution.

---

## Running LiGaMD

### 1. Choose a boost type

Set `<boost-type>` in the `<integrator>` block to one of:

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

The dual modes follow the LiGaMD paper (Miao et al., *J. Chem. Theory Comput.* 2020, 16, 5526): the first boost acts on the bound ligand's non-bonded energy and the second on "the total system potential energy other than the non-bonded potential energy of the bound ligand". The ligand boost speeds up dissociation; the second boost speeds up the rest of the system, which is what lets free ligand copies rebind.

Before this change, `ligamd-dual` and `upper-ligamd-dual` put the second boost on torsions only, which is standard GaMD dual boost rather than LiGaMD and leaves rebinding largely unaccelerated. To reproduce a run made with that version, use the matching `-dihedral` boost type.

The LiGaMD, LiGaMD2 and LiGaMD3 papers all set the selective (ligand) boost to the **upper** bound; the LiGaMD paper reports that with a lower-bound ligand boost the ligand stayed bound. `ligamd-dual` and `ligamd2-dual` use the lower bound for both boosts; use the `mixed-` types, or `ligamd3`, to match the papers.

LiGaMD2 and LiGaMD3 are described in [LiGaMD2: pocket boost](#ligamd2-pocket-boost) and [LiGaMD3: triple boost](#ligamd3-triple-boost).

### 2. Select the ligand with `<timask1>`

`<timask1>` is required for every LiGaMD boost type. It is an MDTraj atom-selection string, **not** an Amber mask:

```xml
<timask1>resname LIG</timask1>          <!-- not :LIG -->
```

The ligand's non-bonded interaction energy with every atom in the system becomes the boosted energy. See [How the LiGaMD boost works](#how-the-ligamd-boost-works) for exactly what that includes.

### 3. Set `sigma0`

- `<primary>`: upper limit of the ligand boost's standard deviation (kcal/mol).
- `<secondary>`: upper limit of the second boost's standard deviation (kcal/mol): the remaining potential energy, or the dihedrals in `-dihedral` modes. Dual modes only; ignored otherwise.

**Which way is "stronger" depends on the threshold.** Under the lower bound (`ligamd-dual` and the other non-`upper` modes) a larger `sigma0` gives a stronger boost. Under the upper bound — the `upper-*` modes, and the ligand boost in the `mixed-*` modes the paper uses — it is the other way round:

```
k0'' = (1 - sigma0 / sigmaV) * (Vmax - Vmin) / (Vavg - Vmin)
```

so a *smaller* `sigma0` gives a stronger boost, and **`sigma0` must stay below `sigmaV`** — the standard deviation of that group's energy, which `gamd.log` reports. At `sigma0 = sigmaV` the expression diverges. If a run produces boosts of hundreds or thousands of kcal/mol with the force weight collapsing toward zero, this is why; lowering `sigma0` further makes it worse, not better.

In the benzamidine–trypsin benchmark the ligand energy has `sigmaV` ~ 3.3 kcal/mol, so the paper's `sigma0` of 4.0 sat right at it and ran away. 2.0 was used instead. Check `sigmaV` in `gamd.log` before choosing.

Stronger boosts also make reweighting harder, and past a point impossible — [the reweighting benchmark](validation/benzamidine_trypsin_10copy/README.md) shows where that limit falls.

### 4. Example configuration

```xml
<?xml version="1.0" ?>
<gamd>
    <temperature>310.0</temperature>                  <!-- K -->

    <system>
        <nonbonded-method>PME</nonbonded-method>
        <nonbonded-cutoff>1.0</nonbonded-cutoff>      <!-- nm -->
        <constraints>HBonds</constraints>
    </system>

    <barostat>
        <pressure>1.0</pressure>                      <!-- bar -->
        <frequency>25</frequency>
    </barostat>

    <run-minimization>True</run-minimization>

    <integrator>
        <algorithm>langevin</algorithm>
        <boost-type>ligamd-dual</boost-type>
        <timask1>resname LIG</timask1>
        <sigma0>
            <primary>6.0</primary>                    <!-- ligand, kcal/mol -->
            <secondary>6.0</secondary>                <!-- remaining potential, kcal/mol -->
        </sigma0>
        <random-seed>0</random-seed>
        <dt>0.002</dt>                                <!-- ps -->
        <friction-coefficient>1.0</friction-coefficient>  <!-- 1/ps -->
        <number-of-steps>
            <conventional-md-prep>200000</conventional-md-prep>
            <conventional-md>1000000</conventional-md>
            <gamd-equilibration-prep>200000</gamd-equilibration-prep>
            <gamd-equilibration>1000000</gamd-equilibration>
            <gamd-production>50000000</gamd-production>
            <averaging-window-interval>50000</averaging-window-interval>
        </number-of-steps>
    </integrator>

    <input-files>
        <amber>
            <topology>complex.prmtop</topology>
            <coordinates type="rst7">complex.rst7</coordinates>
        </amber>
    </input-files>

    <outputs>
        <directory>output/</directory>
        <overwrite-output>True</overwrite-output>
        <reporting>
            <energy><interval>5000</interval></energy>
            <coordinates><file-type>DCD</file-type><interval>5000</interval></coordinates>
            <statistics><interval>5000</interval></statistics>
        </reporting>
    </outputs>
</gamd>
```

**Step counts:**
- The total run is `conventional-md + gamd-equilibration + gamd-production` steps.
- The two `-prep` counts are the first part of their stage, not extra steps. They are the equilibration period before boost statistics start being collected.
- `conventional-md` and `gamd-equilibration` must be multiples of `averaging-window-interval`.

### 5. Run

```bash
gamdRunner xml ligamd.xml                    # CUDA, GPU 0
gamdRunner xml ligamd.xml -p CUDA -d 1       # another GPU
gamdRunner xml ligamd.xml -r                 # restart from the last checkpoint
```

Run several independent replicas, each with a different `<random-seed>` and its own output directory (`-o`). That usually samples unbinding better than one long trajectory.

**Restart on the same GPU model.** OpenMM checkpoints are only portable between identical hardware and software (platform, GPU model, precision, OpenMM version). A CUDA checkpoint written on one GPU model and loaded on another can load without error but with the GaMD integrator state scrambled, and the run then fails with NaN. On a cluster with several GPU models, pin each run to one model, for example with a SLURM `--constraint` or `--gres=gpu:<model>:1`. Using another GPU of the same model (`-d`) is fine.

`gamdRunner -r` protects the run against this:

- After loading `gamd_restart.checkpoint` it checks the restored state: the integrator `stepCount` must match the checkpoint time, `thermal_energy` must equal kT at the configured `<temperature>`, and the potential energy must be finite. If any check fails it stops with a `CheckpointRestoreError` before writing anything, so the checkpoint and all output files are left as they were. Restart again on the original GPU model.
- If the checks pass, it copies the checkpoint to `gamd_restart.checkpoint.bak` before the first new checkpoint is written. If the restarted run fails and leaves an unusable checkpoint, copy the `.bak` back to `gamd_restart.checkpoint` and restart from it.
- The platform and device of each start are recorded in `platform-info.txt`. `-r` warns when they differ from the recorded ones.

### 6. Outputs

Main files in the output directory:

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

Reweight free-energy profiles from `gamd.log` with [PyReweighting](https://github.com/MiaoLab20/PyReweighting).

**Reading `gamd.log` for LiGaMD.** The column names come from the general GaMD code, so for LiGaMD:

| Mode | First column set | Second column set |
|---|---|---|
| `ligamd`, `upper-ligamd` | `Total`: total potential energy only; weight is always 1 and boost always 0 | `NonBonded`: **the ligand boost** |
| `ligamd-dual`, `upper-ligamd-dual` | `NonBonded`: **the ligand boost** | `Dihedral`: the second boost, on the remaining potential energy (group 0) |
| `ligamd-dual-dihedral`, `upper-ligamd-dual-dihedral` | `NonBonded`: **the ligand boost** | `Dihedral`: the dihedral boost (group 2) |

The total boost of a frame is the sum of the two boost-energy columns (columns 7 and 8). In single-ligand modes column 7 is always 0, so the sum is just the ligand boost.

### How the LiGaMD boost works

**Force groups.**

| Group | Contents | Boost |
|---|---|---|
| 0 | Everything else, i.e. the remaining potential energy: the full `NonbondedForce` (every ligand copy included, with PME reciprocal space), bonds, angles, torsions (except in `-dihedral` modes), barostat, and **−E_L** | second boost (`sigma0` `secondary`) in `ligamd-dual` and `upper-ligamd-dual`; none otherwise |
| 1 | **+E_L**, the bound ligand's non-bonded interaction energy | ligand boost (`sigma0` `primary`) |
| 2 | `-dihedral` modes only: all `PeriodicTorsionForce` and `CMAPTorsionForce` terms | dihedral boost (`sigma0` `secondary`) |

**What E_L contains.** E_L is a sum over every atom pair with at least one atom of the bound ligand copy (copy 0 of `timask1`), excluding 1-2, 1-3 and 1-4 pairs:
- **Lennard-Jones:** Lorentz-Berthelot mixing, with the same cutoff and switching function as the main force.
- **Coulomb:** the same direct-space kernel the main force uses for your `<nonbonded-method>`:

| `<nonbonded-method>` | Coulomb kernel in E_L |
|---|---|
| `PME`, `Ewald` | Ewald real-space `erfc(αr)/r`, with α taken from the main force |
| `CutoffPeriodic`, `CutoffNonPeriodic` | Reaction field `1/r + k_rf·r² − c_rf` |
| `NoCutoff` | `1/r` |

Ligand–ligand pairs beyond 1-4 are included, so the ligand's own long-range intramolecular interactions are boosted too.

**What the ligand boost does not include.** These terms stay in group 0. In `ligamd-dual` and `upper-ligamd-dual` they get the second boost instead; in the other modes they are not boosted:
- PME reciprocal-space (long-range) electrostatics of the ligand. `CustomNonbondedForce` cannot compute reciprocal space, and the LiGaMD paper does not state how this part is treated. The benzamidine–trypsin benchmark gives indirect evidence that the original includes it: the ligand energy here has `sigmaV` ~ 3.3 kcal/mol, adding the reciprocal-space contribution raises it to ~ 6.5, and the paper's `sigma0` of 4.0 is only usable if `sigmaV` exceeds 4. Treat this as a likely deviation rather than a settled one.
- The ligand's 1-4 interactions, bonds, angles and dihedrals
- The LJ long-range dispersion correction

**The unboosted potential is exact.** The main `NonbondedForce` is left untouched. E_L is added in group 1 and the same term with opposite sign is added in group 0, so the two cancel exactly. When the boost is zero, the dynamics are identical to plain MD with your force field, including full PME.

As a result:
- Group 0's energy is the total potential energy minus E_L, which is what the LiGaMD second boost acts on.
- `state-data.log` lists two `CustomNonbondedForce` entries with equal and opposite energies. That is expected.

### Multiple ligand copies

LiGaMD is meant to run with several copies of the ligand: one bound and the rest free in solvent, so that rebinding happens often enough to count and the ligand concentration that enters k_on is defined. The paper used 10 benzamidine copies (0.053 M) for trypsin.

- Make `<timask1>` match every copy, e.g. `resname BEN`. Each copy must be a single residue of the same molecule, with the same atom order. The first matched residue is copy 0.
- Only copy 0 is boosted (group 1). The other copies interact through the main `NonbondedForce` like any other molecule, so they are in group 0 and get the second boost in `ligamd-dual` and `upper-ligamd-dual`.
- The force groups are fixed when the system is built, so the boost cannot move to another molecule. Instead, every `<swap-interval>` steps the run checks whether copy 0 is still bound. If it has left the site and another copy is bound, the two copies swap positions and velocities. The closest bound copy is chosen when several are bound.
- A copy is bound when any of its atoms is within `<swap-cutoff>` of any atom of `<swap-site>`, using the minimum image across periodic boundaries. `<swap-ligand-atoms>` limits that test to some atoms of each copy; the swap still exchanges whole molecules.
- The paper's criterion for trypsin–benzamidine is the ligand N within 3.7 Å of Asp189 CG. To match it, set `<swap-ligand-atoms>` to the amidine nitrogens, e.g. `name N1 or name N2` (use your ligand's atom names). With the default (every atom, hydrogens included), a copy whose amidine hydrogens touch Asp189 counts as bound while its N is still 4–5 Å away, so the boost can move to a copy that only grazes the pocket.
- `<swap-site>` is an MDTraj selection in your topology's own numbering. An Amber prmtop numbers residues from 1, so Asp189 in chymotrypsin numbering is usually not `resSeq 189` there; check the residue in your topology first.
- Copies are checked once per reporting batch (the GCD of the reporting intervals), so a `<swap-interval>` shorter than that batch is checked once per batch.
- Each swap is written to `ligand-swaps.log`. Because a swap exchanges molecules, a ligand residue's trajectory jumps at each logged step; use the log to follow a physical molecule.

Without `<swap-site>`, or with a single copy, nothing is swapped. A multi-copy run without `<swap-site>` prints a warning, because the boost then stays on copy 0 even after it drifts into bulk solvent.

| Tag | Default | Meaning |
|---|---|---|
| `<swap-site>` | none | MDTraj selection of the binding-site atoms |
| `<swap-cutoff>` | `0.37` | Binding distance, nm |
| `<swap-interval>` | `500` | Steps between checks |
| `<swap-ligand-atoms>` | every ligand atom | MDTraj selection applied within each copy: the ligand atoms whose distance to the site decides "bound" |

### LiGaMD2: pocket boost

LiGaMD2 (Wang & Miao, *J. Chem. Theory Comput.* 2023, 19, 733) is meant for ligands in closed or buried pockets, where weakening the ligand's interactions alone still leaves it trapped. Its selective boost acts on the "ligand essential potential energy" (Eq. 5 of the paper). With S = bound ligand copy 0 + the binding-pocket residues:

- every non-bonded pair with at least one atom in S: ligand–ligand, pocket–pocket, ligand–pocket, and both with the rest of the protein and the solvent, 1-4 pairs included;
- the bonds, angles, torsions and CMAP terms whose atoms all lie in S, including the ligand's own.

Bonded terms that cross the pocket boundary stay with the rest of the potential, which gets the second boost.

| Tag | Default | Meaning |
|---|---|---|
| `<pocket>` | none | MDTraj selection of the pocket; whole residues are used |
| `<pocket-cutoff>` | `0.5` | Without `<pocket>`: protein residues with any atom within this distance (nm) of copy 0 in the input coordinates (the paper's 5 Å) |

The pocket is chosen once, from the input coordinates, and stays fixed; the log lists its residues. The automatic choice takes protein residues only. To boost a cofactor that lines the pocket, such as a heme, list it explicitly, e.g. `<pocket>resname HEM or (protein and resid 104 to 120)</pocket>` with your topology's names and numbering.

In the paper's runs the thresholds were upper bound for the selective boost and lower bound for the second (`mixed-ligamd2-dual`), with (σ0P, σ0D) = (7.0–9.0, 6.0) kcal/mol. Multiple ligand copies and `<swap-site>` work as for LiGaMD; the pocket stays fixed and the boost follows the bound copy.

**How it is computed.** The non-bonded part uses the same +E (group 1) / −E (group 0) pair as LiGaMD, so the main `NonbondedForce` and PME are untouched. The 1-4 pairs touching S and the bonded terms inside S are moved out of their forces into `LiGaMDEssential*` forces in group 1. The total potential energy is unchanged; `state-data.log` shows the moved terms under those names.

### LiGaMD3: triple boost

LiGaMD3 (Wang & Miao, *J. Chem. Theory Comput.* 2024, 20, 5829) splits the potential into three boosted parts:

| Group | Energy | Paper | `ligamd3` threshold | sigma0 tag |
|---|---|---|---|---|
| 1 | Ligand essential non-bonded energy: copy 0 with itself and with the receptor (V_LL,nb + V_PL,nb) | Eq. 5 | upper | `<primary>` |
| 0 | Remaining non-bonded energy, including PME and the ligand's interactions with water, ions and other copies | Eq. 9 | upper | `<secondary>` |
| 2 | All bonded energy: bonds, angles, torsions, CMAP | Eq. 11 | lower | `<tertiary>` |

The paper used (σ0P, σ0D, σ0B) = (2.0, 6.0, 6.0) kcal/mol.

| Tag | Default | Meaning |
|---|---|---|
| `<receptor>` | every residue that is not water, a free ion (single atom, no bonds) or a ligand copy | MDTraj selection of the "protein" P in V_PL. The default includes cofactors, e.g. an MCPB heme with its bonded iron; free ions, including a structural Ca2+ without bonds, are left out |
| `<sigma0><tertiary>` | `6.0` | Upper limit of the bonded boost's standard deviation, kcal/mol |

1-4 pairs are non-bonded exceptions in OpenMM and belong to group 0.

**`gamd.log` for LiGaMD3.** Columns 1–10 are as for the dual modes (`NonBonded` = ligand boost, `Dihedral` = remaining non-bonded boost). Four columns are appended for the bonded boost: 11 unboosted bonded energy, 12 its force weight, 13 its boost energy, 14 its effective harmonic constant. The total boost of a frame is columns 7 + 8 + 13; give that sum to PyReweighting.

---

## Important Options

To see all available command-line options:

```bash
gamdRunner -h
```

---

## Current Status

The following GaMD boost types are implemented (upper and lower bound versions):

- `dihedral`
- `total`
- `dual total/dihedral`
- `non-bonded`
- `dual non-bonded/dihedral`
- `ligamd` (Ligand-specific non-bonded boost)
- `ligamd-dual` (Ligand non-bonded + remaining potential energy boost, with multi-copy swapping)
- `ligamd-dual-dihedral` (Ligand non-bonded + dihedral boost; the previous `ligamd-dual`)
- `mixed-ligamd-dual` (LiGaMD with the paper's upper/lower thresholds)
- `ligamd2`, `ligamd2-dual`, `mixed-ligamd2-dual` (LiGaMD2: ligand + binding-pocket selective boost)
- `ligamd3`, `lower-ligamd3` (LiGaMD3: ligand, remaining non-bonded and bonded triple boost)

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
