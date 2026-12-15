# LiGaMD reference

Details that the [README](../README.md) links to but does not carry: what exactly is
boosted, how multiple ligand copies work, the LiGaMD2 and LiGaMD3 boost types, a complete
configuration file, and how to read `gamd.log`.

---

## A complete configuration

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

---

## How the LiGaMD boost works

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

---

## Multiple ligand copies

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

---

## LiGaMD2: pocket boost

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

---

## LiGaMD3: triple boost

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

## Reading `gamd.log`

**Reading `gamd.log` for LiGaMD.** The column names come from the general GaMD code, so for LiGaMD:

| Mode | First column set | Second column set |
|---|---|---|
| `ligamd`, `upper-ligamd` | `Total`: total potential energy only; weight is always 1 and boost always 0 | `NonBonded`: **the ligand boost** |
| `ligamd-dual`, `upper-ligamd-dual` | `NonBonded`: **the ligand boost** | `Dihedral`: the second boost, on the remaining potential energy (group 0) |
| `ligamd-dual-dihedral`, `upper-ligamd-dual-dihedral` | `NonBonded`: **the ligand boost** | `Dihedral`: the dihedral boost (group 2) |

The total boost of a frame is the sum of the two boost-energy columns (columns 7 and 8). In single-ligand modes column 7 is always 0, so the sum is just the ligand boost.

---

## Restarting a run

**Restart on the same GPU model.** OpenMM checkpoints are only portable between identical hardware and software (platform, GPU model, precision, OpenMM version). A CUDA checkpoint written on one GPU model and loaded on another can load without error but with the GaMD integrator state scrambled, and the run then fails with NaN. On a cluster with several GPU models, pin each run to one model, for example with a SLURM `--constraint` or `--gres=gpu:<model>:1`. Using another GPU of the same model (`-d`) is fine.

`gamdRunner -r` protects the run against this:

- After loading `gamd_restart.checkpoint` it checks the restored state: the integrator `stepCount` must match the checkpoint time, `thermal_energy` must equal kT at the configured `<temperature>`, and the potential energy must be finite. If any check fails it stops with a `CheckpointRestoreError` before writing anything, so the checkpoint and all output files are left as they were. Restart again on the original GPU model.
- If the checks pass, it copies the checkpoint to `gamd_restart.checkpoint.bak` before the first new checkpoint is written. If the restarted run fails and leaves an unusable checkpoint, copy the `.bak` back to `gamd_restart.checkpoint` and restart from it.
- The platform and device of each start are recorded in `platform-info.txt`. `-r` warns when they differ from the recorded ones.

---

## Running on a cluster

Partition and QoS names differ between clusters; the rest is generic:

```bash
#!/bin/bash
#SBATCH --partition=YOUR_GPU_PARTITION
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=24:00:00

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate ligamd
gamdRunner xml config.xml
```

Pin every restart to one GPU model, for example with `--constraint` or
`--gres=gpu:<model>:1`.
