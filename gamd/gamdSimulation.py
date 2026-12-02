import os
import mdtraj
import parmed
import openmm as openmm
import openmm.app as openmm_app
import openmm.unit as unit
from openmm import XmlSerializer
from openmm.app import PDBFile
import copy
import math
import warnings

from gamd import parser
from gamd.integrator_factory import *
from gamd.integrator_factory import (ESSENTIAL_FORCE_PREFIX, LIGAND_FORCE_NAME,
                                     is_ligamd_boost_type, is_ligamd2_boost_type,
                                     is_ligamd3_boost_type)
from gamd.ligand_swap import (LigandCopySwapper, group_ligand_copies,
                              minimum_image_distance, select_probe_atoms)
import numpy as np

def load_pdb_positions_and_box_vectors(pdb_coords_filename, need_box):
    try:
        positions = openmm_app.PDBxFile(pdb_coords_filename)
    except:
        positions = openmm_app.PDBFile(pdb_coords_filename)
    pdb_parmed = parmed.load_file(pdb_coords_filename)
    if need_box:
        assert pdb_parmed.box_vectors is not None, "No box vectors found in {}.".format(pdb_coords_filename)
    return positions, pdb_parmed.box_vectors


def _main_nonbonded_force(system):
    for force in system.getForces():
        if isinstance(force, openmm.NonbondedForce):
            return force
    raise Exception("LiGaMD Error: System does not have a NonbondedForce.")


def _add_boosted_nonbonded(system, boosted_atoms, partner_atoms=None):
    """
    Add the non-bonded interaction energy between `boosted_atoms` and
    `partner_atoms` (default: every atom), each pair once and excluding the
    main force's exception pairs, as +E in group 1 and -E in group 0. The main
    NonbondedForce is left untouched, so the total potential is unchanged.
    """
    boosted_set = set(int(i) for i in boosted_atoms)
    all_indices = (set(range(system.getNumParticles())) if partner_atoms is None
                   else set(int(i) for i in partner_atoms) | boosted_set)
    nb_force = _main_nonbonded_force(system)

    # E_L uses the direct-space Coulomb kernel of the main force's method, so the
    # boosted energy tracks what NonbondedForce computes. A CustomNonbondedForce
    # cannot do reciprocal space; that part stays in the main force, unboosted.
    method = nb_force.getNonbondedMethod()
    if method in (openmm.NonbondedForce.PME, openmm.NonbondedForce.Ewald, openmm.NonbondedForce.LJPME):
        alpha, _, _, _ = nb_force.getPMEParameters()
        alpha = alpha.value_in_unit(unit.nanometer**-1)
        if alpha == 0.0:
            # alpha left at "auto": derive it the same way OpenMM does
            tol = nb_force.getEwaldErrorTolerance()
            alpha = math.sqrt(-math.log(2.0 * tol)) / nb_force.getCutoffDistance().value_in_unit(unit.nanometer)
        coulomb = f"erfc({alpha}*r)/r"
    elif method in (openmm.NonbondedForce.CutoffPeriodic, openmm.NonbondedForce.CutoffNonPeriodic):
        # reaction field, matching what NonbondedForce uses for these methods
        rc = nb_force.getCutoffDistance().value_in_unit(unit.nanometer)
        eps = nb_force.getReactionFieldDielectric()
        krf = (eps - 1) / ((2 * eps + 1) * rc**3)
        crf = 3 * eps / ((2 * eps + 1) * rc)
        coulomb = f"(1/r + {krf}*r^2 - {crf})"
    else:
        coulomb = "1/r"

    if method in (openmm.NonbondedForce.PME, openmm.NonbondedForce.Ewald,
                  openmm.NonbondedForce.LJPME, openmm.NonbondedForce.CutoffPeriodic):
        custom_method = openmm.CustomNonbondedForce.CutoffPeriodic
    elif method == openmm.NonbondedForce.NoCutoff:
        custom_method = openmm.CustomNonbondedForce.NoCutoff
    else:
        custom_method = openmm.CustomNonbondedForce.CutoffNonPeriodic

    particle_params = [nb_force.getParticleParameters(i) for i in range(system.getNumParticles())]
    # 1-2/1-3/1-4 pairs are excluded here and stay in the main force's exceptions.
    exclusions = [nb_force.getExceptionParameters(i)[:2] for i in range(nb_force.getNumExceptions())]

    def make_ligand_force(sign, group):
        force = openmm.CustomNonbondedForce(f"""
            {sign}*(4*epsilon*((sigma/r)^12-(sigma/r)^6) + 138.935456*charge1*charge2*{coulomb});
            sigma=0.5*(sigma1+sigma2);
            epsilon=sqrt(epsilon1*epsilon2);
        """)
        force.addPerParticleParameter("charge")
        force.addPerParticleParameter("sigma")
        force.addPerParticleParameter("epsilon")
        for charge, sigma, epsilon in particle_params:
            force.addParticle([charge, sigma, epsilon])
        for p1, p2 in exclusions:
            force.addExclusion(p1, p2)
        force.addInteractionGroup(boosted_set, all_indices)
        force.setNonbondedMethod(custom_method)
        force.setCutoffDistance(nb_force.getCutoffDistance())
        if nb_force.getUseSwitchingFunction():
            force.setUseSwitchingFunction(True)
            force.setSwitchingDistance(nb_force.getSwitchingDistance())
        force.setForceGroup(group)
        return force

    bound = make_ligand_force(1, group=1)
    bound.setName(LIGAND_FORCE_NAME)
    system.addForce(bound)
    cancel = make_ligand_force(-1, group=0)
    cancel.setName(LIGAND_FORCE_NAME + "Cancel")
    system.addForce(cancel)
    return nb_force


def separate_ligand_interactions(system, topology, timask1):
    """
    Expose the bound ligand's nonbonded interaction energy E_L (its atoms with
    every atom) as Force Group 1 so it can be boosted.

    timask1 may match several copies of the ligand, one residue each. Only
    copy 0, the first matched residue, is the bound ligand and enters E_L; the
    other copies stay in the main NonbondedForce like any other molecule, in
    group 0. LigandCopySwapper keeps the bound molecule in the copy-0 slot.

    The main NonbondedForce is left untouched for every copy, so the unboosted
    potential is exactly the original one (including PME reciprocal space).
    E_L is added in group 1 and the same term with opposite sign is added in
    group 0; the two cancel in the total energy. Group 0 is therefore the
    remaining potential energy, which the LiGaMD dual boost boosts second.
    """
    print(f"LiGaMD: Isolating ligand atoms using mask: {timask1}")

    copies = group_ligand_copies(topology, timask1)
    ligand_indices = copies[0]

    _add_boosted_nonbonded(system, ligand_indices)

    print(f"LiGaMD: Exposed nonbonded energy of {len(ligand_indices)} ligand atoms "
          f"(copy 0 of {len(copies)}) as Force Group 1.")
    return system


def select_receptor_atoms(topology, copies, selection=None):
    """
    LiGaMD3 receptor atoms. With `selection` (MDTraj), those atoms minus the
    ligand copies. Otherwise every residue that is not water, not a free ion
    (a single-atom residue with no bonds) and not a ligand copy: protein plus
    cofactors, e.g. a heme split into MCPB residues including its bonded iron.
    """
    md_top = mdtraj.Topology.from_openmm(topology)
    ligand_atoms = {i for c in copies for i in c}
    if selection is not None:
        atoms = [int(i) for i in md_top.select(selection) if int(i) not in ligand_atoms]
        if not atoms:
            raise ValueError(f"LiGaMD3 Error: receptor selection '{selection}' matches no "
                             "atoms outside the ligand copies.")
        return atoms
    bonded = set()
    for a, b in md_top.bonds:
        bonded.update((a.index, b.index))
    atoms = []
    for residue in md_top.residues:
        if residue.is_water:
            continue
        if residue.n_atoms == 1 and residue.atom(0).index not in bonded:
            continue   # free ion
        atoms.extend(a.index for a in residue.atoms if a.index not in ligand_atoms)
    if not atoms:
        raise ValueError("LiGaMD3 Error: no receptor atoms found; set <receptor>.")
    return atoms


def separate_ligamd3_interactions(system, topology, timask1, receptor=None):
    """
    LiGaMD3 (Wang & Miao, JCTC 2024, 20, 5829), Eq. 5: the selectively boosted
    energy is the ligand's essential non-bonded energy V_L = V_LL,nb + V_PL,nb,
    i.e. bound copy 0 with itself and with the receptor. Its interactions with
    water, ions and the other ligand copies (V_LE) belong to the remaining
    non-bonded energy V_D (group 0, second boost). Bonded terms go to group 2
    (third boost); see integrator_factory.set_ligamd3_groups.

    Returns the receptor atom indices.
    """
    print(f"LiGaMD3: Isolating ligand atoms using mask: {timask1}")
    copies = group_ligand_copies(topology, timask1)
    receptor_atoms = select_receptor_atoms(topology, copies, receptor)
    _add_boosted_nonbonded(system, copies[0], receptor_atoms)
    how = f"selection '{receptor}'" if receptor is not None else "all but water, free ions and ligand copies"
    print(f"LiGaMD3: ligand essential non-bonded energy = copy 0 ({len(copies[0])} atoms, of "
          f"{len(copies)} copies) with itself and {len(receptor_atoms)} receptor atoms ({how}) "
          "as Force Group 1.")
    return receptor_atoms


def _positions_nm(positions):
    if unit.is_quantity(positions):
        positions = positions.value_in_unit(unit.nanometer)
    return np.array([[float(v[0]), float(v[1]), float(v[2])] for v in positions])


def _box_nm(box_vectors):
    if box_vectors is None:
        return None
    if unit.is_quantity(box_vectors):
        box_vectors = box_vectors.value_in_unit(unit.nanometer)
    return np.array([[float(v[0]), float(v[1]), float(v[2])] for v in box_vectors])


def select_pocket_residues(topology, positions, box_vectors, copies, cutoff=0.5 * unit.nanometer,
                           selection=None):
    """
    Binding-pocket residues for LiGaMD2, as residue indices of `topology`.

    With `selection` (an MDTraj selection), every residue with an atom in it.
    Otherwise every protein residue with any atom within `cutoff` of any atom
    of ligand copy 0 in `positions` (minimum image when a box is given), the
    "protein residues within 5 A of ligand" of Wang & Miao 2023. Non-protein
    residues such as a heme are only included through `selection`. The pocket
    is fixed for the whole run.
    """
    md_top = mdtraj.Topology.from_openmm(topology)
    ligand_residues = {md_top.atom(c[0]).residue.index for c in copies}
    if selection is not None:
        atoms = md_top.select(selection)
        residues = sorted({md_top.atom(int(i)).residue.index for i in atoms})
        if not residues:
            raise ValueError(f"LiGaMD2 Error: pocket selection '{selection}' matches no atoms.")
        overlap = ligand_residues & set(residues)
        if overlap:
            raise ValueError(f"LiGaMD2 Error: pocket selection '{selection}' includes ligand "
                             f"residues {sorted(overlap)}; the pocket must not contain the ligand.")
        return residues
    if unit.is_quantity(cutoff):
        cutoff = cutoff.value_in_unit(unit.nanometer)
    xyz = _positions_nm(positions)
    box = _box_nm(box_vectors)
    ligand_xyz = xyz[copies[0]]
    residues = []
    for residue in md_top.residues:
        if not residue.is_protein or residue.index in ligand_residues:
            continue
        atoms = [a.index for a in residue.atoms]
        if minimum_image_distance(xyz[atoms], ligand_xyz, box) < cutoff:
            residues.append(residue.index)
    if not residues:
        raise ValueError(f"LiGaMD2 Error: no protein residue within {cutoff} nm of ligand copy 0. "
                         "Check timask1 and the input coordinates, or set <pocket>.")
    return residues


def separate_ligand_essential_energy(system, topology, positions, box_vectors, timask1,
                                     pocket=None, pocket_cutoff=0.5 * unit.nanometer):
    """
    LiGaMD2 (Wang & Miao, JCTC 2023, 19, 733): expose the "ligand essential
    potential energy" as force group 1. With S = ligand copy 0 + pocket
    residues, it is

      * every non-bonded pair with at least one atom in S (ligand-ligand,
        pocket-pocket, ligand-pocket, and both with the rest of the protein
        and the solvent), including those 1-4 pairs, and
      * the bonded terms (bonds, angles, torsions, CMAP) whose atoms all lie
        in S.

    Bonded terms crossing the pocket boundary stay in group 0 with everything
    else. The non-bonded part is added as +E in group 1 and -E in group 0 (the
    main NonbondedForce is untouched, so PME reciprocal space stays exact and
    unboosted); the bonded and 1-4 terms are moved out of their forces into
    new forces in group 1. The total potential energy is unchanged.

    Returns the pocket residue indices.
    """
    print(f"LiGaMD2: Isolating ligand atoms using mask: {timask1}")
    copies = group_ligand_copies(topology, timask1)
    pocket_residues = select_pocket_residues(topology, positions, box_vectors, copies,
                                             pocket_cutoff, pocket)
    residue_list = list(topology.residues())
    pocket_atoms = [a.index for r in pocket_residues for a in residue_list[r].atoms()]
    boosted = set(copies[0]) | set(pocket_atoms)

    nb_force = _add_boosted_nonbonded(system, boosted)

    # 1-4 (and any other non-zero) exceptions with an atom in S: move them out
    # of the main force into group 1. Their pairs stay excluded everywhere.
    pairs = openmm.CustomBondForce(
        "138.935456*chargeProd/r + 4*epsilon*((sigma/r)^12-(sigma/r)^6)")
    for name in ("chargeProd", "sigma", "epsilon"):
        pairs.addPerBondParameter(name)
    pairs.setUsesPeriodicBoundaryConditions(nb_force.getExceptionsUsePeriodicBoundaryConditions())
    for i in range(nb_force.getNumExceptions()):
        p1, p2, qq, sigma, epsilon = nb_force.getExceptionParameters(i)
        if (p1 in boosted or p2 in boosted) and (qq._value != 0.0 or epsilon._value != 0.0):
            pairs.addBond(p1, p2, [qq, sigma, epsilon])
            nb_force.setExceptionParameters(i, p1, p2, 0.0, sigma, 0.0)
    moved = {"1-4 pairs": pairs.getNumBonds()}
    new_forces = [(pairs, "Pairs14")]

    inside = lambda *atoms: all(a in boosted for a in atoms)
    for force in list(system.getForces()):
        if isinstance(force, openmm.HarmonicBondForce):
            new = openmm.HarmonicBondForce()
            for i in range(force.getNumBonds()):
                a, b, r0, k = force.getBondParameters(i)
                if inside(a, b) and k._value != 0.0:
                    new.addBond(a, b, r0, k)
                    force.setBondParameters(i, a, b, r0, 0.0)
            label, count = "Bonds", new.getNumBonds()
        elif isinstance(force, openmm.HarmonicAngleForce):
            new = openmm.HarmonicAngleForce()
            for i in range(force.getNumAngles()):
                a, b, c, theta0, k = force.getAngleParameters(i)
                if inside(a, b, c) and k._value != 0.0:
                    new.addAngle(a, b, c, theta0, k)
                    force.setAngleParameters(i, a, b, c, theta0, 0.0)
            label, count = "Angles", new.getNumAngles()
        elif isinstance(force, openmm.PeriodicTorsionForce):
            new = openmm.PeriodicTorsionForce()
            for i in range(force.getNumTorsions()):
                a, b, c, d, n, phase, k = force.getTorsionParameters(i)
                if inside(a, b, c, d) and k._value != 0.0:
                    new.addTorsion(a, b, c, d, n, phase, k)
                    force.setTorsionParameters(i, a, b, c, d, n, phase, 0.0)
            label, count = "Torsions", new.getNumTorsions()
        elif isinstance(force, openmm.CMAPTorsionForce):
            new = openmm.CMAPTorsionForce()
            for m in range(force.getNumMaps()):
                size, energy = force.getMapParameters(m)
                new.addMap(size, energy)
            zero_maps = {}
            for i in range(force.getNumTorsions()):
                m, a1, a2, a3, a4, b1, b2, b3, b4 = force.getTorsionParameters(i)
                if inside(a1, a2, a3, a4, b1, b2, b3, b4):
                    new.addTorsion(m, a1, a2, a3, a4, b1, b2, b3, b4)
                    size = force.getMapParameters(m)[0]
                    if size not in zero_maps:
                        zero_maps[size] = force.addMap(size, [0.0] * size * size)
                    force.setTorsionParameters(i, zero_maps[size], a1, a2, a3, a4, b1, b2, b3, b4)
            label, count = "CMAP", new.getNumTorsions()
        else:
            continue
        if count:
            new.setUsesPeriodicBoundaryConditions(force.usesPeriodicBoundaryConditions())
            new_forces.append((new, label))
        moved[label] = moved.get(label, 0) + count

    for force, label in new_forces:
        if label == "Pairs14" and force.getNumBonds() == 0:
            continue
        force.setName(ESSENTIAL_FORCE_PREFIX + label)
        force.setForceGroup(1)
        system.addForce(force)

    names = [f"{residue_list[r].name}{residue_list[r].id}" for r in pocket_residues]
    how = f"selection '{pocket}'" if pocket is not None else f"within {pocket_cutoff} of copy 0"
    print(f"LiGaMD2: pocket = {len(pocket_residues)} residues ({how}): {' '.join(names)}")
    print(f"LiGaMD2: boosted set = {len(copies[0])} ligand atoms (copy 0 of {len(copies)}) + "
          f"{len(pocket_atoms)} pocket atoms; moved to Force Group 1: "
          + ", ".join(f"{v} {k}" for k, v in moved.items()))
    return pocket_residues


def create_ligand_swapper(system, topology, timask1, swap_site,
                          swap_cutoff=0.37 * unit.nanometer, swap_interval=500,
                          swap_ligand_atoms=None):
    """
    Build the LigandCopySwapper for a multi-copy LiGaMD run, or return None
    when there is nothing to swap: a single copy, or no swap site. A
    multi-copy run without a swap site warns, since the boost then stays on
    copy 0 even after it drifts into bulk solvent. `swap_ligand_atoms` (an
    MDTraj selection applied within each copy) limits the bound test to those
    ligand atoms; by default every ligand atom counts.
    """
    copies = group_ligand_copies(topology, timask1)
    if len(copies) < 2:
        if swap_site is not None:
            print("LiGaMD: timask1 matches a single ligand copy; swap-site is ignored.")
        return None
    if swap_site is None:
        warnings.warn(
            f"LiGaMD: timask1 matches {len(copies)} ligand copies but no "
            "<swap-site> is set. Only copy 0 is boosted, and it stays boosted "
            "even after it leaves the binding site. Set <swap-site> so the "
            "boost moves to whichever copy is bound.")
        return None
    site_indices = mdtraj.Topology.from_openmm(topology).select(swap_site)
    if len(site_indices) == 0:
        raise ValueError(
            f"LiGaMD Error: swap-site '{swap_site}' matches no atoms. Residue "
            "numbers are those of the input topology (an Amber prmtop numbers "
            "residues from 1), not necessarily the literature numbering.")
    probe = None
    if swap_ligand_atoms is not None:
        probe = select_probe_atoms(topology, copies, swap_ligand_atoms)
    swapper = LigandCopySwapper(copies, site_indices, cutoff=swap_cutoff,
                                interval=swap_interval, system=system, probe=probe)
    measured = ("every ligand atom" if swap_ligand_atoms is None
                else f"ligand atoms '{swap_ligand_atoms}' ({len(probe)} per copy)")
    print(f"LiGaMD: {len(copies)} ligand copies; swapping the boosted copy when it "
          f"leaves '{swap_site}' (cutoff {swapper.cutoff} nm from {measured}, "
          f"every {swapper.interval} steps).")
    return swapper


class GamdSimulation:
    def __init__(self):
        self.system = None
        self.integrator = None
        self.simulation = None
        self.traj_reporter = None
        self.first_boost_group = None
        self.second_boost_group = None
        self.first_boost_type = None
        self.second_boost_type = None
        self.third_boost_group = None
        self.third_boost_type = None
        self.topology = None
        self.positions = None
        self.box_vectors = None
        self.platform = "CUDA"
        self.device_index = 0
        self.ligand_swapper = None
        self.pocket_residues = None
        self.receptor_atoms = None


class GamdSimulationFactory:
    def __init__(self):
        return

    def createGamdSimulation(self, config, platform_name, device_index):
        # ... (Same initialization logic as original until System Creation) ...
        # Copying standard init logic for brevity, insert full original code here if needed
        # Assuming the standard factory logic for reading files is here:
        
        need_box = True
        # [Standard Nonbonded Setup Code from original file]
        if config.system.nonbonded_method == "pme":
            nonbondedMethod = openmm_app.PME
        elif config.system.nonbonded_method == "nocutoff":
            nonbondedMethod = openmm_app.NoCutoff
            need_box = False
        elif config.system.nonbonded_method == "cutoffnonperiodic":
            nonbondedMethod = openmm_app.CutoffNonPeriodic
        elif config.system.nonbonded_method == "cutoffperiodic":
            nonbondedMethod = openmm_app.CutoffPeriodic
        elif config.system.nonbonded_method == "ewald":
            nonbondedMethod = openmm_app.Ewald
        else:
            raise Exception("nonbonded method not found")

        if config.system.constraints == "none" or config.system.constraints is None:
            constraints = None
        elif config.system.constraints == "hbonds":
            constraints = openmm_app.HBonds
        elif config.system.constraints == "allbonds":
            constraints = openmm_app.AllBonds
        elif config.system.constraints == "hangles":
            constraints = openmm_app.HAngles
        else:
            raise Exception("constraints not found")

        gamdSimulation = GamdSimulation()
        gamdSimulation.topology = None
        gamdSimulation.positions = None
        gamdSimulation.box_vectors = None

        # --- LOAD FILES (Standard) ---
        if config.input_files.amber is not None:
            prmtop = openmm_app.AmberPrmtopFile(config.input_files.amber.topology)
            topology = prmtop
            if config.input_files.amber.coordinates_filetype in ["inpcrd", "rst7"]:
                positions = openmm_app.AmberInpcrdFile(config.input_files.amber.coordinates)
                box_vectors = positions.boxVectors
            elif config.input_files.amber.coordinates_filetype == "pdb":
                pdb_coords_filename = config.input_files.amber.coordinates
                positions, box_vectors = load_pdb_positions_and_box_vectors(pdb_coords_filename, need_box)
            else:
                raise Exception("Invalid input type")
            gamdSimulation.system = prmtop.createSystem(
                nonbondedMethod=nonbondedMethod,
                nonbondedCutoff=config.system.nonbonded_cutoff,
                constraints=constraints)
            gamdSimulation.topology = topology.topology
            gamdSimulation.positions = positions.positions
            gamdSimulation.box_vectors = box_vectors
            
        elif hasattr(config.input_files, "openmm"):
            # OpenMM XML support
            system_file = config.input_files.openmm.system
            state_file = config.input_files.openmm.state
            with open(system_file, 'r') as sf:
                gamdSimulation.system = XmlSerializer.deserialize(sf.read())
            with open(state_file, 'r') as stf:
                state = XmlSerializer.deserialize(stf.read())
            gamdSimulation.topology = PDBFile(config.input_files.openmm.topology).topology
            gamdSimulation.positions = state.getPositions()
            gamdSimulation.box_vectors = state.getPeriodicBoxVectors()

        elif config.input_files.charmm is not None:
            # Charmm support (keeping original logic)
            psf = openmm_app.CharmmPsfFile(config.input_files.charmm.topology)
            if config.input_files.charmm.coordinates_filetype == "crd":
                positions = openmm_app.CharmmCrdFile(config.input_files.charmm.coordinates)
            elif config.input_files.charmm.coordinates_filetype == "pdb":
                positions = openmm_app.PDBFile(config.input_files.charmm.coordinates)
            if config.input_files.charmm.is_config_box_vector_defined:
                psf.setBox(*config.input_files.charmm.box_vectors)
            params = openmm_app.CharmmParameterSet(*config.input_files.charmm.parameters)
            topology = psf
            gamdSimulation.system = psf.createSystem(
                params=params,
                nonbondedMethod=nonbondedMethod,
                nonbondedCutoff=config.system.nonbonded_cutoff,
                switchDistance=config.system.switch_distance,
                ewaldErrorTolerance = config.system.ewald_error_tolerance,
                constraints=constraints)
            gamdSimulation.topology = topology.topology
            gamdSimulation.positions = positions.positions
            if hasattr(positions, 'boxVectors'):
                gamdSimulation.box_vectors = positions.boxVectors
            else:
                gamdSimulation.box_vectors = None

        # --- LIGAMD FORCE SPLITTING ---
        # If LiGaMD is requested, we must modify the system structure BEFORE creating the integrator
        boost_type = config.integrator.boost_type
        # Same test as GamdIntegratorFactory, so every LiGaMD alias is split.
        if is_ligamd_boost_type(boost_type):
            if not hasattr(config.integrator, "timask1") or config.integrator.timask1 is None:
                raise Exception("LiGaMD Error: 'timask1' must be defined in the XML integrator section.")
            
            if is_ligamd3_boost_type(boost_type):
                gamdSimulation.receptor_atoms = separate_ligamd3_interactions(
                    gamdSimulation.system,
                    gamdSimulation.topology,
                    config.integrator.timask1,
                    config.integrator.receptor)
            elif is_ligamd2_boost_type(boost_type):
                gamdSimulation.pocket_residues = separate_ligand_essential_energy(
                    gamdSimulation.system,
                    gamdSimulation.topology,
                    gamdSimulation.positions,
                    gamdSimulation.box_vectors,
                    config.integrator.timask1,
                    config.integrator.pocket,
                    config.integrator.pocket_cutoff)
            else:
                gamdSimulation.system = separate_ligand_interactions(
                    gamdSimulation.system,
                    gamdSimulation.topology,
                    config.integrator.timask1
                )
            gamdSimulation.ligand_swapper = create_ligand_swapper(
                gamdSimulation.system,
                gamdSimulation.topology,
                config.integrator.timask1,
                config.integrator.swap_site,
                config.integrator.swap_cutoff,
                config.integrator.swap_interval,
                config.integrator.swap_ligand_atoms)

        # --- INTEGRATOR CREATION ---
        if config.integrator.algorithm == "langevin":
            gamdIntegratorFactory = GamdIntegratorFactory()
            result = gamdIntegratorFactory.get_integrator(
                config.integrator.boost_type, gamdSimulation.system, config.temperature,
                config.integrator.dt,
                config.integrator.number_of_steps.conventional_md_prep,
                config.integrator.number_of_steps.conventional_md,
                config.integrator.number_of_steps.gamd_equilibration_prep,
                config.integrator.number_of_steps.gamd_equilibration,
                config.integrator.number_of_steps.total_simulation_length,
                config.integrator.number_of_steps.averaging_window_interval,
                sigma0p=config.integrator.sigma0.primary,
                sigma0d=config.integrator.sigma0.secondary,
                sigma0b=config.integrator.sigma0.tertiary)

            [gamdSimulation.first_boost_group,
             gamdSimulation.second_boost_group,
             integrator, gamdSimulation.first_boost_type,
             gamdSimulation.second_boost_type] = result[:5]
            if len(result) == 7:   # LiGaMD3 third boost
                gamdSimulation.third_boost_group, gamdSimulation.third_boost_type = result[5:]
            
            integrator.setRandomNumberSeed(config.integrator.random_seed)
            integrator.setFriction(config.integrator.friction_coefficient)
            gamdSimulation.integrator = integrator

        else:
            raise Exception("Algorithm not implemented: {}".format(config.integrator.algorithm))

        # --- BAROSTAT & PLATFORM ---
        if config.barostat is not None:
            barostat = openmm.MonteCarloBarostat(
                config.barostat.pressure,
                config.temperature,
                config.barostat.frequency)
            gamdSimulation.system.addForce(barostat)

        properties = {}
        user_platform_name = platform_name.lower()
        if user_platform_name == "cuda":
            platform = openmm.Platform.getPlatformByName('CUDA')
            properties['CudaPrecision'] = 'mixed'
            properties['DeviceIndex'] = device_index
            gamdSimulation.simulation = openmm_app.Simulation(
                gamdSimulation.topology, gamdSimulation.system,
                gamdSimulation.integrator, platform, properties)
        elif user_platform_name == "opencl":
            platform = openmm.Platform.getPlatformByName('OpenCL')
            properties['DeviceIndex'] = device_index
            gamdSimulation.simulation = openmm_app.Simulation(
                gamdSimulation.topology, gamdSimulation.system,
                gamdSimulation.integrator, platform, properties)
        else:
            platform = openmm.Platform.getPlatformByName(platform_name)
            gamdSimulation.simulation = openmm_app.Simulation(
                gamdSimulation.topology, gamdSimulation.system,
                gamdSimulation.integrator, platform)

        # Set positions
        gamdSimulation.simulation.context.setPositions(gamdSimulation.positions)
        if gamdSimulation.box_vectors is not None:
            gamdSimulation.simulation.context.setPeriodicBoxVectors(*gamdSimulation.box_vectors)
        if config.run_minimization:
            gamdSimulation.simulation.minimizeEnergy()
        gamdSimulation.simulation.context.setVelocitiesToTemperature(config.temperature)

        # Reporters
        if config.outputs.reporting.coordinates_file_type == "dcd":
            gamdSimulation.traj_reporter = openmm_app.DCDReporter
        elif config.outputs.reporting.coordinates_file_type == "pdb":
            gamdSimulation.traj_reporter = openmm_app.PDBReporter
        elif config.outputs.reporting.coordinates_file_type == "h5":
            gamdSimulation.traj_reporter = mdtraj.reporters.HDF5Reporter

        return gamdSimulation
