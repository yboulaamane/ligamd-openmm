"""
Small systems for the LiGaMD tests: a four-atom "protein" residue with one
torsion, and any number of three-atom ligand copies, one residue each.
"""

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit

BOX_NM = 3.0
LIGAND_ATOMS = (("N1", "N", -0.4), ("C1", "C", 0.2), ("C2", "C", 0.2))
PROTEIN_ATOMS = (("CA", "C", 0.3), ("CB", "C", -0.2), ("CG", "C", -0.5), ("CD", "C", 0.4))


def build_ligand_system(n_copies, nonbonded_method=openmm.NonbondedForce.PME,
                        ligand_sizes=None):
    """
    Returns (system, topology, positions in nm as a numpy array).

    Residue 0 is the protein (resSeq 189, site atom "CG"); residues 1..n are
    ligand copies named LIG. ligand_sizes overrides the atom count per copy.
    """
    if ligand_sizes is None:
        ligand_sizes = [len(LIGAND_ATOMS)] * n_copies

    topology = app.Topology()
    chain = topology.addChain()
    system = openmm.System()
    nonbonded = openmm.NonbondedForce()
    bonds = openmm.HarmonicBondForce()
    torsions = openmm.PeriodicTorsionForce()
    bond_pairs = []
    positions = []

    protein = topology.addResidue("ASP", chain, id="189")
    protein_atoms = []
    for k, (name, element, charge) in enumerate(PROTEIN_ATOMS):
        atom = topology.addAtom(name, app.Element.getBySymbol(element), protein)
        protein_atoms.append(atom)
        system.addParticle(12.0)
        nonbonded.addParticle(charge, 0.34, 0.36)
        positions.append([1.5 + 0.15 * k, 1.5 + 0.05 * (k % 2), 1.5])
    for a, b in zip(protein_atoms[:-1], protein_atoms[1:]):
        topology.addBond(a, b)
        bonds.addBond(a.index, b.index, 0.15, 2.0e5)
        bond_pairs.append((a.index, b.index))
    torsions.addTorsion(*[a.index for a in protein_atoms], 3, 0.0, 5.0)

    for copy, size in enumerate(ligand_sizes):
        residue = topology.addResidue("LIG", chain, id=str(300 + copy))
        # well apart from each other and from the protein at z = 1.5 nm
        start = np.array([0.3 + 0.9 * (copy % 3), 0.4 + 0.9 * (copy // 3), 0.5])
        atoms = []
        for k in range(size):
            name, element, charge = LIGAND_ATOMS[k % len(LIGAND_ATOMS)]
            atom = topology.addAtom(name, app.Element.getBySymbol(element), residue)
            atoms.append(atom)
            system.addParticle(14.0 if element == "N" else 12.0)
            nonbonded.addParticle(charge, 0.32, 0.4)
            positions.append(list(start + [0.14 * k, 0.03 * k, 0.0]))
        for a, b in zip(atoms[:-1], atoms[1:]):
            topology.addBond(a, b)
            bonds.addBond(a.index, b.index, 0.14, 2.0e5)
            bond_pairs.append((a.index, b.index))

    nonbonded.createExceptionsFromBonds(bond_pairs, 0.8333, 0.5)
    nonbonded.setNonbondedMethod(nonbonded_method)
    if nonbonded_method != openmm.NonbondedForce.NoCutoff:
        nonbonded.setCutoffDistance(1.0 * unit.nanometer)
    system.addForce(nonbonded)
    system.addForce(bonds)
    system.addForce(torsions)

    box = [openmm.Vec3(BOX_NM, 0, 0), openmm.Vec3(0, BOX_NM, 0), openmm.Vec3(0, 0, BOX_NM)]
    system.setDefaultPeriodicBoxVectors(*box)
    topology.setPeriodicBoxVectors(box)
    return system, topology, np.array(positions)


def reference_context(system, positions, integrator=None):
    if integrator is None:
        integrator = openmm.VerletIntegrator(1.0 * unit.femtoseconds)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions * unit.nanometer)
    return context


def group_energy(context, groups):
    state = context.getState(getEnergy=True, groups=set(groups))
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
