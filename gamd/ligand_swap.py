"""
ligand_swap.py: multiple ligand copies for LiGaMD.

LiGaMD (Miao et al., JCTC 2020, 16, 5526) runs with several copies of the
ligand: one bound, the rest free in solvent, so that rebinding happens often
enough to count and the ligand concentration entering k_on is defined. Only the
bound copy is boosted.

The force-group split is fixed when the System is built, so the boosted slot is
always copy 0 (the first residue matched by timask1). When copy 0 has left the
site and another copy is bound, the two molecules swap positions and
velocities. OpenMM recomputes forces from positions, so nothing else has to be
carried across.
"""

import numpy as np
import openmm
import openmm.unit as unit


def group_ligand_copies(topology, selection):
    """
    Split the atoms matched by an MDTraj selection into ligand copies, one per
    residue, in residue order. Copy 0 is the boosted one.

    :param topology: an openmm.app.Topology
    :param selection: MDTraj selection string (timask1)
    :return: list of lists of atom indices
    """
    import mdtraj
    md_top = mdtraj.Topology.from_openmm(topology)
    indices = md_top.select(selection)
    if len(indices) == 0:
        raise ValueError(f"LiGaMD Error: No atoms found for mask '{selection}'")

    by_residue = {}
    for index in indices:
        index = int(index)
        by_residue.setdefault(md_top.atom(index).residue.index, []).append(index)
    copies = [by_residue[key] for key in sorted(by_residue)]

    sizes = [len(copy) for copy in copies]
    if len(set(sizes)) > 1:
        raise ValueError(
            f"LiGaMD Error: timask1 '{selection}' matches {len(copies)} residues "
            f"with different atom counts {sizes}. Every ligand copy must be one "
            "residue of the same molecule.")
    return copies


def select_probe_atoms(topology, copies, selection):
    """
    Atoms of each copy that the bound test measures, as positions within the
    copy (the same for every copy). `selection` is an MDTraj selection applied
    within each copy; atoms it matches outside the copies are ignored.

    :param topology: an openmm.app.Topology
    :param copies: list of lists of atom indices, as from group_ligand_copies
    :param selection: MDTraj selection string, e.g. "name N1 or name N2"
    :return: list of positions within a copy, sorted
    """
    import mdtraj
    selected = set(int(i) for i in
                   mdtraj.Topology.from_openmm(topology).select(selection))
    probes = [[k for k, index in enumerate(copy) if index in selected]
              for copy in copies]
    if not probes[0]:
        raise ValueError(
            f"LiGaMD Error: swap-ligand-atoms '{selection}' matches no atom of "
            "ligand copy 0. It is applied within each copy, so use names from "
            "the ligand residue, e.g. 'name N1 or name N2'.")
    for number, probe in enumerate(probes[1:], start=1):
        if probe != probes[0]:
            raise ValueError(
                f"LiGaMD Error: swap-ligand-atoms '{selection}' matches atoms "
                f"{probe} of ligand copy {number} but {probes[0]} of copy 0. "
                "It must pick the same atoms of every copy.")
    return probes[0]


def _box_vectors_nm(state):
    box = state.getPeriodicBoxVectors(asNumpy=True)
    return np.asarray(box.value_in_unit(unit.nanometer))


def minimum_image_distance(positions_a, positions_b, box=None):
    """
    Smallest distance between any atom of set a and any atom of set b, in the
    units of the inputs. With a box (3x3, rows are OpenMM's reduced box
    vectors), each displacement is wrapped to its minimum image the same way
    OpenMM does it, so a pair split by a periodic boundary reads as close.
    """
    a = np.asarray(positions_a, dtype=float)
    b = np.asarray(positions_b, dtype=float)
    delta = a[:, None, :] - b[None, :, :]
    if box is not None:
        box = np.asarray(box, dtype=float)
        # OpenMM's reduced form: a along x, b in the xy plane. Wrapping c, then
        # b, then a gives the minimum image for any box OpenMM accepts.
        for axis in (2, 1, 0):
            shift = np.round(delta[..., axis] / box[axis, axis])
            delta -= shift[..., None] * box[axis]
    return float(np.sqrt((delta ** 2).sum(axis=-1)).min())


class LigandCopySwapper:
    """
    Every `interval` steps, checks whether the boosted copy (copy 0) is still
    bound. If it has left the site and another copy is bound, swaps the two
    copies' positions and velocities so the boost stays on the bound ligand.

    A copy is bound when the minimum-image distance from any of its probe
    atoms to any atom of the site selection is below `cutoff`. The probe atoms
    are every atom of the copy unless `probe` picks a subset. The LiGaMD
    paper's criterion for trypsin-benzamidine is the ligand N to Asp189:CG
    distance below 3.7 A, i.e. a probe of the amidine N atoms.
    """

    def __init__(self, copies, site_indices, cutoff=0.37 * unit.nanometer,
                 interval=500, system=None, probe=None):
        """
        :param copies: list of lists of atom indices, one list per copy;
            copy 0 is the boosted one. Atom k of every copy must be the same
            atom of the molecule.
        :param site_indices: atom indices of the binding site.
        :param cutoff: binding distance, a length Quantity or a float in nm.
        :param interval: steps between checks.
        :param system: optional System, used to check that every copy has the
            same masses and non-bonded parameters atom by atom, which a swap
            requires.
        :param probe: optional positions within a copy (0-based) of the atoms
            the bound test measures, the same for every copy. Default: all
            atoms. Swaps always exchange whole copies.
        """
        if len(copies) < 2:
            raise ValueError("LigandCopySwapper needs at least two ligand "
                             f"copies, got {len(copies)}.")
        sizes = [len(copy) for copy in copies]
        if len(set(sizes)) > 1:
            raise ValueError(f"Ligand copies have different atom counts {sizes}.")
        if len(site_indices) == 0:
            raise ValueError("The swap-site selection matches no atoms.")
        ligand_atoms = set(i for copy in copies for i in copy)
        if ligand_atoms & set(int(i) for i in site_indices):
            raise ValueError("The swap-site selection overlaps the ligand copies.")
        if int(interval) < 1:
            raise ValueError(f"swap-interval must be at least 1, got {interval}.")

        if unit.is_quantity(cutoff):
            cutoff = cutoff.value_in_unit(unit.nanometer)
        self.cutoff = float(cutoff)
        self.interval = int(interval)
        self.copies = [np.asarray(copy, dtype=int) for copy in copies]
        if probe is None:
            probe = range(sizes[0])
        probe = np.asarray(sorted(set(int(k) for k in probe)), dtype=int)
        if len(probe) == 0 or probe[0] < 0 or probe[-1] >= sizes[0]:
            raise ValueError("The swap probe must pick at least one atom of a "
                             f"{sizes[0]}-atom ligand copy, got {list(probe)}.")
        self.probe = probe
        self.site_indices = np.asarray(site_indices, dtype=int)
        self.number_of_swaps = 0
        self._last_block = 0

        if system is not None:
            self._check_copies_are_identical(system)

    def _check_copies_are_identical(self, system):
        nonbonded = [force for force in system.getForces()
                     if isinstance(force, openmm.NonbondedForce)]

        def signature(index):
            values = [system.getParticleMass(index).value_in_unit(unit.dalton)]
            for force in nonbonded:
                charge, sigma, epsilon = force.getParticleParameters(index)
                values += [charge.value_in_unit(unit.elementary_charge),
                           sigma.value_in_unit(unit.nanometer),
                           epsilon.value_in_unit(unit.kilojoule_per_mole)]
            return np.array(values)

        reference = [signature(i) for i in self.copies[0]]
        for number, copy in enumerate(self.copies[1:], start=1):
            for ref, index in zip(reference, copy):
                if not np.allclose(ref, signature(index), rtol=1e-6, atol=1e-8):
                    raise ValueError(
                        f"Ligand copy {number} differs from copy 0 at atom "
                        f"{index}: the copies must be the same molecule with "
                        "the same atom order to be swapped.")

    def is_check_step(self, step):
        """
        True once per `interval` steps: the first time `step` reaches a new
        multiple of the interval. The run loop calls this after every batch,
        so a batch longer than the interval is checked once per batch.
        """
        block = int(step) // self.interval
        if block > self._last_block:
            self._last_block = block
            return True
        return False

    def site_distances(self, state, periodic):
        """Minimum-image distance (nm) from each copy's probe atoms to the site."""
        positions = np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
        box = _box_vectors_nm(state) if periodic else None
        site = positions[self.site_indices]
        return [minimum_image_distance(positions[copy[self.probe]], site, box)
                for copy in self.copies]

    def find_swap_partner(self, distances):
        """
        Copy to swap with copy 0, or None. None when copy 0 is bound or when
        no other copy is; otherwise the bound copy closest to the site.
        """
        if distances[0] < self.cutoff:
            return None
        bound = [(d, k) for k, d in enumerate(distances) if k > 0 and d < self.cutoff]
        if not bound:
            return None
        return min(bound)[1]

    def swap(self, context, partner):
        """Exchange the positions and velocities of copy 0 and `partner`."""
        state = context.getState(getPositions=True, getVelocities=True)
        positions = state.getPositions(asNumpy=True)
        velocities = state.getVelocities(asNumpy=True)
        pos = np.array(positions.value_in_unit(unit.nanometer))
        vel = np.array(velocities.value_in_unit(unit.nanometer / unit.picosecond))
        a, b = self.copies[0], self.copies[partner]
        pos[a], pos[b] = pos[b].copy(), pos[a].copy()
        vel[a], vel[b] = vel[b].copy(), vel[a].copy()
        context.setPositions(pos * unit.nanometer)
        context.setVelocities(vel * unit.nanometer / unit.picosecond)
        self.number_of_swaps += 1

    def maybe_swap(self, context, step):
        """
        Run the check if `step` is due. Returns (partner, distances) after a
        swap and None otherwise.
        """
        if not self.is_check_step(step):
            return None
        periodic = context.getSystem().usesPeriodicBoundaryConditions()
        state = context.getState(getPositions=True)
        distances = self.site_distances(state, periodic)
        partner = self.find_swap_partner(distances)
        if partner is None:
            return None
        self.swap(context, partner)
        return partner, distances
