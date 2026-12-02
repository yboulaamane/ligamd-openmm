"""
Multi-copy LiGaMD: only the bound copy (copy 0) is boosted, and the swapper
exchanges copy 0 with another copy when that one is bound instead.
"""

import os
import warnings

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from gamd import config, parser
from gamd.gamdSimulation import create_ligand_swapper, separate_ligand_interactions
from gamd.integrator_factory import LIGAND_FORCE_NAME
from gamd.ligand_swap import (LigandCopySwapper, group_ligand_copies,
                              minimum_image_distance, select_probe_atoms)
from gamd.tests.ligamd_test_systems import (BOX_NM, build_ligand_system,
                                            group_energy, reference_context)

SITE = "resSeq 189 and name CG"


# --- grouping and the boosted interaction group ----------------------------

def test_copies_are_grouped_by_residue():
    _, topology, _ = build_ligand_system(3)
    copies = group_ligand_copies(topology, "resname LIG")
    assert copies == [[4, 5, 6], [7, 8, 9], [10, 11, 12]]


def test_copies_with_different_atom_counts_are_rejected():
    _, topology, _ = build_ligand_system(2, ligand_sizes=[3, 2])
    with pytest.raises(ValueError, match="different atom counts"):
        group_ligand_copies(topology, "resname LIG")


def test_empty_selection_is_rejected():
    _, topology, _ = build_ligand_system(1)
    with pytest.raises(ValueError, match="No atoms found"):
        group_ligand_copies(topology, "resname XYZ")


def _ligand_forces(system):
    return [f for f in system.getForces() if f.getName().startswith(LIGAND_FORCE_NAME)]


def test_only_copy_0_is_in_the_boosted_interaction_group():
    system, topology, _ = build_ligand_system(3)
    system = separate_ligand_interactions(system, topology, "resname LIG")
    forces = _ligand_forces(system)
    assert sorted(f.getForceGroup() for f in forces) == [0, 1]
    for force in forces:
        assert force.getNumInteractionGroups() == 1
        set1, set2 = force.getInteractionGroupParameters(0)
        assert sorted(set1) == [4, 5, 6]
        assert sorted(set2) == list(range(system.getNumParticles()))


def test_no_copy_is_zeroed_in_the_main_force():
    # The main NonbondedForce is left untouched for every copy (the +E_L/-E_L
    # pair keeps the unboosted potential exact under PME), so the free copies
    # interact through it, in group 0, like any other molecule.
    original, topology, _ = build_ligand_system(3)
    system = separate_ligand_interactions(openmm.XmlSerializer.clone(original),
                                          topology, "resname LIG")
    main = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    original_main = [f for f in original.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    for index in range(system.getNumParticles()):
        assert main.getParticleParameters(index) == original_main.getParticleParameters(index)


def test_boosted_energy_is_the_interaction_energy_of_copy_0_only():
    original, topology, positions = build_ligand_system(
        3, nonbonded_method=openmm.NonbondedForce.NoCutoff)
    # Copy 0 sits next to copy 1 so the copy-copy term is not negligible.
    positions[7:10] = positions[4:7] + [0.0, 0.0, 0.4]

    system = separate_ligand_interactions(openmm.XmlSerializer.clone(original),
                                          topology, "resname LIG")
    for force in system.getForces():
        if not force.getName().startswith(LIGAND_FORCE_NAME):
            force.setForceGroup(2)
    e_boosted = group_energy(reference_context(system, positions), [1])

    # Expected: the nonbonded energy lost by switching copy 0 off. The 3-atom
    # ligand has only 1-2 and 1-3 pairs, so there is no intramolecular term.
    def nonbonded_energy(zero_copy_0):
        clone = openmm.XmlSerializer.clone(original)
        for i in reversed(range(clone.getNumForces())):
            if not isinstance(clone.getForce(i), openmm.NonbondedForce):
                clone.removeForce(i)
        if zero_copy_0:
            nb = clone.getForce(0)
            for index in (4, 5, 6):
                nb.setParticleParameters(index, 0.0, 1.0, 0.0)
        return group_energy(reference_context(clone, positions), [0])

    expected = nonbonded_energy(False) - nonbonded_energy(True)
    assert abs(expected) > 1.0
    assert e_boosted == pytest.approx(expected, rel=1e-6)


@pytest.mark.parametrize("method", [openmm.NonbondedForce.PME,
                                    openmm.NonbondedForce.CutoffPeriodic,
                                    openmm.NonbondedForce.NoCutoff])
def test_multi_copy_split_leaves_total_energy_unchanged(method):
    original, topology, positions = build_ligand_system(3, nonbonded_method=method)
    total = group_energy(reference_context(openmm.XmlSerializer.clone(original), positions), range(32))
    system = separate_ligand_interactions(original, topology, "resname LIG")
    assert group_energy(reference_context(system, positions), range(32)) == pytest.approx(total, abs=1e-6)


# --- the swapper ------------------------------------------------------------

def _swap_setup(n_copies=3, cutoff=0.37, interval=1):
    system, topology, positions = build_ligand_system(n_copies)
    copies = group_ligand_copies(topology, "resname LIG")
    site = [2]  # CG of residue 189
    swapper = LigandCopySwapper(copies, site, cutoff=cutoff * unit.nanometer,
                                interval=interval, system=system)
    return system, positions, copies, site, swapper


def _place(positions, copy, site_position, offset):
    """Put a copy so its nearest atom is `offset` (nm, 3-vector) from the site."""
    shift = site_position + np.asarray(offset) - positions[copy[0]]
    positions[copy] += shift


def _context_with_velocities(system, positions):
    context = reference_context(system, positions)
    velocities = np.arange(3 * system.getNumParticles(), dtype=float).reshape(-1, 3) * 0.01
    context.setVelocities(velocities * unit.nanometer / unit.picosecond)
    return context, velocities


def _state(context):
    state = context.getState(getPositions=True, getVelocities=True)
    return (np.asarray(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)),
            np.asarray(state.getVelocities(asNumpy=True).value_in_unit(unit.nanometer / unit.picosecond)))


def test_bound_copy_0_is_not_swapped():
    system, positions, copies, site, swapper = _swap_setup()
    _place(positions, copies[0], positions[site[0]], [0.0, 0.3, 0.0])
    _place(positions, copies[1], positions[site[0]], [0.0, -0.3, 0.0])
    context, _ = _context_with_velocities(system, positions)
    before = _state(context)
    assert swapper.maybe_swap(context, 1) is None
    after = _state(context)
    np.testing.assert_array_equal(before[0], after[0])
    assert swapper.number_of_swaps == 0


def test_unbound_copy_0_is_swapped_with_the_bound_copy():
    system, positions, copies, site, swapper = _swap_setup()
    _place(positions, copies[2], positions[site[0]], [0.0, 0.3, 0.0])
    context, velocities = _context_with_velocities(system, positions)
    pos_before, vel_before = _state(context)

    partner, distances = swapper.maybe_swap(context, 1)
    assert partner == 2
    assert distances[2] == pytest.approx(0.3, abs=1e-6)
    assert distances[0] > 0.37

    pos_after, vel_after = _state(context)
    np.testing.assert_allclose(pos_after[copies[0]], pos_before[copies[2]], atol=1e-9)
    np.testing.assert_allclose(pos_after[copies[2]], pos_before[copies[0]], atol=1e-9)
    np.testing.assert_allclose(pos_after[copies[1]], pos_before[copies[1]], atol=1e-9)
    # velocities travel with the molecules
    np.testing.assert_allclose(vel_after[copies[0]], vel_before[copies[2]], atol=1e-9)
    np.testing.assert_allclose(vel_after[copies[2]], vel_before[copies[0]], atol=1e-9)
    np.testing.assert_allclose(vel_after[copies[1]], vel_before[copies[1]], atol=1e-9)
    assert swapper.number_of_swaps == 1

    # copy 0 is now the bound one, so the next check leaves it alone
    assert swapper.maybe_swap(context, 2) is None


def test_closest_bound_copy_is_chosen():
    system, positions, copies, site, swapper = _swap_setup()
    _place(positions, copies[1], positions[site[0]], [0.0, 0.33, 0.0])
    _place(positions, copies[2], positions[site[0]], [0.0, -0.25, 0.0])
    context, _ = _context_with_velocities(system, positions)
    partner, _ = swapper.maybe_swap(context, 1)
    assert partner == 2


def test_nothing_bound_means_no_swap():
    system, positions, copies, site, swapper = _swap_setup()
    context, _ = _context_with_velocities(system, positions)
    distances = swapper.site_distances(context.getState(getPositions=True), True)
    assert min(distances) > 0.37
    before = _state(context)
    assert swapper.maybe_swap(context, 1) is None
    np.testing.assert_array_equal(before[0], _state(context)[0])


def test_binding_uses_the_minimum_image_across_the_box_boundary():
    system, positions, copies, site, swapper = _swap_setup()
    # Site atom just inside x = 0, copy 2 just inside x = BOX: 0.2 nm apart
    # through the boundary, ~2.8 nm apart in raw coordinates.
    positions[site[0]] = [0.05, 1.5, 1.5]
    positions[copies[2]] = positions[copies[2]] - positions[copies[2][0]] + [BOX_NM - 0.15, 1.5, 1.5]
    positions[copies[2], 0] = BOX_NM - 0.15 - np.arange(len(copies[2])) * 0.1
    context, _ = _context_with_velocities(system, positions)
    distances = swapper.site_distances(context.getState(getPositions=True), True)
    assert distances[2] == pytest.approx(0.2, abs=1e-6)
    partner, _ = swapper.maybe_swap(context, 1)
    assert partner == 2


def test_minimum_image_distance_in_a_triclinic_box():
    box = np.array([[3.0, 0.0, 0.0], [1.0, 3.0, 0.0], [-1.0, 1.0, 3.0]])
    a = np.array([[0.1, 0.1, 0.1]])
    b = a + box[2] + box[1] - box[0] + [0.0, 0.0, 0.25]
    assert minimum_image_distance(a, b, box) == pytest.approx(0.25, abs=1e-9)
    assert minimum_image_distance(a, b) > 3.0


def test_interval_gate():
    *_, swapper = _swap_setup(interval=500)
    assert not swapper.is_check_step(250)
    assert swapper.is_check_step(500)
    assert not swapper.is_check_step(500)
    assert not swapper.is_check_step(999)
    assert swapper.is_check_step(1000)
    # batches longer than the interval: checked once per batch
    assert swapper.is_check_step(5000)
    assert swapper.is_check_step(10000)


def test_no_swap_between_intervals():
    system, positions, copies, site, swapper = _swap_setup(interval=500)
    _place(positions, copies[1], positions[site[0]], [0.0, 0.3, 0.0])
    context, _ = _context_with_velocities(system, positions)
    assert swapper.maybe_swap(context, 100) is None
    assert swapper.number_of_swaps == 0
    assert swapper.maybe_swap(context, 500) is not None


def test_single_copy_is_rejected():
    with pytest.raises(ValueError, match="at least two"):
        LigandCopySwapper([[4, 5, 6]], [2])


def test_swapper_rejects_copies_that_are_not_the_same_molecule():
    system, topology, _ = build_ligand_system(2)
    nb = [f for f in system.getForces() if isinstance(f, openmm.NonbondedForce)][0]
    nb.setParticleParameters(8, 0.5, 0.32, 0.4)
    copies = group_ligand_copies(topology, "resname LIG")
    with pytest.raises(ValueError, match="differs from copy 0"):
        LigandCopySwapper(copies, [2], system=system)


def test_swapper_rejects_a_site_overlapping_the_ligand():
    with pytest.raises(ValueError, match="overlaps"):
        LigandCopySwapper([[4, 5, 6], [7, 8, 9]], [2, 5])


# --- swap-ligand-atoms: which ligand atoms the bound test measures ----------
# The test ligand is N1-C1-C2 laid out along x, 0.14 nm apart (atom k at
# N1 + [0.14 k, 0.03 k, 0]).

def _place_grazing(positions, copy, site_position):
    """C1 and C2 within 0.37 nm of the site, N1 at 0.41 nm: bound by any atom, not by N1."""
    positions[copy] += site_position + np.array([-0.28, 0.30, 0.0]) - positions[copy[0]]


def test_select_probe_atoms_picks_positions_within_each_copy():
    _, topology, _ = build_ligand_system(3)
    copies = group_ligand_copies(topology, "resname LIG")
    assert select_probe_atoms(topology, copies, "name N1") == [0]
    assert select_probe_atoms(topology, copies, "name N1 or name C2") == [0, 2]
    # atoms matched outside the copies (the protein's CG) are ignored
    assert select_probe_atoms(topology, copies, "name N1 or name CG") == [0]


def test_select_probe_atoms_rejects_a_selection_missing_copy_0():
    _, topology, _ = build_ligand_system(2)
    copies = group_ligand_copies(topology, "resname LIG")
    with pytest.raises(ValueError, match="matches no atom of ligand copy 0"):
        select_probe_atoms(topology, copies, "name CG")


def test_select_probe_atoms_rejects_different_atoms_per_copy():
    _, topology, _ = build_ligand_system(2)
    copies = group_ligand_copies(topology, "resname LIG")
    # residue 300 is copy 0 and residue 301 is copy 1: pick N1 in one, C1 in the other
    with pytest.raises(ValueError, match="same atoms of every copy"):
        select_probe_atoms(topology, copies,
                           "(resSeq 300 and name N1) or (resSeq 301 and name C1)")


def test_probe_must_pick_atoms_of_the_copy():
    with pytest.raises(ValueError, match="at least one atom"):
        LigandCopySwapper([[4, 5, 6], [7, 8, 9]], [2], probe=[])
    with pytest.raises(ValueError, match="at least one atom"):
        LigandCopySwapper([[4, 5, 6], [7, 8, 9]], [2], probe=[3])


def test_grazing_copy_is_bound_by_any_atom_but_not_by_n1():
    system, topology, positions = build_ligand_system(3)
    copies = group_ligand_copies(topology, "resname LIG")
    site = [2]
    _place_grazing(positions, copies[1], positions[site[0]])

    any_atom = LigandCopySwapper(copies, site, interval=1, system=system)
    n1_only = LigandCopySwapper(copies, site, interval=1, system=system,
                                probe=select_probe_atoms(topology, copies, "name N1"))
    state = reference_context(system, positions).getState(getPositions=True)
    assert any_atom.site_distances(state, True)[1] < 0.37
    assert n1_only.site_distances(state, True)[1] == pytest.approx(np.hypot(0.28, 0.30), abs=1e-6)

    context, _ = _context_with_velocities(system, positions)
    before = _state(context)
    assert n1_only.maybe_swap(context, 1) is None
    np.testing.assert_array_equal(before[0], _state(context)[0])
    assert any_atom.maybe_swap(context, 1)[0] == 1


def test_probe_decides_whether_copy_0_is_bound_and_swaps_whole_copies():
    # Copy 0 grazes the site (bound by any atom, not by N1); copy 2 has N1 at
    # 0.3 nm. The default keeps copy 0; the N1 probe swaps copy 2 in.
    system, topology, positions = build_ligand_system(3)
    copies = group_ligand_copies(topology, "resname LIG")
    site = [2]
    _place_grazing(positions, copies[0], positions[site[0]])
    _place(positions, copies[2], positions[site[0]], [0.0, -0.3, 0.0])

    context, _ = _context_with_velocities(system, positions)
    any_atom = LigandCopySwapper(copies, site, interval=1, system=system)
    assert any_atom.maybe_swap(context, 1) is None

    n1_only = LigandCopySwapper(copies, site, interval=1, system=system,
                                probe=select_probe_atoms(topology, copies, "name N1"))
    pos_before, vel_before = _state(context)
    partner, distances = n1_only.maybe_swap(context, 1)
    assert partner == 2
    assert distances[0] == pytest.approx(np.hypot(0.28, 0.30), abs=1e-6)
    assert distances[2] == pytest.approx(0.3, abs=1e-6)
    pos_after, vel_after = _state(context)
    # every atom moves, not only the probe atoms
    np.testing.assert_allclose(pos_after[copies[0]], pos_before[copies[2]], atol=1e-9)
    np.testing.assert_allclose(pos_after[copies[2]], pos_before[copies[0]], atol=1e-9)
    np.testing.assert_allclose(vel_after[copies[0]], vel_before[copies[2]], atol=1e-9)
    np.testing.assert_allclose(vel_after[copies[2]], vel_before[copies[0]], atol=1e-9)


# --- wiring: factory helper, config and runner ------------------------------

def test_create_ligand_swapper_cases():
    system, topology, _ = build_ligand_system(1)
    assert create_ligand_swapper(system, topology, "resname LIG", SITE) is None
    assert create_ligand_swapper(system, topology, "resname LIG", None) is None

    system, topology, _ = build_ligand_system(3)
    with pytest.warns(UserWarning, match="no <swap-site>"):
        assert create_ligand_swapper(system, topology, "resname LIG", None) is None

    swapper = create_ligand_swapper(system, topology, "resname LIG", SITE,
                                    0.4 * unit.nanometer, 250)
    assert len(swapper.copies) == 3
    assert list(swapper.site_indices) == [2]
    assert swapper.cutoff == pytest.approx(0.4)
    assert swapper.interval == 250
    assert list(swapper.probe) == [0, 1, 2]

    swapper = create_ligand_swapper(system, topology, "resname LIG", SITE,
                                    swap_ligand_atoms="name N1")
    assert list(swapper.probe) == [0]


def test_single_copy_run_does_not_warn():
    system, topology, _ = build_ligand_system(1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        create_ligand_swapper(system, topology, "resname LIG", None)
    assert not [w for w in caught if "LiGaMD" in str(w.message)]


def test_swap_tags_default_and_parse(tmp_path):
    defaults = config.IntegratorConfig()
    assert defaults.swap_site is None
    assert defaults.swap_cutoff == 0.37 * unit.nanometer
    assert defaults.swap_interval == 500
    assert defaults.swap_ligand_atoms is None

    xml = tmp_path / "swap.xml"
    xml.write_text(f"""<?xml version="1.0" ?>
<gamd>
    <integrator>
        <boost-type>ligamd-dual</boost-type>
        <timask1>resname LIG</timask1>
        <swap-site>{SITE}</swap-site>
        <swap-cutoff>0.4</swap-cutoff>
        <swap-interval>1000</swap-interval>
        <swap-ligand-atoms>name N1</swap-ligand-atoms>
    </integrator>
</gamd>
""")
    parsed = parser.ParserFactory().parse_file(str(xml), "xml")
    assert parsed.integrator.swap_site == SITE
    assert parsed.integrator.swap_cutoff == 0.4 * unit.nanometer
    assert parsed.integrator.swap_interval == 1000
    assert parsed.integrator.swap_ligand_atoms == "name N1"

    out = tmp_path / "round-trip.xml"
    parsed.serialize(str(out))
    reparsed = parser.ParserFactory().parse_file(str(out), "xml")
    assert reparsed.integrator.swap_site == SITE
    assert reparsed.integrator.swap_cutoff == 0.4 * unit.nanometer
    assert reparsed.integrator.swap_interval == 1000
    assert reparsed.integrator.swap_ligand_atoms == "name N1"


def test_runner_swaps_and_logs(tmp_path):
    from types import SimpleNamespace
    from gamd.runners import Runner

    system, positions, copies, site, swapper = _swap_setup(interval=10)
    _place(positions, copies[1], positions[site[0]], [0.0, 0.3, 0.0])
    context, _ = _context_with_velocities(system, positions)

    runner = Runner.__new__(Runner)
    runner.gamd_simulation = SimpleNamespace(ligand_swapper=swapper)
    runner.config = SimpleNamespace(outputs=SimpleNamespace(directory=str(tmp_path)))
    simulation = SimpleNamespace(context=context)

    assert runner.check_ligand_swap(simulation, 5) is None
    assert runner.check_ligand_swap(simulation, 10) is not None
    lines = (tmp_path / "ligand-swaps.log").read_text().splitlines()
    assert lines[0].startswith("# step,swapped_copy")
    assert lines[1].startswith("10,1,")

    runner.gamd_simulation = SimpleNamespace(ligand_swapper=None)
    assert runner.check_ligand_swap(simulation, 20) is None
