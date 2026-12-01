"""
The LiGaMD dual boost (Miao et al., JCTC 2020, 16, 5526) puts its second
boost on "the total system potential energy other than the non-bonded
potential energy of the bound ligand", which is force group 0 here. The
"-dihedral" aliases keep the older torsion-only second boost (group 2).
"""

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from gamd.gamdSimulation import separate_ligand_interactions
from gamd.integrator_factory import (GamdIntegratorFactory, LIGAND_FORCE_NAME,
                                     is_ligamd_boost_type)
from gamd.tests.ligamd_test_systems import (build_ligand_system, group_energy,
                                            reference_context)

FAITHFUL_DUAL = ["ligamd-dual", "lower-dual-ligand", "upper-ligamd-dual", "upper-dual-ligand"]
DIHEDRAL_DUAL = ["ligamd-dual-dihedral", "upper-ligamd-dual-dihedral"]
SINGLE = ["ligamd", "lower-ligand", "upper-ligamd", "upper-ligand"]
ALL_LIGAMD = FAITHFUL_DUAL + DIHEDRAL_DUAL + SINGLE
NON_LIGAMD = ["gamd-cmd-base", "lower-total", "upper-total", "lower-dihedral", "upper-dihedral",
              "lower-dual", "upper-dual", "lower-nonbonded", "upper-nonbonded",
              "lower-dual-nonbonded-dihedral", "upper-dual-nonbonded-dihedral"]

STEPS = dict(ntcmdprep=20, ntcmd=100, ntebprep=20, nteb=100, nstlim=300, ntave=20)


def _build(boost_type, n_copies=1):
    system, topology, positions = build_ligand_system(n_copies)
    if is_ligamd_boost_type(boost_type):
        system = separate_ligand_interactions(system, topology, "resname LIG")
    result = GamdIntegratorFactory.get_integrator(
        boost_type, system, 300 * unit.kelvin, 1.0 * unit.femtoseconds,
        STEPS["ntcmdprep"], STEPS["ntcmd"], STEPS["ntebprep"], STEPS["nteb"],
        STEPS["nstlim"], STEPS["ntave"])
    return system, positions, result


def _groups_by_class(system):
    groups = {}
    for force in system.getForces():
        key = force.getName() if force.getName().startswith(LIGAND_FORCE_NAME) \
            else force.__class__.__name__
        groups[key] = force.getForceGroup()
    return groups


def _update_expressions(integrator):
    return [integrator.getComputationStep(i)[2]
            for i in range(integrator.getNumComputations())
            if integrator.getComputationStep(i)[1] == "v"]


@pytest.mark.parametrize("boost_type", ALL_LIGAMD)
def test_every_ligamd_alias_triggers_the_force_split(boost_type):
    # gamdSimulation.py uses this test to decide whether to split the ligand
    # forces; a missed alias would silently run plain GaMD.
    assert is_ligamd_boost_type(boost_type)


@pytest.mark.parametrize("boost_type", NON_LIGAMD)
def test_non_ligamd_types_do_not_trigger_the_force_split(boost_type):
    assert not is_ligamd_boost_type(boost_type)


def test_gamd_simulation_gates_the_split_on_the_shared_test():
    import inspect
    from gamd import gamdSimulation
    source = inspect.getsource(gamdSimulation.GamdSimulationFactory.createGamdSimulation)
    assert "is_ligamd_boost_type(boost_type)" in source


@pytest.mark.parametrize("boost_type", FAITHFUL_DUAL)
def test_faithful_dual_boosts_group_0(boost_type):
    system, _, result = _build(boost_type)
    first_group, second_group, integrator = result[:3]
    assert (first_group, second_group) == (1, 0)
    assert integrator.get_group_dict() == {1: "NonBonded", 0: "Dihedral"}

    groups = _groups_by_class(system)
    assert groups[LIGAND_FORCE_NAME] == 1
    assert groups["PeriodicTorsionForce"] == 0
    assert all(g in (0, 1) for g in groups.values())

    updates = _update_expressions(integrator)
    assert "v + fscale*f0*ForceScalingFactor_Dihedral/m" in updates
    assert "v + fscale*f1*ForceScalingFactor_NonBonded/m" in updates
    assert "v + fscale*f0/m" not in updates  # group 0 is not left unboosted
    assert not any("f2" in expression for expression in updates)


@pytest.mark.parametrize("boost_type", DIHEDRAL_DUAL)
def test_dihedral_aliases_keep_the_torsion_only_second_boost(boost_type):
    system, _, result = _build(boost_type)
    first_group, second_group, integrator = result[:3]
    assert (first_group, second_group) == (1, 2)
    assert integrator.get_group_dict() == {1: "NonBonded", 2: "Dihedral"}

    groups = _groups_by_class(system)
    assert groups[LIGAND_FORCE_NAME] == 1
    assert groups["PeriodicTorsionForce"] == 2

    updates = _update_expressions(integrator)
    assert "v + fscale*f2*ForceScalingFactor_Dihedral/m" in updates
    assert "v + fscale*f0/m" in updates


@pytest.mark.parametrize("boost_type", SINGLE)
def test_single_ligand_boost_leaves_group_0_unboosted(boost_type):
    system, _, result = _build(boost_type)
    assert result[0] == 1
    groups = _groups_by_class(system)
    assert groups[LIGAND_FORCE_NAME] == 1
    assert groups["PeriodicTorsionForce"] == 0
    updates = _update_expressions(result[2])
    assert "v + fscale*f0/m" in updates


def test_stray_force_groups_are_folded_into_group_0():
    # A System deserialized from an earlier run can carry torsions in group 2.
    # With group 0 boosted and group 2 not in the integrator, they would drop
    # out of the dynamics entirely.
    system, topology, _ = build_ligand_system(1)
    for force in system.getForces():
        if isinstance(force, openmm.PeriodicTorsionForce):
            force.setForceGroup(2)
    system = separate_ligand_interactions(system, topology, "resname LIG")
    GamdIntegratorFactory.get_integrator(
        "ligamd-dual", system, 300 * unit.kelvin, 1.0 * unit.femtoseconds,
        *STEPS.values())
    assert _groups_by_class(system)["PeriodicTorsionForce"] == 0


def test_ligamd_without_split_is_rejected():
    system, _, _ = build_ligand_system(1)
    with pytest.raises(ValueError, match="separate_ligand_interactions"):
        GamdIntegratorFactory.get_integrator(
            "ligamd-dual", system, 300 * unit.kelvin, 1.0 * unit.femtoseconds,
            *STEPS.values())


@pytest.mark.parametrize("boost_type", NON_LIGAMD)
def test_non_ligamd_boost_types_still_construct(boost_type):
    _, positions, result = _build(boost_type)
    integrator = result[2]
    assert isinstance(integrator, openmm.CustomIntegrator)
    assert len(result) == 5


def test_group_0_is_the_remaining_potential_energy():
    system, topology, positions = build_ligand_system(3)
    reference = reference_context(openmm.XmlSerializer.clone(system), positions)
    total = group_energy(reference, range(32))

    system = separate_ligand_interactions(system, topology, "resname LIG")
    GamdIntegratorFactory.get_integrator("ligamd-dual", system, 300 * unit.kelvin,
                                         1.0 * unit.femtoseconds, *STEPS.values())
    context = reference_context(system, positions)
    e_ligand = group_energy(context, [1])
    e_rest = group_energy(context, [0])
    assert e_rest + e_ligand == pytest.approx(total, abs=1e-6)
    assert group_energy(context, range(32)) == pytest.approx(total, abs=1e-6)


@pytest.mark.parametrize("boost_type", FAITHFUL_DUAL + DIHEDRAL_DUAL)
def test_dual_ligamd_runs_through_every_stage(boost_type):
    system, positions, result = _build(boost_type, n_copies=2)
    integrator = result[2]
    integrator.setRandomNumberSeed(3)
    context = reference_context(system, positions, integrator)
    context.setVelocitiesToTemperature(300 * unit.kelvin, 3)
    integrator.step(STEPS["nstlim"])

    state = context.getState(getPositions=True)
    assert np.isfinite(state.getPositions(asNumpy=True)._value).all()
    for name in ("ForceScalingFactor_NonBonded", "ForceScalingFactor_Dihedral",
                 "BoostPotential_NonBonded", "BoostPotential_Dihedral"):
        assert np.isfinite(integrator.getGlobalVariableByName(name)), name
    assert 0.0 < integrator.getGlobalVariableByName("ForceScalingFactor_Dihedral") <= 1.0
