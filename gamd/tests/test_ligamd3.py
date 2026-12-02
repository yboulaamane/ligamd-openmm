"""
LiGaMD3 (Wang & Miao, JCTC 2024, 20, 5829): three boosts.
  group 1: ligand essential non-bonded energy V_L = V_LL,nb + V_PL,nb (Eq. 5)
  group 0: the remaining non-bonded energy V_D = V_nb - V_L (Eq. 9)
  group 2: all bonded energy V_B (Eq. 11)
Thresholds in the paper: upper, upper, lower.
"""

from types import SimpleNamespace

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from gamd import config, parser
from gamd.GamdLogger import GamdLogger
from gamd.gamdSimulation import select_receptor_atoms, separate_ligamd3_interactions
from gamd.integrator_factory import (GamdIntegratorFactory, LIGAND_FORCE_NAME,
                                     is_ligamd2_boost_type, is_ligamd3_boost_type,
                                     is_ligamd_boost_type)
from gamd.ligand_swap import group_ligand_copies
from gamd.stage_integrator import BoostType
from gamd.tests.ligamd_test_systems import group_energy, reference_context
from gamd.tests.test_ligamd2 import STEPS, _lower, _upper, build_pocket_system

COPY0 = list(range(9, 13))
RECEPTOR = list(range(9))          # the three ALA residues
BONDED = (openmm.HarmonicBondForce, openmm.HarmonicAngleForce,
          openmm.PeriodicTorsionForce, openmm.CMAPTorsionForce)


def _ligamd3(boost_type="ligamd3", method=openmm.NonbondedForce.NoCutoff, receptor=None,
             sigma0p=2.0, sigma0d=6.0, sigma0b=6.0):
    system, top, pos, box = build_pocket_system(method, solvent=True)
    original = openmm.XmlSerializer.clone(system)
    separate_ligamd3_interactions(system, top, "resname LIG", receptor)
    result = GamdIntegratorFactory.get_integrator(
        boost_type, system, 300 * unit.kelvin, 1.0 * unit.femtoseconds, *STEPS.values(),
        sigma0p=sigma0p * unit.kilocalories_per_mole, sigma0d=sigma0d * unit.kilocalories_per_mole,
        sigma0b=sigma0b * unit.kilocalories_per_mole)
    return original, system, top, pos, result


def test_boost_type_predicates():
    for t in ("ligamd3", "lower-ligamd3"):
        assert is_ligamd_boost_type(t) and is_ligamd3_boost_type(t) and not is_ligamd2_boost_type(t)
    assert not is_ligamd3_boost_type("ligamd2-dual")


def test_default_receptor_skips_water_ions_and_ligand_copies():
    system, top, pos, box = build_pocket_system(solvent=True)
    copies = group_ligand_copies(top, "resname LIG")
    assert select_receptor_atoms(top, copies) == RECEPTOR
    assert select_receptor_atoms(top, copies, "resSeq 10") == [0, 1, 2]
    with pytest.raises(ValueError, match="matches no atoms outside the ligand"):
        select_receptor_atoms(top, copies, "resname LIG")
    # a single-atom residue bonded to the receptor (an MCPB heme iron) is kept
    atoms = list(top.atoms())
    top.addBond(atoms[20], atoms[0])
    assert select_receptor_atoms(top, copies) == RECEPTOR + [20]


def test_groups_and_result_layout():
    _, system, _, _, result = _ligamd3()
    assert len(result) == 7
    first, second, integrator, t1, t2, third, t3 = result
    assert (first, second, third) == (1, 0, 2)
    assert (t1, t2, t3) == (BoostType.NON_BONDED, BoostType.DIHEDRAL, BoostType.BONDED)
    assert integrator.get_group_dict() == {1: "NonBonded", 0: "Dihedral", 2: "Bonded"}
    for f in system.getForces():
        if f.getName() == LIGAND_FORCE_NAME:
            assert f.getForceGroup() == 1
        elif isinstance(f, BONDED):
            assert f.getForceGroup() == 2
        else:
            assert f.getForceGroup() == 0, f.getName()
    updates = [integrator.getComputationStep(i)[2] for i in range(integrator.getNumComputations())
               if integrator.getComputationStep(i)[1] == "v"]
    for term in ("f1*ForceScalingFactor_NonBonded", "f0*ForceScalingFactor_Dihedral",
                 "f2*ForceScalingFactor_Bonded"):
        assert f"v + fscale*{term}/m" in updates
    assert "v + fscale*f0/m" not in updates


@pytest.mark.parametrize("method", [openmm.NonbondedForce.PME,
                                    openmm.NonbondedForce.CutoffPeriodic,
                                    openmm.NonbondedForce.NoCutoff])
def test_the_three_groups_add_up_to_the_original_potential(method):
    original, system, _, pos, _ = _ligamd3(method=method)
    e0 = group_energy(reference_context(original, pos), range(32))
    c = reference_context(system, pos)
    assert sum(group_energy(c, [g]) for g in (0, 1, 2)) == pytest.approx(e0, abs=1e-6)


def _nonbonded_energy(system, pos, zero=(), keep_only=None):
    clone = openmm.XmlSerializer.clone(system)
    for i in reversed(range(clone.getNumForces())):
        if not isinstance(clone.getForce(i), openmm.NonbondedForce):
            clone.removeForce(i)
    nb = clone.getForce(0)
    for i in range(clone.getNumParticles()):
        if i in zero or (keep_only is not None and i not in keep_only):
            q, sig, eps = nb.getParticleParameters(i)
            nb.setParticleParameters(i, 0.0, sig, 0.0)
    for k in range(nb.getNumExceptions()):
        p1, p2, qq, sig, eps = nb.getExceptionParameters(k)
        if p1 in COPY0 or p2 in COPY0:
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
    return group_energy(reference_context(clone, pos), [0])


def test_group_1_is_ligand_ligand_plus_receptor_ligand_non_bonded_energy():
    original, system, _, pos, _ = _ligamd3()
    keep = set(COPY0) | set(RECEPTOR)
    expected = (_nonbonded_energy(original, pos, keep_only=keep)
                - _nonbonded_energy(original, pos, zero=set(COPY0), keep_only=keep))
    # the water and ion next to copy 0 interact with it, but not in V_L
    with_solvent = (_nonbonded_energy(original, pos)
                    - _nonbonded_energy(original, pos, zero=set(COPY0)))
    assert abs(with_solvent - expected) > 1.0
    got = group_energy(reference_context(system, pos), [1])
    assert got == pytest.approx(expected, rel=1e-6, abs=1e-6)


def test_group_2_is_all_bonded_energy():
    original, system, _, pos, _ = _ligamd3()
    clone = openmm.XmlSerializer.clone(original)
    for i in reversed(range(clone.getNumForces())):
        if not isinstance(clone.getForce(i), BONDED):
            clone.removeForce(i)
    for f in clone.getForces():
        f.setForceGroup(0)
    expected = group_energy(reference_context(clone, pos), [0])
    assert group_energy(reference_context(system, pos), [2]) == pytest.approx(expected, abs=1e-6)


def _run(result, pos, system, seed=7):
    integrator = result[2]
    integrator.setRandomNumberSeed(seed)
    context = reference_context(system, pos, integrator)
    context.setVelocitiesToTemperature(300 * unit.kelvin, seed)
    integrator.step(STEPS["nstlim"])
    return integrator, context


@pytest.mark.parametrize("boost_type, rules", [
    ("ligamd3", {"NonBonded": _upper, "Dihedral": _upper, "Bonded": _lower}),
    ("lower-ligamd3", {"NonBonded": _lower, "Dihedral": _lower, "Bonded": _lower}),
])
def test_runs_and_uses_the_paper_threshold_bounds(boost_type, rules):
    _, system, _, pos, result = _ligamd3(boost_type, method=openmm.NonbondedForce.PME, sigma0p=0.5)
    integrator, context = _run(result, pos, system)
    assert np.isfinite(context.getState(getPositions=True).getPositions(asNumpy=True)._value).all()
    g = integrator.getGlobalVariableByName
    for group, rule in rules.items():
        v = {k: g(f"{k}_{group}") for k in ("Vmax", "Vmin", "Vavg", "sigmaV", "sigma0",
                                            "k0", "threshold_energy", "BoostPotential")}
        assert all(np.isfinite(x) for x in v.values()), group
        k0, E = rule(v)
        assert v["k0"] == pytest.approx(k0, rel=1e-6), group
        assert v["threshold_energy"] == pytest.approx(E, rel=1e-6), group


def test_gamd_log_gets_four_more_columns_for_the_third_boost(tmp_path):
    _, system, _, pos, result = _ligamd3(method=openmm.NonbondedForce.PME)
    integrator, context = _run(result, pos, system)
    first, second, _, t1, t2, third, t3 = result
    log = tmp_path / "gamd.log"
    logger = GamdLogger(str(log), "w", integrator, SimpleNamespace(context=context),
                        t1, first, t2, second, t3, third)
    logger.write_header()
    logger.mark_energies()
    logger.write_to_gamd_log(300)
    logger.close()
    lines = log.read_text().splitlines()
    header = lines[2].lstrip("# ").split(",")
    assert len(header) == 14
    assert header[10:] == ["Unboosted-Bonded-Energy", "Bonded-Force-Weight", "Bonded-Boost-Energy",
                           "Bonded-Effective-Harmonic-Constant"]
    row = lines[3].split()
    assert len(row) == 14
    assert float(row[12]) == pytest.approx(integrator.getGlobalVariableByName("BoostPotential_Bonded") / 4.184)
    assert float(row[10]) == pytest.approx(group_energy(context, [2]) / 4.184, rel=1e-6)


def test_tertiary_sigma0_and_receptor_parse_and_round_trip(tmp_path):
    defaults = config.IntegratorConfig()
    assert defaults.sigma0.tertiary == 6.0 * unit.kilocalories_per_mole
    assert defaults.receptor is None
    xml = tmp_path / "l3.xml"
    xml.write_text("""<?xml version="1.0" ?>
<gamd>
    <integrator>
        <boost-type>ligamd3</boost-type>
        <timask1>resname LIG</timask1>
        <receptor>protein or resname HEM</receptor>
        <sigma0><primary>2.0</primary><secondary>6.0</secondary><tertiary>5.0</tertiary></sigma0>
    </integrator>
</gamd>
""")
    parsed = parser.ParserFactory().parse_file(str(xml), "xml")
    assert parsed.integrator.sigma0.tertiary == 5.0 * unit.kilocalories_per_mole
    assert parsed.integrator.receptor == "protein or resname HEM"
    out = tmp_path / "rt.xml"
    parsed.serialize(str(out))
    again = parser.ParserFactory().parse_file(str(out), "xml")
    assert again.integrator.sigma0.tertiary == 5.0 * unit.kilocalories_per_mole
    assert again.integrator.receptor == "protein or resname HEM"
