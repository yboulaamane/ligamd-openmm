"""
GaMD is invariant to a constant shift of a boosted group's energy: Vmax, Vmin,
Vavg and E all shift together, so sigmaV, k0, k and the boost are unchanged.
A former guard switched a boost off unless sigmaV exceeded 0.1% of |V|, so a
group with a large |V| (solvent non-bonded energy, ~1e6 kJ/mol) was never
boosted. This checks that a -1e6 kJ/mol offset leaves the boost unchanged.
"""

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from gamd.langevin.ligand_boost_integrators import (
    LowerBoundDualLigandIntegrator, UpperBoundDualLigandIntegrator)


def _system(offset):
    system = openmm.System()
    for _ in range(3):
        system.addParticle(39.9)
    bonds = openmm.HarmonicBondForce()
    bonds.addBond(0, 1, 0.3, 1000.0)
    bonds.addBond(1, 2, 0.3, 1000.0)
    bonds.setForceGroup(1)
    system.addForce(bonds)
    well = openmm.CustomExternalForce(f"{offset / 3.0} + 500*(x^2 + y^2 + z^2)")
    for i in range(3):
        well.addParticle(i, [])
    well.setForceGroup(2)
    system.addForce(well)
    positions = [openmm.Vec3(0, 0, 0), openmm.Vec3(0.32, 0, 0), openmm.Vec3(0.6, 0.05, 0)]
    return system, positions


def _run(integrator_class, offset):
    system, positions = _system(offset)
    integrator = integrator_class(dt=1.0 * unit.femtoseconds, ntcmdprep=100, ntcmd=400,
                                  ntebprep=100, nteb=400, nstlim=1200, ntave=100,
                                  sigma0p=1.0 * unit.kilocalories_per_mole,
                                  sigma0d=1.0 * unit.kilocalories_per_mole,
                                  system_group=2)
    integrator.setRandomNumberSeed(1)
    context = openmm.Context(system, integrator, openmm.Platform.getPlatformByName("Reference"))
    context.setPositions(positions)
    context.setVelocitiesToTemperature(300 * unit.kelvin, 1)
    integrator.step(1200)
    g = integrator.getGlobalVariableByName
    return {k: g(f"{k}_Dihedral") for k in ("sigmaV", "k0", "k", "BoostPotential")}


@pytest.mark.parametrize("integrator_class",
                         [LowerBoundDualLigandIntegrator, UpperBoundDualLigandIntegrator])
def test_large_constant_energy_offset_does_not_switch_the_boost_off(integrator_class):
    reference = _run(integrator_class, 0.0)
    shifted = _run(integrator_class, -1.0e6)
    assert reference["k0"] > 0.0
    assert reference["sigmaV"] < 1.0e3  # far below 0.1% of the shifted |V|
    for name in ("sigmaV", "k0", "k", "BoostPotential"):
        assert shifted[name] == pytest.approx(reference[name], rel=1e-4, abs=1e-6), name
