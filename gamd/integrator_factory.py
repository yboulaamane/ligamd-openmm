"""
integrator_factory.py: Implements the GaMD integration method.

Portions copyright (c) 2021 University of Kansas
Authors: Matthew Copeland, Yinglong Miao
Contributors: Lane Votapka
"""

import openmm.unit as unit

from gamd.langevin.dihedral_boost_integrators import LowerBoundIntegrator as DihedralBoostLowerBoundIntegrator
from gamd.langevin.dihedral_boost_integrators import UpperBoundIntegrator as DihedralBoostUpperBoundIntegrator
from gamd.langevin.dual_boost_integrators import LowerBoundIntegrator as DualBoostLowerBoundIntegrator
from gamd.langevin.dual_boost_integrators import UpperBoundIntegrator as DualBoostUpperBoundIntegrator
from gamd.langevin.dual_non_bonded_dihedral_boost_integrators import \
    LowerBoundIntegrator as DualNonBondedDihedralLowerIntegrator
from gamd.langevin.dual_non_bonded_dihedral_boost_integrators import \
    UpperBoundIntegrator as DualNonBondedDihedralUpperIntegrator
from gamd.langevin.non_bonded_boost_integrators import LowerBoundIntegrator as NonBondedLowerBoundIntegrator
from gamd.langevin.non_bonded_boost_integrators import UpperBoundIntegrator as NonBondedUpperBoundIntegrator
from gamd.langevin.total_boost_integrators import LowerBoundIntegrator as TotalBoostLowerBoundIntegrator
from gamd.langevin.total_boost_integrators import UpperBoundIntegrator as TotalBoostUpperBoundIntegrator

# --- NEW LiGaMD IMPORTS ---
from gamd.langevin.ligand_boost_integrators import (
    LowerBoundLigandIntegrator, LowerBoundDualLigandIntegrator, MixedBoundDualLigandIntegrator,
    PaperBoundTripleLigandIntegrator, LowerBoundTripleLigandIntegrator,
    UpperBoundLigandIntegrator, UpperBoundDualLigandIntegrator)
# --------------------------

from gamd.stage_integrator import BoostType


def print_force_group_information(system):
    for force in system.getForces():
        print("Force:  ", force)
        print("Force Group:  ", force.getForceGroup())


def set_all_forces_to_group(system, group):
    for force in system.getForces():
        force.setForceGroup(group)


def set_dihedral_group(system):
    return set_single_group(2, ['PeriodicTorsionForce', 'CMAPTorsionForce'], system)


def set_non_bonded_group(system):
    return set_single_group(1, ['NonbondedForce','CustomNonbondedForce'], system)


def set_single_group(group, name_list, system):
    for force in system.getForces():
        if force.__class__.__name__ in name_list:
            force.setForceGroup(group)
    return group


def create_gamd_cmd_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave):
    group = set_dihedral_group(system)
    integrator = DihedralBoostLowerBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd,
                                                   ntebprep=ntebprep, nteb=nteb, nstlim=nstlim,
                                                   ntave=ntave, temperature=temperature,
                                                   sigma0=0.0 * unit.kilocalories_per_mole)
    result = ["", group, integrator]
    return result


def create_lower_total_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                        sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = TotalBoostLowerBoundIntegrator(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd,
                                                ntebprep=ntebprep, nteb=nteb, nstlim=nstlim,
                                                ntave=ntave, sigma0=sigma0, temperature=temperature)
    result = ["", group, integrator]
    return result


def create_upper_total_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                        sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = TotalBoostUpperBoundIntegrator(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd,
                                                ntebprep=ntebprep, nteb=nteb, nstlim=nstlim,
                                                ntave=ntave, sigma0=sigma0,
                                                temperature=temperature)
    result = ["", group, integrator]
    return result


def create_lower_dihedral_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                           sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = DihedralBoostLowerBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                                   nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0,
                                                   temperature=temperature)
    result = ["", group, integrator]
    return result


def create_upper_dihedral_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                           sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = DihedralBoostUpperBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                                   nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0,
                                                   temperature=temperature)
    result = ["", group, integrator]
    return result


def create_lower_dual_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                       sigma0p=6.0 * unit.kilocalories_per_mole,
                                       sigma0d=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = DualBoostLowerBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                               nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0p=sigma0p,
                                               sigma0d=sigma0d, temperature=temperature)
    result = ["", group, integrator]
    return result


def create_upper_dual_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                       sigma0p=6.0 * unit.kilocalories_per_mole, sigma0d=6.0 * unit.kilocalories_per_mole):
    group = set_dihedral_group(system)
    integrator = DualBoostUpperBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                               nteb=nteb, nstlim=nstlim, ntave=ntave,
                                               sigma0d=sigma0d,
                                               sigma0p=sigma0p, temperature=temperature)
    result = ["", group, integrator]
    return result


def create_lower_non_bonded_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                             sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_non_bonded_group(system)
    integrator = NonBondedLowerBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                               nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0,
                                               temperature=temperature)
    result = ["", group, integrator]
    return result


def create_upper_non_bonded_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                             sigma0=6.0 * unit.kilocalories_per_mole):
    group = set_non_bonded_group(system)
    integrator = NonBondedUpperBoundIntegrator(group, dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                               nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0,
                                               temperature=temperature)
    result = ["", group, integrator]
    return result


def create_lower_dual_non_bonded_dihederal_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                            ntebprep, nteb, nstlim, ntave,
                                                            sigma0p=6.0 * unit.kilocalories_per_mole,
                                                            sigma0d=6.0 * unit.kilocalories_per_mole):
    nonbonded_group = set_non_bonded_group(system)
    dihedral_group = set_dihedral_group(system)
    integrator = DualNonBondedDihedralLowerIntegrator(nonbonded_group, dihedral_group, dt=dt, ntcmdprep=ntcmdprep,
                                                      ntcmd=ntcmd, ntebprep=ntebprep,
                                                      nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0p=sigma0p,
                                                      sigma0d=sigma0d,
                                                      temperature=temperature)
    result = [nonbonded_group, dihedral_group, integrator]
    return result


def create_upper_dual_non_bonded_dihederal_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                            ntebprep, nteb, nstlim, ntave,
                                                            sigma0p=6.0 * unit.kilocalories_per_mole,
                                                            sigma0d=6.0 * unit.kilocalories_per_mole):
    nonbonded_group = set_non_bonded_group(system)
    dihedral_group = set_dihedral_group(system)
    integrator = DualNonBondedDihedralUpperIntegrator(nonbonded_group, dihedral_group, dt=dt, ntcmdprep=ntcmdprep,
                                                      ntcmd=ntcmd, ntebprep=ntebprep,
                                                      nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0p=sigma0p,
                                                      sigma0d=sigma0d,
                                                      temperature=temperature)
    result = [nonbonded_group, dihedral_group, integrator]
    return result


# --- LiGaMD ---
#
# Force groups for every LiGaMD boost type (set up by
# gamdSimulation.separate_ligand_interactions before the integrator is built):
#   group 1: +E_L, the non-bonded energy of the bound ligand copy (first boost)
#   group 0: everything else, i.e. the remaining potential energy
# The paper (Miao et al., JCTC 2020, 16, 5526) puts the second boost on "the
# total system potential energy other than the non-bonded potential energy of
# the bound ligand", which is group 0. The "-dihedral" aliases keep the older
# behaviour of this fork, where the second boost acted on torsions only
# (group 2), which is standard GaMD dual boost rather than LiGaMD.

LIGAND_FORCE_NAME = "LiGaMDBoundLigandInteraction"
# LiGaMD2 also moves bonded terms and 1-4 pairs of the ligand and pocket into
# group 1, in forces whose names start with this prefix.
ESSENTIAL_FORCE_PREFIX = "LiGaMDEssential"
LIGAND_GROUP = 1
REMAINDER_GROUP = 0
DIHEDRAL_GROUP = 2


def is_ligamd_boost_type(boost_type_str):
    """True for every boost type that needs the ligand force split."""
    return "ligamd" in boost_type_str or "ligand" in boost_type_str


def is_ligamd2_boost_type(boost_type_str):
    """True for the LiGaMD2 types, whose selective boost also covers the pocket."""
    return "ligamd2" in boost_type_str


def is_ligamd3_boost_type(boost_type_str):
    """True for the LiGaMD3 triple-boost types."""
    return "ligamd3" in boost_type_str


BONDED_GROUP = 2
BONDED_FORCE_CLASSES = ("HarmonicBondForce", "HarmonicAngleForce", "PeriodicTorsionForce",
                        "RBTorsionForce", "CMAPTorsionForce", "CustomBondForce",
                        "CustomAngleForce", "CustomTorsionForce", "CustomCompoundBondForce")


def set_ligamd3_groups(system):
    """
    LiGaMD3 groups: the ligand's essential non-bonded force in group 1, every
    bonded force in group 2, and the rest (NonbondedForce with PME, the -E_L
    cancel term, barostat, ...) in group 0, the remaining non-bonded energy.
    """
    found = False
    for force in system.getForces():
        if force.getName() == LIGAND_FORCE_NAME:
            force.setForceGroup(LIGAND_GROUP)
            found = True
        elif force.__class__.__name__ in BONDED_FORCE_CLASSES:
            force.setForceGroup(BONDED_GROUP)
        else:
            force.setForceGroup(REMAINDER_GROUP)
    if not found:
        raise ValueError("LiGaMD3 Error: the system has no bound-ligand force. "
                         "Call separate_ligamd3_interactions() before building "
                         "a LiGaMD3 integrator.")


def create_triple_ligand_boost_integrator(integrator_class, system, temperature, dt, ntcmdprep, ntcmd,
                                          ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d, sigma0b):
    set_ligamd3_groups(system)
    integrator = integrator_class(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                  nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0p=sigma0p,
                                  sigma0d=sigma0d, sigma0b=sigma0b, temperature=temperature)
    return [LIGAND_GROUP, REMAINDER_GROUP, integrator]


def is_boosted_force_name(name):
    """Forces that make up the selectively boosted energy (group 1)."""
    return name == LIGAND_FORCE_NAME or name.startswith(ESSENTIAL_FORCE_PREFIX)


def set_ligamd_groups(system):
    """
    Put the selectively boosted forces in group 1 (LiGaMD: the bound ligand's
    +E_L; LiGaMD2: also the moved bonded and 1-4 terms of ligand and pocket) and
    every other force in group 0. Group 0 is then the remaining potential
    energy. Forces left in any other group would be dropped from the dynamics,
    because the group-boost integrators only apply group 0 and the boosted
    groups.
    """
    found = False
    for force in system.getForces():
        if is_boosted_force_name(force.getName()):
            force.setForceGroup(LIGAND_GROUP)
            found = True
        else:
            force.setForceGroup(REMAINDER_GROUP)
    if not found:
        raise ValueError("LiGaMD Error: the system has no bound-ligand force. "
                         "Call separate_ligand_interactions() before building "
                         "a LiGaMD integrator.")


def create_lower_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave, sigma0):
    set_ligamd_groups(system)
    integrator = LowerBoundLigandIntegrator(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                            nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0,
                                            temperature=temperature)
    return [LIGAND_GROUP, "", integrator]


def create_upper_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave, sigma0p):
    set_ligamd_groups(system)
    integrator = UpperBoundLigandIntegrator(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                            nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0=sigma0p,
                                            temperature=temperature)
    return [LIGAND_GROUP, "", integrator]


def _create_dual_ligand_boost_integrator(integrator_class, system, temperature, dt, ntcmdprep, ntcmd,
                                         ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d, dihedral_only):
    set_ligamd_groups(system)
    if dihedral_only:
        second_group = set_dihedral_group(system)
    else:
        second_group = REMAINDER_GROUP
    integrator = integrator_class(dt=dt, ntcmdprep=ntcmdprep, ntcmd=ntcmd, ntebprep=ntebprep,
                                  nteb=nteb, nstlim=nstlim, ntave=ntave, sigma0p=sigma0p, sigma0d=sigma0d,
                                  temperature=temperature, system_group=second_group)
    return [LIGAND_GROUP, second_group, integrator]


def create_lower_dual_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                                              ntave, sigma0p, sigma0d, dihedral_only=False):
    """LiGaMD dual boost: bound-ligand non-bonded energy (group 1) and the
    remaining potential energy (group 0). dihedral_only=True boosts torsions
    (group 2) instead of group 0."""
    return _create_dual_ligand_boost_integrator(LowerBoundDualLigandIntegrator, system, temperature, dt,
                                                ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                                sigma0p, sigma0d, dihedral_only)


def create_mixed_dual_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                                              ntave, sigma0p, sigma0d):
    """Upper-bound threshold on the selective boost (group 1), lower bound on
    the second boost (group 0), as in the LiGaMD and LiGaMD2 papers."""
    return _create_dual_ligand_boost_integrator(MixedBoundDualLigandIntegrator, system, temperature, dt,
                                                ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                                sigma0p, sigma0d, False)


def create_upper_dual_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                                              ntave, sigma0p, sigma0d, dihedral_only=False):
    """Upper-bound version of create_lower_dual_ligand_boost_integrator."""
    return _create_dual_ligand_boost_integrator(UpperBoundDualLigandIntegrator, system, temperature, dt,
                                                ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                                                sigma0p, sigma0d, dihedral_only)
# ----------------------------------------


class GamdIntegratorFactory:

    def __init__(self):
        pass

    @staticmethod
    def get_integrator(boost_type_str, system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                       sigma0p=6.0 * unit.kilocalories_per_mole, sigma0d=6.0 * unit.kilocalories_per_mole,
                       sigma0b=6.0 * unit.kilocalories_per_mole):
        """
        Returns [first_group, second_group, integrator, first_boost_type,
        second_boost_type], plus [third_group, third_boost_type] for the
        LiGaMD3 triple-boost types.
        """
        
        # LiGaMD types assign their own groups (see set_ligamd_groups), keeping
        # the bound-ligand force that gamdSimulation.py added in group 1.
        if not is_ligamd_boost_type(boost_type_str):
            set_all_forces_to_group(system, 0)
        
        result = []
        first_boost_type = BoostType.TOTAL
        second_boost_type = BoostType.DIHEDRAL
        
        if boost_type_str == "gamd-cmd-base":
            result = create_gamd_cmd_integrator(system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                                                ntave)
        elif boost_type_str == "lower-total":
            result = create_lower_total_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                         ntebprep, nteb, nstlim, ntave, sigma0p)
        elif boost_type_str == "upper-total":
            result = create_upper_total_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                         ntebprep, nteb, nstlim, ntave, sigma0p)
        elif boost_type_str == "lower-dihedral":
            result = create_lower_dihedral_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                            ntebprep, nteb, nstlim, ntave, sigma0p)
        elif boost_type_str == "upper-dihedral":
            result = create_upper_dihedral_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                            ntebprep, nteb, nstlim, ntave, sigma0p)
        elif boost_type_str == "lower-dual":
            result = create_lower_dual_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                        ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d)
        elif boost_type_str == "upper-dual":
            result = create_upper_dual_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                        ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d)
        elif boost_type_str == "lower-nonbonded":
            result = create_lower_non_bonded_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                              ntebprep, nteb, nstlim, ntave, sigma0p)
            second_boost_type = BoostType.NON_BONDED
        elif boost_type_str == "upper-nonbonded":
            result = create_upper_non_bonded_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                              ntebprep, nteb, nstlim, ntave, sigma0p)
            second_boost_type = BoostType.NON_BONDED
        elif boost_type_str == "lower-dual-nonbonded-dihedral":
            result = create_lower_dual_non_bonded_dihederal_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                                             ntebprep, nteb, nstlim, ntave, sigma0p,
                                                                             sigma0d)
            first_boost_type = BoostType.NON_BONDED
            second_boost_type = BoostType.DIHEDRAL
        elif boost_type_str == "upper-dual-nonbonded-dihedral":
            result = create_upper_dual_non_bonded_dihederal_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                                             ntebprep, nteb, nstlim, ntave, sigma0p,
                                                                             sigma0d)
            first_boost_type = BoostType.NON_BONDED
            second_boost_type = BoostType.DIHEDRAL

        # --- NEW LOGIC FOR LIGAMD ---
        elif boost_type_str in ["ligamd", "lower-ligand", "ligamd2"]:
            result = create_lower_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                          ntebprep, nteb, nstlim, ntave, sigma0p)
            first_boost_type = BoostType.NON_BONDED # Repurposed as "Ligand"
            second_boost_type = BoostType.TOTAL # Unused placeholder

        elif boost_type_str in ["ligamd-dual", "lower-dual-ligand",
                                "ligamd-dual-dihedral", "ligamd2-dual"]:
            result = create_lower_dual_ligand_boost_integrator(
                system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d,
                dihedral_only=boost_type_str.endswith("-dihedral"))
            first_boost_type = BoostType.NON_BONDED  # bound ligand
            second_boost_type = BoostType.DIHEDRAL   # remaining potential (group 0), or torsions for -dihedral

        elif boost_type_str in ["mixed-ligamd-dual", "mixed-ligamd2-dual"]:
            result = create_mixed_dual_ligand_boost_integrator(
                system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d)
            first_boost_type = BoostType.NON_BONDED  # selective boost, upper bound
            second_boost_type = BoostType.DIHEDRAL   # remaining potential (group 0), lower bound

        elif boost_type_str in ["upper-ligamd", "upper-ligand", "upper-ligamd2"]:
            result = create_upper_ligand_boost_integrator(system, temperature, dt, ntcmdprep, ntcmd,
                                                          ntebprep, nteb, nstlim, ntave, sigma0p)
            first_boost_type = BoostType.NON_BONDED
            second_boost_type = BoostType.TOTAL

        elif boost_type_str in ["upper-ligamd-dual", "upper-dual-ligand",
                                "upper-ligamd-dual-dihedral", "upper-ligamd2-dual"]:
            result = create_upper_dual_ligand_boost_integrator(
                system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave, sigma0p, sigma0d,
                dihedral_only=boost_type_str.endswith("-dihedral"))
            first_boost_type = BoostType.NON_BONDED
            second_boost_type = BoostType.DIHEDRAL
        # ----------------------------

        elif boost_type_str in ["ligamd3", "lower-ligamd3"]:
            integrator_class = (PaperBoundTripleLigandIntegrator if boost_type_str == "ligamd3"
                                else LowerBoundTripleLigandIntegrator)
            result = create_triple_ligand_boost_integrator(
                integrator_class, system, temperature, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                ntave, sigma0p, sigma0d, sigma0b)
            result += [BoostType.NON_BONDED, BoostType.DIHEDRAL, BONDED_GROUP, BoostType.BONDED]
            return result

        else:
            raise ValueError("Invalid boost_type_str passed to GamdIntegratorFactory.getIntegrator.")

        result.append(first_boost_type)
        result.append(second_boost_type)
        return result
