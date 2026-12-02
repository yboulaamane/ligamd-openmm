from abc import ABC
import openmm.unit as unit
from gamd.langevin.base_integrator import GroupBoostIntegrator
from ..stage_integrator import BoostMethod
from ..stage_integrator import BoostType

class LigandBoostIntegrator(GroupBoostIntegrator, ABC):
    def __init__(self, group, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                 ntave, sigma0, collision_rate, temperature, restart_filename):
        # FIX: Map "Ligand" to "NonBonded" to match the BoostType.NON_BONDED Enum value
        # This ensures variables are named "ForceScalingFactor_NonBonded" as expected by the kernel.
        group_dict = {group: "NonBonded"}
        
        super(LigandBoostIntegrator, self).__init__(group_dict,
                                                    BoostType.NON_BONDED, 
                                                    BoostMethod.GROUPS,
                                                    dt, ntcmdprep, ntcmd,
                                                    ntebprep, nteb, nstlim,
                                                    ntave, collision_rate,
                                                    temperature,
                                                    restart_filename)
        # Variable name must match the Enum suffix ("NonBonded")
        self.addGlobalVariable("sigma0_NonBonded", sigma0)

class DualLigandBoostIntegrator(GroupBoostIntegrator, ABC):
    def __init__(self, ligand_group, system_group, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim,
                 ntave, sigma0_ligand, sigma0_system, collision_rate,
                 temperature, restart_filename):
        
        # Mapping Ligand -> NonBonded and System -> Dihedral reuses the
        # existing "DUAL_NON_BONDED_DIHEDRAL" variable names. "Dihedral" only
        # labels the second boost: by default it acts on group 0, the remaining
        # potential energy (LiGaMD), or on group 2, torsions only, for the
        # "-dihedral" boost types. With system_group 0 the update step boosts
        # f0 instead of adding it unboosted.
        group_dict = {ligand_group: "NonBonded", system_group: "Dihedral"}
        
        super(DualLigandBoostIntegrator, self).__init__(group_dict,
                                                        BoostType.DUAL_NON_BONDED_DIHEDRAL, 
                                                        BoostMethod.GROUPS,
                                                        dt, ntcmdprep, ntcmd,
                                                        ntebprep, nteb, nstlim,
                                                        ntave, collision_rate,
                                                        temperature,
                                                        restart_filename)
        
        self.addGlobalVariable("sigma0_NonBonded", sigma0_ligand)
        self.addGlobalVariable("sigma0_Dihedral", sigma0_system)

# --- Concrete Classes ---

class LowerBoundLigandIntegrator(LigandBoostIntegrator):
    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000, 
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000, 
                 sigma0=6.0 * unit.kilocalories_per_mole,
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None):
        super(LowerBoundLigandIntegrator, self).__init__(1, dt, ntcmdprep, ntcmd, ntebprep,
                                                         nteb, nstlim, ntave, sigma0,
                                                         collision_rate, temperature, restart_filename)
    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        super()._lower_bound_calculate_threshold_energy_and_effective_harmonic_constant(compute_type)

class LowerBoundDualLigandIntegrator(DualLigandBoostIntegrator):
    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000, 
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000, 
                 sigma0p=6.0 * unit.kilocalories_per_mole, # Ligand
                 sigma0d=6.0 * unit.kilocalories_per_mole, # Second boost
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None,
                 system_group=0):
        # Group 1 = bound ligand (labeled NonBonded); system_group = second
        # boost (labeled Dihedral): 0 for LiGaMD, 2 for torsions only.
        super(LowerBoundDualLigandIntegrator, self).__init__(1, system_group, dt, ntcmdprep, ntcmd, ntebprep,
                                                             nteb, nstlim, ntave, sigma0p, sigma0d,
                                                             collision_rate, temperature, restart_filename)
    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        super()._lower_bound_calculate_threshold_energy_and_effective_harmonic_constant(compute_type)
        
        
class UpperBoundLigandIntegrator(LigandBoostIntegrator):
    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000, 
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000, 
                 sigma0=6.0 * unit.kilocalories_per_mole,
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None):
        super(UpperBoundLigandIntegrator, self).__init__(1, dt, ntcmdprep, ntcmd, ntebprep,
                                                         nteb, nstlim, ntave, sigma0,
                                                         collision_rate, temperature, restart_filename)
    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        # NOTE: Using the upper_bound method here
        super()._upper_bound_calculate_threshold_energy_and_effective_harmonic_constant(compute_type)


class UpperBoundDualLigandIntegrator(DualLigandBoostIntegrator):
    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000, 
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000, 
                 sigma0p=6.0 * unit.kilocalories_per_mole, # Ligand
                 sigma0d=6.0 * unit.kilocalories_per_mole, # Second boost
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None,
                 system_group=0):
        # Group 1 = bound ligand (NonBonded); system_group = second boost
        super(UpperBoundDualLigandIntegrator, self).__init__(1, system_group, dt, ntcmdprep, ntcmd, ntebprep,
                                                             nteb, nstlim, ntave, sigma0p, sigma0d,
                                                             collision_rate, temperature, restart_filename)
    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        # NOTE: Using the upper_bound method here
        super()._upper_bound_calculate_threshold_energy_and_effective_harmonic_constant(compute_type)


class MixedBoundDualLigandIntegrator(DualLigandBoostIntegrator):
    """
    Dual boost with the upper-bound threshold on the selective boost (group 1)
    and the lower-bound threshold on the second boost, the setting used in the
    LiGaMD and LiGaMD2 papers (Amber iEP = 2, iED = 1).
    """
    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000,
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000,
                 sigma0p=6.0 * unit.kilocalories_per_mole,
                 sigma0d=6.0 * unit.kilocalories_per_mole,
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None,
                 system_group=0):
        super(MixedBoundDualLigandIntegrator, self).__init__(1, system_group, dt, ntcmdprep, ntcmd, ntebprep,
                                                             nteb, nstlim, ntave, sigma0p, sigma0d,
                                                             collision_rate, temperature, restart_filename)

    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        super()._mixed_bound_calculate_threshold_energy_and_effective_harmonic_constant(
            compute_type, upper_group_ids={1})


class TripleLigandBoostIntegrator(GroupBoostIntegrator, ABC):
    """
    LiGaMD3 (Wang & Miao, JCTC 2024, 20, 5829): three boosts.
      group 1 "NonBonded": the ligand's essential non-bonded energy (L-L, receptor-L)
      group 0 "Dihedral":  the remaining non-bonded energy (labels reuse the dual names
                           so gamd.log columns 1-10 keep their meaning)
      group 2 "Bonded":    all bonded terms of the system
    """
    def __init__(self, dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                 sigma0_ligand, sigma0_nonbonded, sigma0_bonded, collision_rate,
                 temperature, restart_filename):
        group_dict = {1: "NonBonded", 0: "Dihedral", 2: BoostType.BONDED.value}
        super(TripleLigandBoostIntegrator, self).__init__(group_dict,
                                                          BoostType.DUAL_NON_BONDED_DIHEDRAL,
                                                          BoostMethod.GROUPS,
                                                          dt, ntcmdprep, ntcmd,
                                                          ntebprep, nteb, nstlim,
                                                          ntave, collision_rate,
                                                          temperature,
                                                          restart_filename)
        self.addGlobalVariable("sigma0_NonBonded", sigma0_ligand)
        self.addGlobalVariable("sigma0_Dihedral", sigma0_nonbonded)
        self.addGlobalVariable("sigma0_" + BoostType.BONDED.value, sigma0_bonded)


class _TripleWithBounds(TripleLigandBoostIntegrator):
    UPPER_GROUPS = frozenset()

    def __init__(self, dt=2.0 * unit.femtoseconds, ntcmdprep=200000, ntcmd=1000000,
                 ntebprep=200000, nteb=1000000, nstlim=3000000, ntave=50000,
                 sigma0p=6.0 * unit.kilocalories_per_mole,
                 sigma0d=6.0 * unit.kilocalories_per_mole,
                 sigma0b=6.0 * unit.kilocalories_per_mole,
                 collision_rate=1.0 / unit.picoseconds,
                 temperature=298.15 * unit.kelvin, restart_filename=None):
        super().__init__(dt, ntcmdprep, ntcmd, ntebprep, nteb, nstlim, ntave,
                         sigma0p, sigma0d, sigma0b, collision_rate, temperature, restart_filename)

    def _calculate_threshold_energy_and_effective_harmonic_constant(self, compute_type):
        super()._mixed_bound_calculate_threshold_energy_and_effective_harmonic_constant(
            compute_type, upper_group_ids=set(self.UPPER_GROUPS))


class PaperBoundTripleLigandIntegrator(_TripleWithBounds):
    """The LiGaMD3 paper's setting: upper bound for the ligand and remaining
    non-bonded boosts, lower bound for the bonded boost."""
    UPPER_GROUPS = frozenset({1, 0})


class LowerBoundTripleLigandIntegrator(_TripleWithBounds):
    """Lower bound (E = Vmax) for all three boosts."""
    UPPER_GROUPS = frozenset()
