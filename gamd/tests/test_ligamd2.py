"""
LiGaMD2 (Wang & Miao, JCTC 2023, 19, 733): the selective boost acts on the
"ligand essential potential energy": with S = bound ligand copy 0 + pocket
residues, every non-bonded pair with an atom in S (1-4 pairs included) plus the
bonded terms whose atoms all lie in S. Also the mixed threshold bounds (upper
for the selective boost, lower for the second) used by LiGaMD and LiGaMD2.
"""

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from gamd import config, parser
from gamd.gamdSimulation import (create_ligand_swapper, select_pocket_residues,
                                 separate_ligand_essential_energy)
from gamd.integrator_factory import (ESSENTIAL_FORCE_PREFIX, GamdIntegratorFactory,
                                     LIGAND_FORCE_NAME, is_ligamd2_boost_type,
                                     is_ligamd_boost_type)
from gamd.ligand_swap import group_ligand_copies
from gamd.tests.ligamd_test_systems import group_energy, reference_context

BOX = 4.0
KJ = unit.kilojoule_per_mole
STEPS = dict(ntcmdprep=20, ntcmd=100, ntebprep=20, nteb=100, nstlim=300, ntave=20)
LIGAMD2 = ["ligamd2", "upper-ligamd2", "ligamd2-dual", "upper-ligamd2-dual", "mixed-ligamd2-dual"]


def build_pocket_system(nonbonded_method=openmm.NonbondedForce.NoCutoff, n_copies=2, solvent=False):
    """
    Protein chain of three 3-atom ALA residues (atoms 0-8, bonded N-CA-C-N-...)
    with every bond, angle and torsion along the chain and two CMAP terms;
    ligand copies of four atoms (bonds, angles, one torsion, a 1-4 pair).
    Copy 0 sits 0.40 nm from residue 0, 0.55 nm from residue 1 and farther
    from residue 2; copy 1 is far from everything. solvent=True adds one
    water (HOH) and one Cl- ion next to copy 0.
    """
    top = app.Topology()
    chain = top.addChain()
    system = openmm.System()
    nb = openmm.NonbondedForce()
    bonds, angles, torsions = (openmm.HarmonicBondForce(), openmm.HarmonicAngleForce(),
                               openmm.PeriodicTorsionForce())
    cmap = openmm.CMAPTorsionForce()
    cmap.addMap(4, list(np.linspace(-2.0, 3.0, 16)))
    pos, bond_pairs = [], []
    C, N = app.Element.getBySymbol("C"), app.Element.getBySymbol("N")

    def chain_terms(atoms):
        for a, b in zip(atoms, atoms[1:]):
            bonds.addBond(a, b, 0.15, 2.0e5); bond_pairs.append((a, b)); top.addBond(*[atom_list[x] for x in (a, b)])
        for a, b, c in zip(atoms, atoms[1:], atoms[2:]):
            angles.addAngle(a, b, c, 1.9, 300.0)
        for a, b, c, d in zip(atoms, atoms[1:], atoms[2:], atoms[3:]):
            torsions.addTorsion(a, b, c, d, 3, 0.0, 2.0)

    atom_list = []
    protein = []
    for r in range(3):
        res = top.addResidue("ALA", chain, id=str(10 + r))
        for k, (name, el, q) in enumerate((("N", N, -0.3), ("CA", C, 0.1), ("C", C, 0.2))):
            atom_list.append(top.addAtom(name, el, res))
            system.addParticle(14.0 if el is N else 12.0)
            nb.addParticle(q, 0.33, 0.4)
            protein.append(len(atom_list) - 1)
            i = 3 * r + k   # zig-zag chain, ~0.15 nm bonds, no collinear atoms
            pos.append([1.0 + 0.13 * i, 2.0 + 0.08 * (i % 2), 2.0 + 0.06 * ((i // 2) % 2)])
    chain_terms(protein)
    cmap.addTorsion(0, 0, 1, 2, 3, 1, 2, 3, 4)   # spans residues 0-1
    cmap.addTorsion(0, 3, 4, 5, 6, 4, 5, 6, 7)   # spans residues 1-2
    for copy in range(n_copies):
        res = top.addResidue("LIG", chain, id=str(300 + copy))
        atoms = []
        for k, (name, el, q) in enumerate((("N1", N, -0.5), ("C1", C, 0.3), ("C2", C, 0.1), ("C3", C, 0.1))):
            atom_list.append(top.addAtom(name, el, res))
            system.addParticle(14.0 if el is N else 12.0)
            nb.addParticle(q, 0.32, 0.45)
            atoms.append(len(atom_list) - 1)
            if copy == 0:   # next to residue 0 (0.40 nm), 0.55 nm from residue 1
                pos.append([0.95 - 0.13 * k, 2.4 + 0.08 * (k % 2), 2.0 + 0.06 * ((k // 2) % 2)])
            else:
                pos.append([1.0 + 0.9 * copy + 0.13 * k, 0.5 + 0.08 * (k % 2), 0.5 + 0.06 * ((k // 2) % 2)])
        chain_terms(atoms)
    if solvent:
        O, H, Cl = (app.Element.getBySymbol(x) for x in ("O", "H", "Cl"))
        res = top.addResidue("HOH", chain, id="400")
        water = []
        for name, el, q, xyz in (("O", O, -0.834, [0.75, 2.85, 2.0]), ("H1", H, 0.417, [0.85, 2.88, 2.0]),
                                 ("H2", H, 0.417, [0.72, 2.95, 2.0])):
            atom_list.append(top.addAtom(name, el, res))
            system.addParticle(16.0 if el is O else 1.0)
            nb.addParticle(q, 0.315 if el is O else 0.1, 0.64 if el is O else 0.0)
            water.append(len(atom_list) - 1); pos.append(xyz)
        for h in water[1:]:
            bonds.addBond(water[0], h, 0.0957, 4.6e5); bond_pairs.append((water[0], h))
            top.addBond(atom_list[water[0]], atom_list[h])
        angles.addAngle(water[1], water[0], water[2], 1.82, 400.0)
        res = top.addResidue("CL", chain, id="500")
        atom_list.append(top.addAtom("CL", Cl, res))
        system.addParticle(35.45)
        nb.addParticle(-1.0, 0.44, 0.42)
        pos.append([0.55, 2.0, 2.45])
    nb.createExceptionsFromBonds(bond_pairs, 0.8333, 0.5)
    nb.setNonbondedMethod(nonbonded_method)
    if nonbonded_method != openmm.NonbondedForce.NoCutoff:
        nb.setCutoffDistance(1.2 * unit.nanometer)
    for f in (nb, bonds, angles, torsions, cmap):
        system.addForce(f)
    box = [openmm.Vec3(BOX, 0, 0), openmm.Vec3(0, BOX, 0), openmm.Vec3(0, 0, BOX)]
    system.setDefaultPeriodicBoxVectors(*box)
    top.setPeriodicBoxVectors(box)
    return system, top, np.array(pos), box


def _split(nonbonded_method=openmm.NonbondedForce.NoCutoff, pocket=None):
    system, top, pos, box = build_pocket_system(nonbonded_method)
    original = openmm.XmlSerializer.clone(system)
    residues = separate_ligand_essential_energy(system, top, pos * unit.nanometer, box,
                                                "resname LIG", pocket=pocket)
    return original, system, top, pos, residues


# --- pocket selection --------------------------------------------------------

def test_pocket_by_cutoff_is_protein_residues_near_copy_0():
    system, top, pos, box = build_pocket_system()
    copies = group_ligand_copies(top, "resname LIG")
    assert select_pocket_residues(top, pos * unit.nanometer, box, copies) == [0]
    assert select_pocket_residues(top, pos * unit.nanometer, box, copies,
                                  cutoff=0.65 * unit.nanometer) == [0, 1]


def test_pocket_cutoff_uses_the_minimum_image():
    system, top, pos, box = build_pocket_system()
    pos[9:13, 0] += BOX                   # copy 0 one periodic image away
    copies = group_ligand_copies(top, "resname LIG")
    assert select_pocket_residues(top, pos * unit.nanometer, box, copies) == [0]


def test_pocket_by_selection_and_its_errors():
    system, top, pos, box = build_pocket_system()
    copies = group_ligand_copies(top, "resname LIG")
    assert select_pocket_residues(top, pos, box, copies, selection="resSeq 11 12") == [1, 2]
    with pytest.raises(ValueError, match="includes ligand"):
        select_pocket_residues(top, pos, box, copies, selection="resSeq 11 or resname LIG")
    with pytest.raises(ValueError, match="matches no atoms"):
        select_pocket_residues(top, pos, box, copies, selection="resname XYZ")
    far = pos.copy(); far[9:13] = [[0.2, 0.2, 0.2 + 0.1 * k] for k in range(4)]
    with pytest.raises(ValueError, match="no protein residue"):
        select_pocket_residues(top, far * unit.nanometer, box, copies)


# --- the energy split ----------------------------------------------------------

@pytest.mark.parametrize("method", [openmm.NonbondedForce.PME,
                                    openmm.NonbondedForce.CutoffPeriodic,
                                    openmm.NonbondedForce.NoCutoff])
def test_total_energy_is_unchanged(method):
    original, system, _, pos, _ = _split(method)
    e0 = group_energy(reference_context(original, pos), range(32))
    assert group_energy(reference_context(system, pos), range(32)) == pytest.approx(e0, abs=1e-6)
    context = reference_context(system, pos)
    assert group_energy(context, [0]) + group_energy(context, [1]) == pytest.approx(e0, abs=1e-6)


def _energy_of(system, pos, keep):
    """Energy of a clone of `system` with only the forces for which keep(force) is true."""
    clone = openmm.XmlSerializer.clone(system)
    for i in reversed(range(clone.getNumForces())):
        if not keep(clone.getForce(i)):
            clone.removeForce(i)
    for f in clone.getForces():
        f.setForceGroup(0)
    return group_energy(reference_context(clone, pos), [0])


def _expected_essential_energy(original, pos, S):
    """Independent reference: non-bonded pairs touching S + bonded terms inside S."""
    is_nb = lambda f: isinstance(f, openmm.NonbondedForce)
    full_nb = _energy_of(original, pos, is_nb)
    zeroed = openmm.XmlSerializer.clone(original)
    nb = [f for f in zeroed.getForces() if is_nb(f)][0]
    for i in S:
        q, sig, eps = nb.getParticleParameters(i)
        nb.setParticleParameters(i, 0.0, sig, 0.0)
    for k in range(nb.getNumExceptions()):
        p1, p2, qq, sig, eps = nb.getExceptionParameters(k)
        if p1 in S or p2 in S:
            nb.setExceptionParameters(k, p1, p2, 0.0, sig, 0.0)
    nb_part = full_nb - _energy_of(zeroed, pos, is_nb)

    inside = openmm.XmlSerializer.clone(original)
    for f in inside.getForces():
        if isinstance(f, openmm.HarmonicBondForce):
            for k in range(f.getNumBonds()):
                a, b, r0, kk = f.getBondParameters(k)
                if not {a, b} <= S:
                    f.setBondParameters(k, a, b, r0, 0.0)
        elif isinstance(f, openmm.HarmonicAngleForce):
            for k in range(f.getNumAngles()):
                a, b, c, t0, kk = f.getAngleParameters(k)
                if not {a, b, c} <= S:
                    f.setAngleParameters(k, a, b, c, t0, 0.0)
        elif isinstance(f, openmm.PeriodicTorsionForce):
            for k in range(f.getNumTorsions()):
                a, b, c, d, n, ph, kk = f.getTorsionParameters(k)
                if not {a, b, c, d} <= S:
                    f.setTorsionParameters(k, a, b, c, d, n, ph, 0.0)
        elif isinstance(f, openmm.CMAPTorsionForce):
            zero = f.addMap(4, [0.0] * 16)
            for k in range(f.getNumTorsions()):
                m, *atoms = f.getTorsionParameters(k)
                if not set(atoms) <= S:
                    f.setTorsionParameters(k, zero, *atoms)
    bonded_part = _energy_of(inside, pos, lambda f: not is_nb(f))
    return nb_part, bonded_part


@pytest.mark.parametrize("pocket", [None, "resSeq 10 11"])
def test_group_1_is_the_ligand_essential_energy(pocket):
    original, system, top, pos, residues = _split(pocket=pocket)
    S = set(range(9, 13)) | {3 * r + k for r in residues for k in range(3)}
    nb_part, bonded_part = _expected_essential_energy(original, pos, S)
    assert abs(nb_part) > 1.0 and abs(bonded_part) > 1.0
    got = group_energy(reference_context(system, pos), [1])
    assert got == pytest.approx(nb_part + bonded_part, rel=1e-6, abs=1e-6)


def test_only_terms_inside_the_set_are_moved():
    _, system, _, _, residues = _split(pocket="resSeq 10 11")   # S = protein atoms 0-5 + copy 0
    S = set(range(6)) | set(range(9, 13))
    forces = {f.getName(): f for f in system.getForces()}
    bonds = forces[ESSENTIAL_FORCE_PREFIX + "Bonds"]
    moved = {tuple(bonds.getBondParameters(i)[:2]) for i in range(bonds.getNumBonds())}
    assert moved == {(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (9, 10), (10, 11), (11, 12)}
    assert all(set(pair) <= S for pair in moved)          # bond 5-6 crosses the boundary: stays
    cm = forces[ESSENTIAL_FORCE_PREFIX + "CMAP"]
    assert cm.getNumTorsions() == 1                        # the 0-1 CMAP only
    for f in system.getForces():
        if f.getName().startswith(ESSENTIAL_FORCE_PREFIX):
            assert f.getForceGroup() == 1
    assert forces[LIGAND_FORCE_NAME].getForceGroup() == 1
    assert forces[LIGAND_FORCE_NAME + "Cancel"].getForceGroup() == 0


def test_free_copies_keep_their_terms_and_can_still_be_swapped():
    _, system, top, _, _ = _split()
    forces = {f.getName(): f for f in system.getForces()}
    torsions = forces[ESSENTIAL_FORCE_PREFIX + "Torsions"]
    atoms = {a for i in range(torsions.getNumTorsions()) for a in torsions.getTorsionParameters(i)[:4]}
    assert not atoms & set(range(13, 17))                  # copy 1 untouched
    swapper = create_ligand_swapper(system, top, "resname LIG", "resSeq 10 and name CA")
    assert swapper is not None and len(swapper.copies) == 2


# --- boost types, groups and the mixed threshold ------------------------------

@pytest.mark.parametrize("boost_type", LIGAMD2 + ["mixed-ligamd-dual"])
def test_new_boost_types_build_group_boost_integrators(boost_type):
    assert is_ligamd_boost_type(boost_type)
    assert is_ligamd2_boost_type(boost_type) == ("ligamd2" in boost_type)
    _, system, _, pos, _ = _split()
    first, second, integrator = GamdIntegratorFactory.get_integrator(
        boost_type, system, 300 * unit.kelvin, 1.0 * unit.femtoseconds, *STEPS.values())[:3]
    assert first == 1
    for f in system.getForces():
        expected = 1 if (f.getName() == LIGAND_FORCE_NAME or
                         f.getName().startswith(ESSENTIAL_FORCE_PREFIX)) else 0
        assert f.getForceGroup() == expected, f.getName()
    if "dual" in boost_type:
        assert second == 0
        assert integrator.get_group_dict() == {1: "NonBonded", 0: "Dihedral"}


@pytest.mark.parametrize("boost_type", ["ligamd2-dual", "mixed-ligamd2-dual", "mixed-ligamd-dual"])
def test_runs_through_every_stage(boost_type):
    _, system, _, pos, _ = _split(openmm.NonbondedForce.PME)
    integrator = GamdIntegratorFactory.get_integrator(
        boost_type, system, 300 * unit.kelvin, 1.0 * unit.femtoseconds, *STEPS.values())[2]
    integrator.setRandomNumberSeed(5)
    context = reference_context(system, pos, integrator)
    context.setVelocitiesToTemperature(300 * unit.kelvin, 5)
    integrator.step(STEPS["nstlim"])
    assert np.isfinite(context.getState(getPositions=True).getPositions(asNumpy=True)._value).all()
    for name in ("BoostPotential_NonBonded", "BoostPotential_Dihedral",
                 "threshold_energy_NonBonded", "threshold_energy_Dihedral"):
        assert np.isfinite(integrator.getGlobalVariableByName(name)), name


def _thresholds_after_equilibration(boost_type, sigma0p=1.0):
    _, system, _, pos, _ = _split(openmm.NonbondedForce.PME)
    integrator = GamdIntegratorFactory.get_integrator(
        boost_type, system, 300 * unit.kelvin, 1.0 * unit.femtoseconds,
        *STEPS.values(), sigma0p=sigma0p * unit.kilocalories_per_mole,
        sigma0d=1.0 * unit.kilocalories_per_mole)[2]
    integrator.setRandomNumberSeed(11)
    context = reference_context(system, pos, integrator)
    context.setVelocitiesToTemperature(300 * unit.kelvin, 11)
    integrator.step(STEPS["nstlim"])
    g = lambda name: integrator.getGlobalVariableByName(name)
    return {grp: {v: g(f"{v}_{grp}") for v in ("Vmax", "Vmin", "Vavg", "sigmaV", "sigma0",
                                                 "k0", "threshold_energy")}
            for grp in ("NonBonded", "Dihedral")}


def _lower(v):
    k0 = min(1.0, (v["sigma0"] / v["sigmaV"]) * (v["Vmax"] - v["Vmin"]) / (v["Vmax"] - v["Vavg"]))
    return k0, v["Vmax"]


def _upper(v):
    k0 = (1 - v["sigma0"] / v["sigmaV"]) * (v["Vmax"] - v["Vmin"]) / (v["Vavg"] - v["Vmin"])
    if not 0.0 < k0 <= 1.0:
        return _lower(v)
    return k0, v["Vmin"] + (v["Vmax"] - v["Vmin"]) / k0


@pytest.mark.parametrize("sigma0p, upper_branch", [(0.5, True), (3.0, False)])
def test_mixed_bounds_use_upper_for_the_selective_boost_and_lower_for_the_second(sigma0p, upper_branch):
    # sigma0p = 0.5 kcal/mol gives 0 < k0'' <= 1 here, so the upper bound is
    # used; 3.0 exceeds sigmaV, so k0'' <= 0 and it falls back to the lower
    # bound (Eq. 7).
    t = _thresholds_after_equilibration("mixed-ligamd2-dual", sigma0p)
    for group, rule in (("NonBonded", _upper), ("Dihedral", _lower)):
        k0, E = rule(t[group])
        assert t[group]["k0"] == pytest.approx(k0, rel=1e-6), group
        assert t[group]["threshold_energy"] == pytest.approx(E, rel=1e-6), group
    took_upper = t["NonBonded"]["threshold_energy"] > t["NonBonded"]["Vmax"] + 1e-9
    assert took_upper == upper_branch
    assert t["Dihedral"]["threshold_energy"] == pytest.approx(t["Dihedral"]["Vmax"])


# --- configuration -------------------------------------------------------------

def test_pocket_tags_default_parse_and_round_trip(tmp_path):
    defaults = config.IntegratorConfig()
    assert defaults.pocket is None
    assert defaults.pocket_cutoff == 0.5 * unit.nanometer
    xml = tmp_path / "l2.xml"
    xml.write_text("""<?xml version="1.0" ?>
<gamd>
    <integrator>
        <boost-type>mixed-ligamd2-dual</boost-type>
        <timask1>resname LIG</timask1>
        <pocket>resSeq 10 11 or resname HEM</pocket>
        <pocket-cutoff>0.6</pocket-cutoff>
    </integrator>
</gamd>
""")
    parsed = parser.ParserFactory().parse_file(str(xml), "xml")
    assert parsed.integrator.pocket == "resSeq 10 11 or resname HEM"
    assert parsed.integrator.pocket_cutoff == 0.6 * unit.nanometer
    out = tmp_path / "rt.xml"
    parsed.serialize(str(out))
    again = parser.ParserFactory().parse_file(str(out), "xml")
    assert again.integrator.pocket == parsed.integrator.pocket
    assert again.integrator.pocket_cutoff == 0.6 * unit.nanometer
