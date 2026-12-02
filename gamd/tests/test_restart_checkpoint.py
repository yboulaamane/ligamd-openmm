"""
test_restart_checkpoint.py

gamdRunner -r must refuse a checkpoint whose restored integrator state is
inconsistent, and must never destroy the checkpoint it started from.

Bug: a CUDA checkpoint written on an RTX 2080 Ti and loaded on an RTX 4090
(OpenMM 8.2) restored the GaMD CustomIntegrator globals scrambled (stepCount
38.2 instead of 39,740,500, thermal_energy -20 instead of 2.58) without any
error. The first batch saved a checkpoint over the original and then hit NaN,
so the run could not be recovered. Different hardware cannot be reproduced
here, so these tests corrupt the restored globals on the Reference platform.
"""

import os

import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from gamd import config as gamd_config
from gamd.gamdSimulation import GamdSimulation
from gamd.integrator_factory import GamdIntegratorFactory
from gamd.runners import (
    PLATFORM_INFO_FILENAME,
    RESTART_CHECKPOINT_FILENAME,
    CheckpointRestoreError,
    Runner,
    check_restored_integrator_state,
    read_platform_info,
    save_checkpoint,
    warn_if_platform_changed,
)
from gamd.tests.ligamd_test_systems import build_ligand_system

CHUNK = 20
TOTAL_STEPS = 300
INTERRUPT_AFTER_BATCHES = 6  # the checkpoint then holds step 100


def make_config(output_directory):
    cfg = gamd_config.Config()
    cfg.integrator.boost_type = "lower-total"
    steps = cfg.integrator.number_of_steps
    steps.conventional_md_prep = 20
    steps.conventional_md = 100
    steps.gamd_equilibration_prep = 20
    steps.gamd_equilibration = 100
    steps.gamd_production = TOTAL_STEPS - 200
    steps.averaging_window_interval = 20
    steps.compute_total_simulation_length()
    reporting = cfg.outputs.reporting
    reporting.energy_interval = CHUNK
    reporting.coordinates_interval = CHUNK
    reporting.restart_checkpoint_interval = CHUNK
    reporting.statistics_interval = CHUNK
    reporting.coordinates_file_type = "dcd"
    cfg.outputs.directory = str(output_directory)
    cfg.outputs.overwrite_output = True
    return cfg


def make_runner(cfg):
    """A Runner on the Reference platform, as gamdRunner would build it."""
    system, topology, positions = build_ligand_system(
        1, nonbonded_method=openmm.NonbondedForce.NoCutoff)
    steps = cfg.integrator.number_of_steps
    (first_group, second_group, integrator, first_type,
     second_type) = GamdIntegratorFactory.get_integrator(
        cfg.integrator.boost_type, system, cfg.temperature, cfg.integrator.dt,
        steps.conventional_md_prep, steps.conventional_md,
        steps.gamd_equilibration_prep, steps.gamd_equilibration,
        steps.total_simulation_length, steps.averaging_window_interval)
    integrator.setRandomNumberSeed(1)

    sim = GamdSimulation()
    sim.system = system
    sim.topology = topology
    sim.integrator = integrator
    sim.first_boost_group, sim.second_boost_group = first_group, second_group
    sim.first_boost_type, sim.second_boost_type = first_type, second_type
    sim.traj_reporter = app.DCDReporter
    sim.simulation = app.Simulation(
        topology, system, integrator,
        openmm.Platform.getPlatformByName("Reference"))
    sim.simulation.context.setPositions(positions * unit.nanometer)
    sim.simulation.context.setVelocitiesToTemperature(cfg.temperature, 1)
    return Runner(cfg, sim, False)


def fail_on_step_call(simulation, call_number):
    """Make simulation.step raise on its call_number-th call (1-based)."""
    original_step = simulation.step
    calls = []

    def step(n):
        calls.append(n)
        if len(calls) >= call_number:
            raise RuntimeError("simulated failure")
        return original_step(n)

    simulation.step = step


def corrupt_after_load(simulation, integrator, **globals_to_set):
    original_load = simulation.loadCheckpoint

    def load(filename):
        original_load(filename)
        for name, value in globals_to_set.items():
            integrator.setGlobalVariableByName(name, value)

    simulation.loadCheckpoint = load


def snapshot(directory):
    return {name: (directory / name).read_bytes()
            for name in sorted(os.listdir(directory))}


@pytest.fixture
def interrupted_run(tmp_path):
    """
    An output directory left by a run that died after 100 of 300 steps,
    as after a SLURM time limit.
    """
    out = tmp_path / "out"
    cfg = make_config(out)
    runner = make_runner(cfg)
    fail_on_step_call(runner.gamd_simulation.simulation,
                      INTERRUPT_AFTER_BATCHES)
    with pytest.raises(SystemExit):
        runner.run(restart=False)
    return out, cfg


def test_interrupted_run_leaves_a_mid_run_checkpoint(interrupted_run):
    out, cfg = interrupted_run
    runner = make_runner(cfg)
    runner.gamd_simulation.simulation.loadCheckpoint(
        str(out / RESTART_CHECKPOINT_FILENAME))
    assert runner.gamd_simulation.integrator.getGlobalVariableByName(
        "stepCount") == 100
    assert read_platform_info(str(out))["platform"] == "Reference"
    assert not (out / (RESTART_CHECKPOINT_FILENAME + ".tmp")).exists()


def test_restart_continues_and_backs_up_checkpoint(interrupted_run):
    out, cfg = interrupted_run
    original = (out / RESTART_CHECKPOINT_FILENAME).read_bytes()

    runner = make_runner(cfg)
    runner.run(restart=True)

    integrator = runner.gamd_simulation.integrator
    assert integrator.getGlobalVariableByName("stepCount") == TOTAL_STEPS
    assert (out / (RESTART_CHECKPOINT_FILENAME + ".bak")).read_bytes() \
        == original
    assert (out / RESTART_CHECKPOINT_FILENAME).read_bytes() != original


@pytest.mark.parametrize("corruption, message", [
    ({"stepCount": 38.2}, "stepCount"),
    ({"thermal_energy": -20.0}, "thermal_energy"),
    ({"stepCount": float("nan")}, "stepCount"),
])
def test_scrambled_restore_is_refused_and_nothing_is_written(
        interrupted_run, corruption, message):
    out, cfg = interrupted_run
    before = snapshot(out)

    runner = make_runner(cfg)
    simulation = runner.gamd_simulation.simulation
    corrupt_after_load(simulation, runner.gamd_simulation.integrator,
                       **corruption)
    with pytest.raises(CheckpointRestoreError) as excinfo:
        runner.run(restart=True)

    text = str(excinfo.value)
    assert message in text
    assert "different GPU" in text
    assert snapshot(out) == before
    assert simulation.reporters == []


def test_failure_in_first_batch_keeps_the_loaded_checkpoint(interrupted_run):
    out, cfg = interrupted_run
    original = (out / RESTART_CHECKPOINT_FILENAME).read_bytes()

    runner = make_runner(cfg)
    fail_on_step_call(runner.gamd_simulation.simulation, 1)
    with pytest.raises(SystemExit):
        runner.run(restart=True)

    assert (out / (RESTART_CHECKPOINT_FILENAME + ".bak")).read_bytes() \
        == original


def test_restart_warns_when_the_device_changed(interrupted_run):
    out, cfg = interrupted_run
    (out / PLATFORM_INFO_FILENAME).write_text(
        "platform=CUDA\nDeviceName=NVIDIA GeForce RTX 2080 Ti\n"
        "Precision=mixed\nopenmm_version=%s\n" % openmm.__version__)

    runner = make_runner(cfg)
    with pytest.warns(RuntimeWarning, match="RTX 2080 Ti"):
        runner.run(restart=True)
    # the record now names the platform that wrote the latest checkpoint
    assert read_platform_info(str(out))["platform"] == "Reference"


def test_platform_warning_rules():
    same = {"platform": "CUDA", "DeviceName": "RTX 4090", "DeviceIndex": "0",
            "Precision": "mixed", "openmm_version": "8.2"}
    other_index = dict(same, DeviceIndex="1")
    assert warn_if_platform_changed(None, same) is False
    assert warn_if_platform_changed(same, other_index) is False
    with pytest.warns(RuntimeWarning):
        assert warn_if_platform_changed(
            same, dict(same, DeviceName="RTX 2080 Ti")) is True


def test_check_accepts_a_consistent_state_and_uses_the_temperature(tmp_path):
    cfg = make_config(tmp_path)
    runner = make_runner(cfg)
    simulation = runner.gamd_simulation.simulation
    integrator = runner.gamd_simulation.integrator
    simulation.step(40)
    context = simulation.context

    check_restored_integrator_state(integrator, context, 40,
                                    cfg.temperature, "ckpt")
    check_restored_integrator_state(integrator, context, 40,
                                    cfg.temperature.value_in_unit(unit.kelvin),
                                    "ckpt")
    with pytest.raises(CheckpointRestoreError, match="stepCount"):
        check_restored_integrator_state(integrator, context, 60,
                                        cfg.temperature, "ckpt")
    with pytest.raises(CheckpointRestoreError, match="thermal_energy"):
        check_restored_integrator_state(integrator, context, 40,
                                        310.0 * unit.kelvin, "ckpt")


def test_save_checkpoint_replaces_the_file_atomically(tmp_path):
    runner = make_runner(make_config(tmp_path))
    filename = str(tmp_path / RESTART_CHECKPOINT_FILENAME)
    save_checkpoint(runner.gamd_simulation.simulation, filename)
    assert os.path.getsize(filename) > 0
    assert os.listdir(tmp_path) == [RESTART_CHECKPOINT_FILENAME]
