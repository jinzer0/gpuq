"""Smoke tests for the shared contracts (coordinator-owned)."""

import os

import pytest
from fakes import FakeEngine, make_job, make_snapshot

from gpuq.contracts import ipc, jobdir
from gpuq.contracts.errors import ErrorCode, ExitCode, GpuqError, exit_code_for
from gpuq.contracts.models import (
    ALLOWED_TRANSITIONS,
    GpuRef,
    JobState,
    SchedulerInput,
    can_transition,
    compute_reserved_mib,
)
from gpuq.contracts.secrets import mask_env
from gpuq.contracts.units import format_duration, format_mib, parse_duration, parse_mib


def test_every_state_has_transitions():
    assert set(ALLOWED_TRANSITIONS) == set(JobState)
    assert can_transition(JobState.PENDING, JobState.RESERVED)
    assert not can_transition(JobState.COMPLETED, JobState.PENDING)


@pytest.mark.parametrize("text", ["40G", "40g", "40GB", "40GiB", "40 G", " 40gib "])
def test_parse_mib_lenient(text):
    assert parse_mib(text) == 40960


def test_parse_mib_rejects_bare_number():
    with pytest.raises(GpuqError) as e:
        parse_mib("40")
    assert e.value.code == ErrorCode.INVALID_VRAM and e.value.hint


def test_units_misc():
    assert parse_mib("1.5T") == 1572864 and parse_mib("512M") == 512
    assert format_mib(40960) == "40.0G" and format_mib(512) == "512M"
    assert parse_duration("1h30m") == 5400 and parse_duration("6h") == 21600
    assert format_duration(8000) == "2h13m"
    with pytest.raises(GpuqError):
        parse_duration("10")


def test_reserved():
    assert compute_reserved_mib(40960, 0.10) == 45056


def test_gpuref():
    assert str(GpuRef("local", 1)) == "local:1"
    assert GpuRef.parse("rtx5090:0") == GpuRef("rtx5090", 0)


def test_exit_codes():
    assert exit_code_for(ErrorCode.JOB_NOT_FOUND) == ExitCode.NOT_FOUND
    assert exit_code_for(ErrorCode.MISSING_COMMAND) == ExitCode.USAGE
    assert exit_code_for(ErrorCode.DAEMON_UNAVAILABLE) == ExitCode.UNAVAILABLE


def test_ipc_roundtrip():
    msg = ipc.decode(ipc.encode(ipc.make_request("show", {"job_id": 3})))
    assert msg["cmd"] == "show"
    err = GpuqError(ErrorCode.JOB_NOT_FOUND, "no job 3", hint="gpuq jobs")
    with pytest.raises(GpuqError) as e:
        ipc.raise_if_error(ipc.decode(ipc.encode(ipc.make_error(err))))
    assert e.value.code == ErrorCode.JOB_NOT_FOUND
    assert "submit" in ipc.COMMANDS


def test_mask_env():
    assert mask_env({"HF_TOKEN": "x", "PATH": "/bin", "api_key": "y"}) == {
        "HF_TOKEN": "***",
        "PATH": "/bin",
        "api_key": "***",
    }


def test_jobdir_roundtrip(tmp_path):
    d = str(tmp_path)
    meta = jobdir.JobMeta(
        1,
        os.getpid(),
        jobdir.proc_start_time(os.getpid()),
        os.getpid(),
        None,
        jobdir.boot_id(),
        0.0,
        [1],
    )
    jobdir.write_json_atomic(os.path.join(d, jobdir.META_FILE), meta)
    assert jobdir.read_meta(d) == meta
    assert jobdir.proc_alive(os.getpid(), meta.pid_start_time)
    assert jobdir.proc_session_id(os.getpid()) is not None
    jobdir.write_json_atomic(os.path.join(d, jobdir.EXIT_FILE), {"format_version": 99})
    with pytest.raises(jobdir.UnknownFormatVersion):
        jobdir.read_exit(d)


def test_config_defaults(config):
    assert [str(r) for r in config.managed_gpus()] == ["local:1", "local:2", "rtx5090:0"]
    assert config.project_hosts("remote-ok") == {"local", "rtx5090"}
    assert config.project_hosts("other") == {"local"}


def test_fake_engine_places(config):
    inp = SchedulerInput(
        now=0.0,
        gpus=(make_snapshot(index=1, used_mib=170_000), make_snapshot(index=2)),
        safety_buffer_mib={"local": 2048},
        active_reservations=(),
        waiting_jobs=(make_job(job_id=1, peak_mib=40960),),
        dependency_states={},
        dependency_hosts={},
        project_hosts={"proj": frozenset({"local"})},
    )
    out = FakeEngine().plan(inp)
    assert out.placements[0].gpus == (GpuRef("local", 2),)
