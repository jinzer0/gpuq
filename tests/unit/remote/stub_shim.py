"""Stub shim following the shim CLI contract (src/gpuq/contracts/jobdir.py).

``python3 stub_shim.py <job_dir>``: reads spec.json, detaches (double fork + setsid), spawns
the job as a session leader, writes meta.json, and the invoking process exits 0 once
meta.json exists (non-zero + exit.json with ``error`` if the job could not be spawned).
The detached process waits for the job and writes exit.json.
"""

import os
import subprocess
import sys
import time

from gpuq.contracts import jobdir


def _run(job_dir: str, spec) -> None:
    env = dict(spec.env)
    env.update(
        {
            jobdir.JOB_ID_ENV: str(spec.job_id),
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": ",".join(str(i) for i in spec.gpu_indices),
            "PYTHONUNBUFFERED": "1",
        }
    )
    try:
        out = open(os.path.join(job_dir, jobdir.STDOUT_FILE), "ab")
        err = open(os.path.join(job_dir, jobdir.STDERR_FILE), "ab")
        proc = subprocess.Popen(
            spec.command,
            cwd=spec.cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=err,
            start_new_session=True,
        )
    except OSError as e:
        rec = jobdir.ExitRecord(spec.job_id, None, None, jobdir.now(), error=f"spawn failed: {e}")
        jobdir.write_json_atomic(os.path.join(job_dir, jobdir.EXIT_FILE), rec)
        os._exit(1)
    meta = jobdir.JobMeta(
        job_id=spec.job_id,
        pid=proc.pid,
        pid_start_time=jobdir.proc_start_time(proc.pid),
        shim_pid=os.getpid(),
        shim_start_time=jobdir.proc_start_time(os.getpid()),
        boot_id=jobdir.boot_id(),
        launched_at=jobdir.now(),
        gpu_indices=list(spec.gpu_indices),
    )
    jobdir.write_json_atomic(os.path.join(job_dir, jobdir.META_FILE), meta)
    rc = proc.wait()
    rec = jobdir.ExitRecord(
        spec.job_id,
        rc if rc >= 0 else None,
        -rc if rc < 0 else None,
        jobdir.now(),
    )
    jobdir.write_json_atomic(os.path.join(job_dir, jobdir.EXIT_FILE), rec)
    os._exit(0)


def main() -> int:
    job_dir = sys.argv[1]
    spec = jobdir.read_spec(job_dir)
    if spec is None:
        print("spec.json missing", file=sys.stderr)
        return 2
    pid = os.fork()
    if pid:
        os.waitpid(pid, 0)
        deadline = time.time() + 15
        while time.time() < deadline:
            if os.path.exists(os.path.join(job_dir, jobdir.META_FILE)):
                return 0
            if os.path.exists(os.path.join(job_dir, jobdir.EXIT_FILE)):
                print("job could not be spawned", file=sys.stderr)
                return 1
            time.sleep(0.01)
        return 1
    os.setsid()
    if os.fork():
        os._exit(0)
    devnull = os.open(os.devnull, os.O_RDWR)
    for fd in (0, 1, 2):
        os.dup2(devnull, fd)
    _run(job_dir, spec)
    return 0


if __name__ == "__main__":
    sys.exit(main())
