"""Pure-function tests: envpolicy and logs."""

from __future__ import annotations

from pathlib import Path

from gpuq.executor.envpolicy import build_launch_env, capture_env, mask_env
from gpuq.executor.logs import MAX_LINE_CHARS, read_log

# --------------------------------------------------------------------------- envpolicy


def test_capture_env_drops_gpu_and_gpuq_vars():
    env = {
        "PATH": "/usr/bin",
        "HF_TOKEN": "s3cret",
        "CUDA_VISIBLE_DEVICES": "0,3",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "GPUQ_JOB_ID": "5",
        "GPUQ_SOCKET": "/x",
        "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
        "HIP_VISIBLE_DEVICES": "0",
        "ROCR_VISIBLE_DEVICES": "0",
        "GPU_DEVICE_ORDINAL": "0",
        "FOO": "bar",
    }
    assert capture_env(env) == {"PATH": "/usr/bin", "HF_TOKEN": "s3cret", "FOO": "bar"}


def test_build_launch_env_forces_vars_and_overrides_user_values():
    captured = {
        "FOO": "bar",
        "CUDA_VISIBLE_DEVICES": "0,3,5",
        "NVIDIA_VISIBLE_DEVICES": "all",
        "CUDA_DEVICE_ORDER": "FASTEST_FIRST",
        "PYTHONUNBUFFERED": "0",
        "GPU_DEVICE_ORDINAL": "0",
    }
    env = build_launch_env(captured, 42, [1, 2])
    assert env == {
        "FOO": "bar",
        "GPUQ_JOB_ID": "42",
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        "CUDA_VISIBLE_DEVICES": "1,2",
        "PYTHONUNBUFFERED": "1",
    }


def test_mask_env_reexport():
    assert mask_env({"HF_TOKEN": "x", "A": "b"}) == {"HF_TOKEN": "***", "A": "b"}


# --------------------------------------------------------------------------- logs


def _w(tmp_path: Path, data: bytes, name: str = "stdout") -> str:
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_tail_returns_last_lines_with_note(tmp_path):
    n = 1290
    path = _w(tmp_path, "".join(f"line {i}\n" for i in range(n)).encode())
    chunk = read_log(path, tail=50, job_id=7)
    assert list(chunk.lines) == [f"line {i}" for i in range(n - 50, n)]
    assert chunk.truncated_lines == 1240
    assert chunk.note == "... 1,240 more lines (gpuq logs 7 --tail 2000)"
    assert chunk.file_truncated is False


def test_tail_across_many_blocks(tmp_path, monkeypatch):
    import gpuq.executor.logs as logs

    monkeypatch.setattr(logs, "BLOCK", 64)
    n = 500
    path = _w(tmp_path, "".join(f"row-{i:05d}\n" for i in range(n)).encode())
    chunk = read_log(path, tail=17)
    assert list(chunk.lines) == [f"row-{i:05d}" for i in range(n - 17, n)]
    assert chunk.truncated_lines == n - 17


def test_tail_whole_small_file_has_no_note(tmp_path):
    path = _w(tmp_path, b"a\nb\nc")  # last line has no newline
    chunk = read_log(path, tail=50)
    assert chunk.lines == ("a", "b", "c")
    assert chunk.note is None and chunk.truncated_lines == 0


def test_tail_none_returns_everything(tmp_path):
    path = _w(tmp_path, b"a\nb\nc\n")
    assert read_log(path, tail=None).lines == ("a", "b", "c")


def test_stderr_note_mentions_stream(tmp_path):
    path = _w(tmp_path, b"x\n" * 100, "stderr")
    chunk = read_log(path, tail=10, job_id=3, stream="stderr")
    assert chunk.note == "... 90 more lines (gpuq logs 3 --tail 2000 --stderr)"


def test_missing_file_is_empty(tmp_path):
    chunk = read_log(tmp_path / "nope")
    assert chunk.lines == () and chunk.note is None


def test_carriage_return_progress_bars_collapse(tmp_path):
    data = b"start\n 10%\r 50%\r100%\ndone\r\nlast\rfinal\r\n"
    path = _w(tmp_path, data)
    assert read_log(path).lines == ("start", "100%", "done", "final")
    raw = read_log(path, raw=True).lines
    assert raw[1] == " 10%\r 50%\r100%"
    assert raw[2] == "done"  # \r\n is a plain line end


def test_long_lines_are_cut_unless_raw(tmp_path):
    path = _w(tmp_path, b"x" * 5000 + b"\nshort\n")
    cut = read_log(path).lines
    assert cut[0].startswith("x" * MAX_LINE_CHARS)
    assert "3000 more chars cut" in cut[0]
    assert cut[1] == "short"
    assert len(read_log(path, raw=True).lines[0]) == 5000


def test_grep_substring_with_tail_and_note(tmp_path):
    lines = [f"epoch {i} loss={i}" if i % 10 == 0 else f"noise {i}" for i in range(200)]
    path = _w(tmp_path, ("\n".join(lines) + "\n").encode())
    chunk = read_log(path, tail=5, grep="loss=", job_id=9)
    assert list(chunk.lines) == [f"epoch {i} loss={i}" for i in range(150, 200, 10)]
    assert chunk.truncated_lines == 15
    assert chunk.note == "... 15 more matching lines (gpuq logs 9 --tail 2000)"


def test_grep_matches_collapsed_text(tmp_path):
    path = _w(tmp_path, b"foo\rbar\n")
    assert read_log(path, grep="foo").lines == ()
    assert read_log(path, grep="bar").lines == ("bar",)
    assert read_log(path, grep="foo", raw=True).lines == ("foo\rbar",)


def test_file_truncated_marker(tmp_path):
    path = _w(tmp_path, b"tail\n")
    Path(path + ".truncated").write_text("123")
    chunk = read_log(path)
    assert chunk.file_truncated is True
    assert chunk.lines == ("tail",)
    assert "size cap" in (chunk.note or "")


def test_invalid_utf8_is_replaced(tmp_path):
    path = _w(tmp_path, b"ok \xff\xfe bytes\n")
    assert "ok" in read_log(path).lines[0]
