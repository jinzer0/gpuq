"""Scheduler daemon: lifecycle, single-instance lock, auto-start (PLAN §4, §12.1).

Public API used by the CLI (task E): ``ensure_running``, ``stop``, ``main``.

Wiring: the real engine / executors / GPU backends are built by the coordinator's
``gpuq.wiring.build_components(config) -> Components`` (imported lazily in ``main``). For tests
(and experiments) ``GPUQ_WIRING=package.module:function`` overrides it; the function receives
the ``Config`` and returns a ``gpuq.core.components.Components``.

Jobs run detached (shim, own session), so they keep running when the daemon exits.
"""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import fcntl
import importlib
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from gpuq import userunit
from gpuq.config import DEFAULT_CONFIG_PATH, Config, load_config
from gpuq.contracts import ipc
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.core.components import Components
from gpuq.core.handlers import Handlers
from gpuq.core.manager import JobManager
from gpuq.database import Database
from gpuq.ipc_server import IpcServer

log = logging.getLogger("gpuq.daemon")

LOCK_FD_ENV = "GPUQ_LOCK_FD"
CONFIG_CHECK_S = 2.0  # how often the daemon checks the config file for changes
WIRING_ENV = "GPUQ_WIRING"


# =========================================================================== lock helpers


def open_lock_file(config: Config) -> int:
    path = config.path(config.storage.lock_file)
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT, 0o600)


def try_lock(fd: int) -> bool:
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False


def socket_connectable(path: str, timeout_s: float = 1.0) -> bool:
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(path)
        return True
    except OSError:
        return False
    finally:
        s.close()


# =========================================================================== wiring


def load_components(config: Config) -> Components:
    spec = os.environ.get(WIRING_ENV)
    if spec:
        mod_name, _, fn_name = spec.partition(":")
        module = importlib.import_module(mod_name)
        return getattr(module, fn_name or "build_components")(config)
    try:
        wiring = importlib.import_module("gpuq.wiring")
    except ImportError as e:
        raise GpuqError(
            ErrorCode.CONFIG_ERROR,
            f"cannot import gpuq.wiring: {e}",
            hint=f"install the full gpuq package, or set {WIRING_ENV}=module:function",
        ) from e
    return wiring.build_components(config)


# =========================================================================== config reload


def _default_config_path() -> str:
    return os.path.expanduser(os.environ.get("GPUQ_CONFIG") or DEFAULT_CONFIG_PATH)


def _file_sig(path: str | None) -> tuple[int, int, int] | None:
    if not path:
        path = _default_config_path()
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino)


def _gpu_list(config: Config) -> str:
    return ", ".join(str(r) for r in config.managed_gpus()) or "(none)"


# =========================================================================== daemon


class Daemon:
    def __init__(
        self,
        config: Config,
        components: Components,
        clock: Callable[[], float] = time.time,
        lock_fd: int | None = None,
    ) -> None:
        self.config = config
        self.components = components
        self.clock = clock
        self._lock_fd = lock_fd
        self._owns_lock = lock_fd is None
        self.db: Database | None = None
        self.manager: JobManager | None = None
        self.ipc: IpcServer | None = None
        self.ready = threading.Event()
        self.stopped = threading.Event()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_async: asyncio.Event | None = None
        self._stop_requested = threading.Event()
        self._tick_thread: threading.Thread | None = None
        self.exit_code = 0
        self._config_sig = _file_sig(config.source_path)
        self._pending_sig: tuple[int, int, int] | None = None
        self._next_config_check = 0.0

    # ------------------------------------------------------------------ lock
    def acquire_lock(self) -> bool:
        if self._lock_fd is None:
            env_fd = os.environ.get(LOCK_FD_ENV)
            if env_fd and env_fd.isdigit():
                # inherited from ensure_running: it holds the flock for us
                self._lock_fd = int(env_fd)
                self._owns_lock = True
            else:
                fd = open_lock_file(self.config)
                # started as a systemd service: the starter still holds the flock for a moment
                wait_s = float(os.environ.get(userunit.LOCK_WAIT_ENV) or 0)
                deadline = time.monotonic() + wait_s
                while not try_lock(fd):
                    if time.monotonic() >= deadline:
                        os.close(fd)
                        return False
                    time.sleep(0.05)
                self._lock_fd = fd
                self._owns_lock = True
        with contextlib.suppress(OSError):
            os.ftruncate(self._lock_fd, 0)
            os.pwrite(self._lock_fd, f"{os.getpid()}\n".encode(), 0)
        return True

    def release_lock(self) -> None:
        if self._lock_fd is not None and self._owns_lock:
            with contextlib.suppress(OSError):
                os.close(self._lock_fd)
        self._lock_fd = None

    # ------------------------------------------------------------------ control
    def _on_signal(self, signum: int, _frame: object) -> None:
        log.info("received %s; stopping (jobs keep running)", signal.Signals(signum).name)
        self.request_stop()

    def request_stop(self) -> None:
        """Thread-safe: ask the daemon to exit (jobs keep running)."""
        self._stop_requested.set()
        loop, ev = self._loop, self._stop_async
        if loop is not None and ev is not None:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(ev.set)
        if self.manager is not None:
            self.manager.wake()

    def _tick_loop(self) -> None:
        mgr = self.manager
        assert mgr is not None
        interval = max(0.05, self.config.scheduler.poll_interval_s)
        while not self._stop_requested.is_set():
            self.maybe_reload_config()
            try:
                mgr.tick()
                mgr.last_tick_error = None
            except Exception as e:  # noqa: BLE001 - the loop must survive anything
                mgr.last_tick_error = f"{type(e).__name__}: {e}"
                log.exception("tick failed")
            mgr.wake_event.wait(interval)
            mgr.wake_event.clear()

    def maybe_reload_config(self, force: bool = False) -> bool:
        """Re-read the config file when it changed (checked every ``CONFIG_CHECK_S``).
        A change is applied once the file has been unchanged for one more check, so a file
        caught mid-write (e.g. truncated to empty) is never loaded. A broken file is reported
        (log, doctor) and the running config is kept. Returns True if a new config was applied."""
        now = time.monotonic()
        if not force and now < self._next_config_check:
            return False
        self._next_config_check = now + CONFIG_CHECK_S
        path = self.config.source_path or _default_config_path()
        sig = _file_sig(path)
        if sig == self._config_sig:
            self._pending_sig = None
            return False
        if sig != self._pending_sig:
            self._pending_sig = sig  # changed: wait until it stops changing
            return False
        self._pending_sig = None
        self._config_sig = sig
        mgr = self.manager
        assert mgr is not None
        try:
            new = load_config(path)
            if new.storage != self.config.storage:
                log.warning("config reload: storage paths changed; they apply after a restart")
                new = dataclasses.replace(new, storage=self.config.storage)
            components = load_components(new)
        except Exception as e:  # noqa: BLE001 - keep running on the old config
            msg = e.message if isinstance(e, GpuqError) else f"{type(e).__name__}: {e}"
            mgr.config_error = msg
            log.error("config reload failed, keeping the running config: %s", msg)
            return False
        mgr.apply_config(new, components)
        self.config = new
        log.info("config reloaded from %s: GPUs %s", path, _gpu_list(new))
        return True

    async def _serve(self) -> None:
        assert self.ipc is not None
        self._loop = asyncio.get_running_loop()
        self._stop_async = asyncio.Event()
        if self._stop_requested.is_set():
            self._stop_async.set()
        await self.ipc.start()
        self.ready.set()
        log.info(
            "daemon listening on %s (pid %d, cgroup %s)",
            self.ipc.socket_path,
            os.getpid(),
            userunit.current_unit(),
        )
        await self._stop_async.wait()
        await self.ipc.stop()

    def run(self, install_signals: bool = False) -> int:
        """Blocking foreground run. Returns the process exit code."""
        if not self.acquire_lock():
            log.error("another gpuq daemon holds the lock; exiting")
            self.exit_code = 2
            self.ready.set()
            self.stopped.set()
            return 2
        try:
            storage = self.config.storage
            db_path = self.components.store_path or str(self.config.path(storage.database))
            self.db = Database(db_path)
            self.manager = JobManager(self.config, self.components, self.db, self.clock)
            handlers = Handlers(self.manager, self.request_stop)
            self.ipc = IpcServer(
                str(self.config.path(storage.socket)),
                handlers,
                log_hint=str(self.config.path(storage.daemon_log)),
            )
            if install_signals and threading.current_thread() is threading.main_thread():
                for sig in (signal.SIGTERM, signal.SIGINT):
                    signal.signal(sig, self._on_signal)
            self._tick_thread = threading.Thread(
                target=self._tick_loop, name="gpuq-tick", daemon=True
            )
            self._tick_thread.start()
            asyncio.run(self._serve())
        except Exception:
            log.exception("daemon crashed")
            self.exit_code = 1
        finally:
            self._shutdown()
        return self.exit_code

    def _shutdown(self) -> None:
        self._stop_requested.set()
        if self.manager is not None:
            self.manager.shutdown()
        if self._tick_thread is not None:
            self._tick_thread.join(timeout=10)
        if self.db is not None:
            self.db.close()
        for b in self.components.backends.values():
            fn = getattr(b, "shutdown", None)
            if callable(fn):
                with contextlib.suppress(Exception):
                    fn()
        self.release_lock()
        self.ready.set()
        self.stopped.set()

    # ------------------------------------------------------------------ test helper
    def start_in_thread(self, timeout_s: float = 10.0) -> threading.Thread:
        """Run the daemon in a background thread (tests); waits until the socket is up."""
        t = threading.Thread(target=self.run, name="gpuq-daemon", daemon=True)
        t.start()
        if not self.ready.wait(timeout_s):
            raise TimeoutError("daemon did not become ready")
        return t


# =========================================================================== public API


def _socket_path(config: Config) -> str:
    return str(config.path(config.storage.socket))


def ensure_running(config: Config, timeout_s: float = 10.0) -> bool:
    """Start the daemon in the background if it is not running (flock-serialized) and wait
    until its socket accepts connections. Returns True if a daemon is reachable.

    The daemon is started as a transient systemd user service when possible (see
    ``gpuq.userunit``) so it survives the end of the session that started it; if that fails it
    falls back to a plain detached spawn that inherits the flock."""
    sock = _socket_path(config)
    deadline = time.monotonic() + timeout_s
    if socket_connectable(sock):
        return True
    use_unit = userunit.support()[0]
    fd = open_lock_file(config)
    try:
        while time.monotonic() < deadline:
            if socket_connectable(sock):
                return True
            if try_lock(fd):
                # nobody runs or is starting a daemon: we start it
                if socket_connectable(sock):
                    return True
                if use_unit:
                    ok = _start_unit(config)
                    os.close(fd)  # the service takes the flock itself (it waits for it)
                    fd = -1
                    if ok:
                        return _wait_socket(sock, deadline, None)
                    log.warning(
                        "starting the daemon as a systemd user service failed; starting it plainly"
                    )
                    use_unit = False
                    fd = open_lock_file(config)
                    continue
                proc = _spawn(config, fd)
                os.close(fd)  # the child's copy keeps the flock
                fd = -1
                return _wait_socket(sock, deadline, proc)
            time.sleep(0.05)  # another starter (or the daemon) holds the lock: wait for it
        return socket_connectable(sock)
    finally:
        if fd >= 0:
            os.close(fd)


def _wait_socket(sock: str, deadline: float, proc: subprocess.Popen | None) -> bool:
    while time.monotonic() < deadline:
        if socket_connectable(sock):
            return True
        if proc is not None and proc.poll() is not None:
            return False
        time.sleep(0.05)
    return False


def _daemon_env(config: Config) -> dict[str, str]:
    env = dict(os.environ)
    if config.source_path and "GPUQ_CONFIG" not in env:
        env["GPUQ_CONFIG"] = config.source_path
    return env


def _log_path(config: Config) -> str:
    log_path = config.path(config.storage.daemon_log)
    log_path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    return str(log_path)


def unit_argv(config: Config) -> list[str]:
    env = _daemon_env(config)
    env[userunit.LOCK_WAIT_ENV] = "15"
    env.pop(LOCK_FD_ENV, None)
    return userunit.wrap(
        [sys.executable, "-m", "gpuq.daemon"],
        "gpuq-daemon",
        env,
        _log_path(config),
        os.path.expanduser("~"),
    )


def _start_unit(config: Config) -> bool:
    """Run the daemon as a transient user service; True once systemd has exec'd it."""
    try:
        cp = subprocess.run(
            unit_argv(config),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=15,
            env=userunit.client_env(os.environ),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        log.warning("systemd-run failed: %s", e)
        return False
    if cp.returncode != 0:
        log.warning("systemd-run exited %d: %s", cp.returncode, cp.stderr.strip()[:500])
        return False
    return True


def _spawn(config: Config, lock_fd: int) -> subprocess.Popen:
    env = _daemon_env(config)
    env[LOCK_FD_ENV] = str(lock_fd)
    with open(_log_path(config), "ab") as logf:
        return subprocess.Popen(
            [sys.executable, "-m", "gpuq.daemon"],
            stdin=subprocess.DEVNULL,
            stdout=logf,
            stderr=logf,
            start_new_session=True,
            env=env,
            pass_fds=(lock_fd,),
            close_fds=True,
        )


def request(config: Config, cmd: str, args: dict | None = None, timeout_s: float = 10.0) -> dict:
    """Minimal blocking request helper (final ``data`` of a non-streaming command)."""
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.settimeout(timeout_s)
    try:
        s.connect(_socket_path(config))
        ipc.send(s, ipc.make_request(cmd, args))
        last: dict = {}
        for msg in ipc.iter_messages(s):
            if msg.get("done"):
                last = msg
                break
        return ipc.raise_if_error(last)
    finally:
        s.close()


def stop(config: Config, timeout_s: float = 30.0) -> bool:
    """Ask a running daemon to exit (jobs keep running). True if it stopped."""
    sock = _socket_path(config)
    if not socket_connectable(sock):
        return True
    try:
        request(config, "daemon_stop", timeout_s=min(timeout_s, 10.0))
    except (GpuqError, OSError):
        pass
    deadline = time.monotonic() + timeout_s
    fd = open_lock_file(config)
    try:
        while time.monotonic() < deadline:
            if try_lock(fd):  # the daemon released its flock: it is gone
                return True
            time.sleep(0.05)
        return False
    finally:
        os.close(fd)


def main() -> None:
    """Foreground entry point: ``python -m gpuq.daemon`` (used by ensure_running)."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        config = load_config()
        components = load_components(config)
    except GpuqError as e:
        log.error("startup failed: %s (%s)", e.message, e.hint)
        sys.exit(3)
    sys.exit(Daemon(config, components).run(install_signals=True))


if __name__ == "__main__":
    main()
