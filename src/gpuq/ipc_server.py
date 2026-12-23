"""asyncio Unix-socket server speaking ``gpuq.contracts.ipc`` (JSON lines, one request per
connection, optional stream events, exactly one final line).

Handlers are synchronous and run in worker threads (``Handlers.dispatch``); a streaming
handler returns a generator that this server pumps in a separate thread pool, so a long
``wait`` never starves normal requests."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import os
import stat
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from gpuq.contracts import ipc
from gpuq.contracts.errors import ErrorCode, GpuqError
from gpuq.core.handlers import Ctx, Handlers

log = logging.getLogger("gpuq.ipc")

REQUEST_TIMEOUT_S = 30.0


class IpcServer:
    def __init__(
        self,
        socket_path: str,
        handlers: Handlers,
        *,
        workers: int = 32,
        stream_workers: int = 256,
        log_hint: str | None = None,
    ) -> None:
        self.socket_path = socket_path
        self.handlers = handlers
        self.log_hint = log_hint
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gpuq-ipc")
        self._stream_pool = ThreadPoolExecutor(
            max_workers=stream_workers, thread_name_prefix="gpuq-stream"
        )
        self._server: asyncio.AbstractServer | None = None
        self._tasks: set[asyncio.Task[None]] = set()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        parent = os.path.dirname(self.socket_path) or "."
        os.makedirs(parent, mode=0o700, exist_ok=True)
        with contextlib.suppress(FileNotFoundError):
            # We hold the daemon lock, so any existing socket file is stale.
            if stat.S_ISSOCK(os.stat(self.socket_path).st_mode):
                os.unlink(self.socket_path)
        old_umask = os.umask(0o177)
        try:
            self._server = await asyncio.start_unix_server(
                self._client, path=self.socket_path, limit=ipc.MAX_LINE_BYTES, backlog=1024
            )
        finally:
            os.umask(old_umask)
        os.chmod(self.socket_path, 0o600)

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
        # Cancel open connections (e.g. a long `gpuq wait`) *before* wait_closed(): since
        # Python 3.12 it waits for every connection, so a waiting client would block shutdown.
        for t in list(self._tasks):
            t.cancel()
        if self._tasks:
            await asyncio.gather(*self._tasks, return_exceptions=True)
        if self._server is not None:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._server.wait_closed(), 5.0)
        with contextlib.suppress(FileNotFoundError):
            os.unlink(self.socket_path)
        self._pool.shutdown(wait=False, cancel_futures=True)
        self._stream_pool.shutdown(wait=False, cancel_futures=True)

    # ------------------------------------------------------------------ connection
    def _internal(self) -> GpuqError:
        where = f" (see {self.log_hint})" if self.log_hint else ""
        return GpuqError(
            ErrorCode.INTERNAL,
            f"internal daemon error{where}",
            hint="retry; if it persists run: gpuq doctor",
        )

    async def _client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._tasks.add(task)
        try:
            await self._serve_one(reader, writer)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            log.exception("unhandled error in client connection")
        finally:
            if task is not None:
                self._tasks.discard(task)
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()

    @staticmethod
    async def _send(writer: asyncio.StreamWriter, msg: dict[str, Any]) -> bool:
        try:
            writer.write(ipc.encode(msg))
            await writer.drain()
            return True
        except (ConnectionError, OSError):
            return False

    async def _serve_one(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        loop = asyncio.get_running_loop()
        try:
            line = await asyncio.wait_for(reader.readline(), REQUEST_TIMEOUT_S)
        except (TimeoutError, ValueError, asyncio.LimitOverrunError):
            await self._send(
                writer, ipc.make_error(GpuqError(ErrorCode.PROTOCOL_ERROR, "no valid request line"))
            )
            return
        if not line.strip():
            return
        ctx = Ctx()
        try:
            req = ipc.decode(line)
            cmd = req.get("cmd")
            args = req.get("args")
            if not isinstance(cmd, str):
                raise GpuqError(ErrorCode.PROTOCOL_ERROR, "request has no 'cmd'")
            result = await loop.run_in_executor(self._pool, self.handlers.dispatch, cmd, args, ctx)
            if isinstance(result, dict):
                await self._send(writer, ipc.make_ok(result))
            else:
                await self._pump(loop, reader, writer, result, ctx)
        except GpuqError as e:
            await self._send(writer, ipc.make_error(e))
        except Exception:  # noqa: BLE001 - never leak details/secrets to the client
            log.exception("handler crashed")
            await self._send(writer, ipc.make_error(self._internal()))
        for fn in ctx.after_response:
            with contextlib.suppress(Exception):
                fn()

    async def _pump(
        self,
        loop: asyncio.AbstractEventLoop,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        gen: Any,
        ctx: Ctx,
    ) -> None:
        """Drive a streaming generator; stop it when the client goes away."""

        def step() -> tuple[bool, dict[str, Any] | None]:
            try:
                return True, next(gen)
            except StopIteration as stop:
                return False, stop.value or {}

        watcher = asyncio.ensure_future(reader.read(1))
        watcher.add_done_callback(lambda _f: ctx.cancelled.set())
        try:
            while True:
                more, value = await loop.run_in_executor(self._stream_pool, step)
                if not more:
                    await self._send(writer, ipc.make_ok(value))
                    return
                if not await self._send(writer, ipc.make_event(value or {})):
                    ctx.cancelled.set()
                    return
        except GpuqError as e:
            await self._send(writer, ipc.make_error(e))
        except Exception:  # noqa: BLE001
            log.exception("stream handler crashed")
            await self._send(writer, ipc.make_error(self._internal()))
        finally:
            ctx.cancelled.set()
            watcher.cancel()
            with contextlib.suppress(Exception):
                gen.close()
