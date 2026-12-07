# gpuq 계약 (Worker 브리핑)

기능 명세는 `docs/PLAN-1.md`(FROZEN), 분할은 `docs/IMPL-PLAN.md`. 이 문서는 작업 간 **경계**만 설명한다. 정확한 정의는 소스가 기준이다.

## 규칙

- `src/gpuq/contracts/*`, `src/gpuq/config.py`, `tests/fakes.py`, `tests/conftest.py`, `pyproject.toml`은 **coordinator 소유**. import만 하고 수정하지 않는다. 의존성 추가가 필요하면 보고에 적는다.
- 다른 작업의 모듈을 import하지 않는다. 필요한 상대는 `contracts.protocols`의 Protocol과 `tests/fakes.py`로 대체한다.
- 계약 문제는 우회하지 말고 최종 보고의 "계약 변경 요청"에 적는다.

## 모듈 요약

| 모듈 | 내용 |
|---|---|
| `contracts/models.py` | `JobState`(+전이표 `ALLOWED_TRANSITIONS`), `GpuRef`(`host:index`), `GpuSnapshot`, `ProcInfo`, `JobSpec`, `Job`, `Reservation`, `compute_reserved_mib`, 스케줄러 입출력(`SchedulerInput/Output`, `Placement`, `Drain`, `StartupInfo`, `StateChange`, `Explanation`), 실행기 입출력(`LaunchResult`, `ExecStatus`, `LogChunk`) |
| `contracts/protocols.py` | `Engine.plan()`, `GpuBackend.snapshot()`, `Executor`(launch/status/cancel/read_logs/attribute_processes/cleanup) |
| `contracts/errors.py` | `ErrorCode`, `ExitCode`(0~5), `GpuqError(code, message, hint)`, `exit_code_for` |
| `contracts/units.py` | `parse_mib`("40G"/"40GiB"/… → MiB, 단위 없는 숫자 거부), `format_mib`, `parse_duration`, `format_duration`, `iso_utc` |
| `contracts/ipc.py` | CLI↔데몬 프로토콜: 줄 단위 JSON 프레이밍, 명령 목록, 명령별 args/data TypedDict, `make_*`/`send`/`iter_messages`/`raise_if_error` |
| `contracts/jobdir.py` | **stdlib 전용**. 작업 디렉터리 구조(spec/meta/exit/stdout/stderr), `ShimSpec`/`JobMeta`/`ExitRecord`, 원자적 쓰기, `format_version` 처리, `/proc` 헬퍼(`boot_id`, `proc_start_time`, `proc_session_id`, `proc_alive`), **shim CLI 계약** |
| `contracts/secrets.py` | 비밀 변수 판정과 `mask_env` |
| `config.py` | `Config`(hosts/projects/scheduler/memory/monitoring/storage), `load_config`, `config_from_dict`, `Config.project_hosts(project)` |
| `daemon.py` | **D 소유**. 현재는 시그니처 스텁(`ensure_running`, `stop`, `main`). E는 이 이름으로만 호출한다 |

## 핵심 의미 규칙

- 메모리는 정수 MiB. `Reserved = ceil(Peak × (1 + margin))` — `compute_reserved_mib`.
- `Job.reserved_mib_per_gpu`가 스케줄링에 쓰는 **최종 예약량**(OOM 재시도 시 D가 ×1.25 반영).
- `Effective Free = max(0, free − Σ max(0, reserved − current) − safety_buffer[host])`. `attribution_reliable=False`인 예약은 current를 0으로 본다(보수적).
- `GpuSnapshot.ok=False`인 GPU에는 절대 배치하지 않는다.
- `ExecStatus.state`: `running` / `exited` / `gone`(재부팅 등 확실히 종료 → 예약 해제 가능) / `unknown`(**예약 유지**).
- 엔진은 IO와 시계 호출 없이 `inp.now`만 사용하며 결정적이어야 한다.
- IPC 응답의 env는 항상 `mask_env` 적용. 타임스탬프는 ISO 문자열(`_at`), 기간은 초(`_s`), 메모리는 `_mib`.
- 실행 환경 변수: shim이 `GPUQ_JOB_ID`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES`, `PYTHONUNBUFFERED=1`을 강제한다.

## 테스트

- `uv run pytest <경로>` / `uv run ruff check src tests` / `uv run ruff format src tests`.
- `tests/conftest.py`의 `config` fixture는 저장 경로를 임시 디렉터리로 돌린다. 실제 `~/.local/share/gpuq`를 건드리지 않는다.
- 공용 Fake: `FakeClock`, `FakeGpuBackend`, `FakeExecutor`, `FakeEngine`, `make_job`, `make_snapshot`.
