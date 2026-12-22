# gpuq 구현 계획 (Implementation Plan)

기준 문서: `docs/PLAN-1.md` (rev.2, FROZEN). 이 문서는 **어떻게 나눠서 만들지**만 다룬다. 기능 명세는 PLAN-1.md가 기준이다.

## 0. 역할과 워크플로

| 역할 | 담당 | 모델 |
|---|---|---|
| Coordinator | 계약(인터페이스) 작성, 작업 분배, 병합, 통합, 최종 검토 | 현재 세션 (Opus 5.5, high) |
| Worker ×5 | 작업 A~E를 각각 독립 구현 + 테스트 | Sonnet 5.5, effort high |

```text
Step 0  Coordinator: Phase 0 + 골격/계약 작성 → main에 커밋 (기준점)
Step 1  Worker A~E 병렬 실행 (각자 git worktree, 브랜치 task/a ~ task/e)
Step 2  Coordinator: 작업별 diff 검토 → 수정 요청 또는 병합 (순서: A → D → B → C → E)
Step 3  Coordinator: 통합 (데몬 배선, E2E 테스트, 실제 GPU smoke test)
Step 4  Coordinator: 최종 검토, README, 성공 기준 점검
```

### 0.1 독립성 원칙

- 작업들이 서로 기다리지 않도록 **Step 0에서 coordinator가 공용 계약을 먼저 고정**한다. Worker는 계약 파일을 import만 하고 **수정하지 않는다.**
- 각 Worker는 **자기 소유 파일만** 만들고 고친다(§2의 소유 목록). 다른 작업의 모듈이 필요하면 계약의 Protocol과 테스트용 Fake로 대체한다.
- 계약에 문제가 있으면 Worker는 우회 구현하지 말고 최종 보고에 "계약 변경 요청"으로 적는다. Coordinator가 판단해 계약을 고치고 필요한 작업에 반영한다.
- 실제 GPU, 실제 SSH, 실제 데몬 실행은 Worker 단계에서 **금지**한다(테스트는 Fake/Mock과 임시 디렉터리만). 실제 자원 테스트는 Step 3에서 coordinator가 허용된 GPU에서만 수행한다.

---

## 1. Step 0 — Coordinator 선행 작업

### 1.1 Phase 0 (PLAN §20)

- [ ] `scripts/baseline_log.sh`: 로컬 GPU 1·2와 rtx5090의 nvidia-smi 사용량을 1분 간격으로 CSV에 기록, 백그라운드로 시작
- [ ] vLLM 메모리 동작 확인: 설치 버전은 `vllm 0.26.0` (research env). `gpu_memory_utilization` 의미, 기동 시 메모리 측정 방식 확인 → PLAN §7.2, §8.6 가정 검증 결과를 이 문서 부록에 기록
- [ ] rtx5090 환경 확인: gpuq-agent 설치 경로(`~/.local/bin`), Python 3.12, 작업 디렉터리 권한

### 1.2 골격과 계약 (Worker 시작 전 main에 커밋)

```text
pyproject.toml            # uv, requires-python >=3.11, deps: typer rich nvidia-ml-py ortools pyyaml; dev: pytest ruff
src/gpuq/__init__.py      # __version__, SCHEMA_VERSION, FORMAT_VERSION
src/gpuq/contracts/
├── models.py             # 아래 1.3의 데이터 타입
├── errors.py             # ErrorCode enum, GpuqError(code, message, hint), EXIT_CODES
├── units.py              # parse_mib("40G"), parse_duration("6h"), format_mib(), format_duration()
├── protocols.py          # GpuBackend, Executor, Store, Engine Protocol
├── ipc.py                # 요청/응답 메시지 스키마 (JSON lines) + 명령 목록
└── jobdir.py             # 작업 디렉터리 파일 형식 상수와 meta 스키마 (stdlib만 사용)
src/gpuq/config.py        # Config dataclass + YAML 로더 + 기본값 (PLAN §17)
configs/example.yaml  configs/projects.example.yaml
tests/conftest.py         # 공용 fixture: tmp config, FakeGpuBackend, FakeClock
tests/fakes.py            # Protocol별 Fake 구현 (Worker가 공용으로 사용)
docs/contracts.md         # 계약 설명서 (Worker 브리핑용)
```

### 1.3 계약 상세 (요지)

- **models.py**
  - `JobState` enum (PLAN §11의 10개) + `ALLOWED_TRANSITIONS` 표 + `TERMINAL_STATES`
  - `GpuRef(host: str, index: int, uuid: str | None)` — 표기 `host:index`
  - `GpuSnapshot(ref, model, total_mib, used_mib, free_mib, processes: list[ProcInfo], ok: bool, ts)`
  - `ProcInfo(pid, start_time, used_mib, job_id: int | None)`
  - `JobSpec`(제출 내용: command, cwd, env, project, name, gpus, vram_mib, margin, host, after_ok, urgent, retry_policy, idempotency_key, profile_key, git_head, git_dirty)
  - `Job`(JobSpec + id, state, flags, timestamps, assigned GPUs, reservations, retry_count, observed_peak_mib, exit_code)
  - `Reservation(job_id, gpu: GpuRef, reserved_mib, current_mib, peak_mib)`
  - `SchedulerInput`(GPU 스냅샷들, 실행 중 작업과 예약, 대기 작업, 프로젝트 원격 허용, drain/stagger 상태, now)
  - `Placement(job_id, gpus: list[GpuRef], reserved_mib_per_gpu)` / `SchedulerOutput(placements, drains, explanations: dict[job_id, Explanation])`
  - `Explanation` — `gpuq explain`에 쓰는 구조화된 대기 이유 (GPU별 부족량, 원격 불가 사유, drain 정보)
- **protocols.py**
  - `GpuBackend.snapshot(host) -> list[GpuSnapshot]`
  - `Executor.launch(job, gpus) / status(job) / cancel(job) / read_logs(job, ...) / cleanup(job)`; `ExecStatus(running, exit_code, uncertain, reason)`
  - `Engine.plan(SchedulerInput) -> SchedulerOutput` (순수 함수, IO 없음)
  - `Store` — 작업/예약/이벤트/프로파일 CRUD와 트랜잭션 컨텍스트
- **ipc.py**: 요청 `{"v":1, "cmd":"submit", "args":{...}}`, 응답 `{"v":1, "ok":true, "data":{...}}` 또는 `{"ok":false, "error":{"code","message","hint"}}`. 명령: submit, status, queue, jobs, show, logs, wait, cancel, retry, urgent, explain, history, profiles, doctor, daemon_status. `wait`/`status --watch`는 NDJSON 스트림.
- **jobdir.py**: `jobs/<id>/{meta.json, stdout, stderr, exit_code, format_version}`; meta 필드(pid, start_time, sid, boot_id, launched_at, gpus, format_version). 원자적 쓰기 헬퍼(임시 파일 + rename). **stdlib만** 사용(원격 agent가 그대로 복사해 씀).
- **shim CLI 계약**: `python3 shim.py --job-dir DIR --job-id ID --gpus 1,2 --cwd PATH --env-file FILE --log-max-bytes N -- COMMAND...`. 즉시 분리(setsid)되어 반환하고, meta.json을 쓴 뒤 작업을 실행, 종료 시 exit_code를 원자적으로 기록한다. B가 구현하고, C(원격 agent)와 D(데몬)는 이 CLI만 사용한다.
- **errors.py**: PLAN §13A.4의 종료 코드 0~5와 오류 코드 목록.

---

## 2. 작업 분할 (Worker 5개)

각 작업은 계약만 의존하며 서로의 코드를 import하지 않는다.

### 작업 A — 스케줄링 엔진 (순수 로직)

- PLAN: §7.2~7.3, §7.7, §8 전체(8.4 drain, 8.4A urgent, 8.6 stagger), §11 상태 전이 검증, 의존성 판정
- 소유 파일: `src/gpuq/scheduler/{engine.py, reservation.py, optimizer.py, fallback.py, drain.py, stagger.py, dependencies.py, explain.py}`, `tests/unit/scheduler/`, `tests/simulation/`
- 내용
  - Effective Free / Pending Reservation 계산, Reserved = Peak × (1+margin)
  - CP-SAT 모델(단일 GPU, Multi-GPU 같은 Host, Allowlist, 원격 허용, 의존 작업 Host 고정, 단일 가중합 목적함수), 시간 제한, BFD 대체
  - drain(6h), urgent 즉시 drain과 순서, stagger(기동 중 GPU 보류)
  - `--after-ok` 판정: BLOCKED / 충족 / DEPENDENCY_FAILED
  - `Explanation` 생성
- 테스트: 소규모 완전탐색과 CP-SAT 목적값 비교, Multi-GPU 제약, backfill, drain/urgent, stagger, timeout 시 BFD, 100+ 작업 시뮬레이션
- 완료 조건: `Engine.plan()`이 IO 없이 결정적으로 동작, 커버리지 높은 단위 테스트 통과

### 작업 B — 로컬 실행 계층 (shim, 프로세스 추적, 복구 판정)

- PLAN: §2.2(실행 환경 변수, 사후 탐지용 매핑), §7.4, §12.1~12.4, §12.2의 비밀 값/로그 상한/format_version, §15.4의 작업 디렉터리 판정
- 소유 파일: `src/gpuq/executor/{shim.py, local.py, process.py, envpolicy.py, logs.py}`, `tests/unit/executor/`, `tests/integration/test_local_exec.py`
- 내용
  - `shim.py` (**stdlib만**): setsid, fork, `GPUQ_JOB_ID` 주입, `CUDA_DEVICE_ORDER`/`CUDA_VISIBLE_DEVICES` 덮어쓰기, `PYTHONUNBUFFERED=1`, waitpid → `exit_code` 원자적 기록, 로그 크기 상한
  - `local.py`: Executor 구현 — launch(데몬과 분리), status(shim 생존 + PID 시작 시각 검증, boot_id 비교), cancel(SIGTERM→SIGKILL, 태그 일치 잔여 프로세스만), cleanup
  - `process.py`: `/proc` 기반 PID→job 매핑(environ 태그 1차, 세션 ID 2차), 소유자/시작 시각 검증
  - `envpolicy.py`: 제출 env 캡처 정책, 비밀 변수 마스킹 함수
  - `logs.py`: tail/grep/stderr, `\r` 진행 바 정리, 긴 줄 자르기, 잘림 안내
- 테스트: GPU 없이 `sleep`/`python -c` 작업으로 실행·종료 코드·취소·자식 프로세스 추적·데몬과 독립 생존(부모 종료 후에도 유지)·boot_id 불일치·format_version 처리
- 완료 조건: Executor Protocol 충족, 실제 프로세스 기반 통합 테스트 통과(GPU 미사용)

### 작업 C — 원격 실행 (gpuq-agent, SSH)

- PLAN: §2.3, §6.2, §9.3, §12.3, §15.5, 30일 정리의 원격 부분
- 소유 파일: `src/gpuq/agent/gpuq_agent.py`(**stdlib 단일 파일**), `src/gpuq/executor/remote.py`, `src/gpuq/monitor/remote.py`, `scripts/install_remote_agent.sh`, `tests/unit/remote/`
- 내용
  - `gpuq_agent.py`: `gpus`(nvidia-smi 파싱), `launch`(mkdir 원자적 idempotent, 계약의 **shim CLI**로 `python3 <shim_path> ...` 실행), `status`, `cancel`, `logs`, `cleanup --older-than`, 모든 응답 JSON + `format_version`. shim 자체는 구현하지 않으며, 테스트에서는 shim CLI 계약을 따르는 스텁을 사용한다.
  - `executor/remote.py`: SSH ControlMaster 옵션 관리, Executor 구현, 연결 실패 시 `uncertain` 반환(예약 해제 근거로 쓰지 않음)
  - `monitor/remote.py`: GpuBackend 구현(원격)
  - 설치 스크립트: agent와 shim을 원격 `~/.local/bin`에 복사
- 테스트: SSH를 로컬 subprocess로 대체하는 Fake transport, agent를 임시 디렉터리에서 직접 실행, nvidia-smi 출력 픽스처 파싱, 중복 launch idempotency, 연결 실패 처리
- 완료 조건: 실제 SSH 없이 전 기능 테스트 통과. (실제 rtx5090 테스트는 Step 3)

### 작업 D — 데몬, 저장소, 모니터링

- PLAN: §4, §6.1, §6.3, §10(프로파일, OOM peak 분리), §12.1(flock, setsid, 자동 기동), §14(DB, 30일 정리), §15.1~15.3(OOM 판정·재시도), §15.4 복구 흐름, §16 지표 수집
- 소유 파일: `src/gpuq/daemon.py`, `src/gpuq/database.py`, `src/gpuq/ipc_server.py`, `src/gpuq/monitor/{nvml.py, profiler.py, metrics.py}`, `src/gpuq/recovery/{oom.py, reconcile.py}`, `src/gpuq/cleanup.py`, `tests/unit/daemon/`, `tests/integration/test_daemon.py`
- 내용
  - SQLite(WAL) 스키마 + 마이그레이션, Store 구현, 원자적 예약 트랜잭션
  - NVML GpuBackend(Allowlist UUID 검증, 조회 실패 처리)
  - IPC 서버(Unix socket 0600, ipc.py 스키마), 데몬 수명(flock, setsid, pid/소켓 파일)
  - 메인 루프: 모니터 → Engine.plan → 예약 → Executor.launch → 상태 추적 → 종료 처리. **Engine/Executor는 Protocol로만 사용하고 테스트는 Fake로**
  - OOM 판정(stderr 패턴), 재시도 정책(기본 1회 ×1.25, --no-retry, --max-oom-retries), 프로파일 갱신(성공 Peak / oom_peak 분리), 선언값 대비 관측 Peak 기록
  - 재시작 복구 흐름(복구 완료 전 신규 배치 금지), 30일 정리, 지표 저장
- 테스트: Fake GPU/Executor/Engine으로 제출→배치→종료→재스케줄링, 동시 100+ 제출(ID 중복·예약 중복 0), 복구 시나리오, OOM 재시도, idempotency-key
- 완료 조건: Fake 조합으로 데몬 전체 흐름이 테스트로 검증됨

### 작업 E — CLI와 Agent 인터페이스

- PLAN: §13 전체, §13A 전체, §16 대시보드, §19(agent-setup 블록과 `help agents` 본문), `gpuq doctor`의 출력부
- 소유 파일: `src/gpuq/cli.py`, `src/gpuq/ipc_client.py`, `src/gpuq/ui/{output.py, help.py, dashboard.py, tables.py}`, `src/gpuq/agent_setup.py`, `tests/unit/cli/`
- 내용
  - Typer 명령 전체, 명령어/출력 설계 규칙(§13A.1a/b), `--json`/`GPUQ_OUTPUT`, 비TTY 처리, NDJSON
  - `gpuq`/`gpuq help` Quickstart(실시간 STATE, 60줄 이하), `help <cmd>`, `help --json`(명령 정의에서 생성), `help agents`
  - 오류 출력(code+hint), 종료 코드, "Did you mean", 단위 관대 해석
  - `wait`(여러 ID, `--any`, `--timeout`, 한 줄 요약), `run`(동기, 9분, Ctrl-C 비취소), `explain` 렌더링, `logs` 옵션
  - 데몬 자동 기동(소켓 연결 실패 시 `gpuq daemon start` 호출 — 실제 기동 함수는 D의 진입점을 이름으로만 호출)
  - `agent-setup`(CLAUDE.md/AGENTS.md 마커 블록, 멱등)
- 테스트: Fake IPC 서버로 모든 명령, help 스냅샷과 60줄 상한, `help --json` 완전성, 모든 오류에 hint, 비TTY ANSI 없음, 프롬프트 0건, agent-setup 멱등
- 완료 조건: 데몬 없이 Fake 서버만으로 CLI 전체 테스트 통과

---

## 3. Worker 브리핑 템플릿

각 Worker에게 아래 형식으로 전달한다 (Agent tool, `model: sonnet`, `effort: high`, `isolation: worktree`).

```text
너는 gpuq 프로젝트의 작업 <X> 담당 구현자다.
- 기능 명세: docs/PLAN-1.md (FROZEN). 담당 섹션: <...>
- 계약: docs/contracts.md, src/gpuq/contracts/* — import만 하고 수정 금지.
- 소유 파일: <목록>. 이 밖의 파일은 만들거나 고치지 마라 (tests/fakes.py 포함).
- 금지: 실제 GPU 사용, 실제 SSH, 실제 데몬 상주 실행, 다른 사용자 프로세스 접근, 네트워크 설치 외 시스템 변경.
- 테스트: `uv run pytest <담당 테스트 경로>`와 `uv run ruff check`가 통과해야 완료.
- 계약 문제를 발견하면 우회하지 말고 보고에 "계약 변경 요청"으로 적어라.
- 작업 브랜치 task/<x>에 커밋하라 (커밋 메시지 끝에 Co-Authored-By 줄 포함).
- 최종 보고: 구현 요약, 미구현/제약, 테스트 결과(명령과 통과 수), 계약 변경 요청.
```

## 4. Step 2 — 검토와 병합 (Coordinator)

작업마다:

1. 소유 파일 밖 변경 여부 확인 (있으면 되돌리거나 사유 확인)
2. PLAN 대응 섹션 기준으로 diff 검토 — 특히 불변 원칙(§1.3), 예약 해제 조건(§7.6), 비선점, 비밀 값 마스킹
3. 해당 브랜치에서 테스트 재실행
4. 문제 시 같은 Worker에게 SendMessage로 수정 요청(맥락 유지), 통과 시 main에 병합

병합 순서: **A → D → B → C → E** (계약 사용량이 많은 순서, 충돌 최소화). 계약 변경이 생기면 main에 먼저 반영하고 영향받는 브랜치를 rebase한다.

## 5. Step 3 — 통합 (Coordinator)

- [ ] 데몬에 실제 Engine(A), LocalExecutor(B), RemoteExecutor/Backend(C), NVML(D)을 배선
- [ ] E2E 테스트(Fake GPU 백엔드 + 실제 shim 프로세스): submit → wait → logs, 의존성, cancel, 데몬 재시작 복구, OOM 재시도(가짜 OOM 메시지 출력 스크립트)
- [ ] 실제 GPU smoke test — **GPU 1·2만**, 작은 VRAM(≤ 2 GiB) 텐서 할당 스크립트로: 배치, 프로세스별 VRAM 추적, 할당 외 GPU 사후 탐지, 데몬 재시작 후 유지
- [ ] rtx5090: agent 설치, 원격 GPU 조회, 소형 작업 실행, SSH 차단 시 동작
- [ ] Agent 실사용 테스트: 사전 지식 없는 agent에게 "`gpuq`를 실행해 보고 실험을 제출해라"만 지시

## 6. Step 4 — 최종 검토

- [ ] 전체 테스트, ruff, PLAN §21 표 항목별 확인
- [ ] PLAN §23 성공 기준 체크 (검증되지 않은 항목은 미완료로 남김)
- [ ] README(설치/사용/설정/장애 대응), `docs/` 정리, `gpuq agent-setup`으로 실제 프로젝트 1곳에 적용

## 7. 리스크

| 리스크 | 대응 |
|---|---|
| 계약이 부족해 Worker가 막힘 | Step 0에서 계약을 넉넉히 정의, 막히면 보고 후 coordinator가 신속 수정 |
| shim 로직이 B와 C에 중복 | shim은 B 소유의 stdlib 파일 하나로 두고, C는 계약된 shim CLI로만 호출한다. 설치 스크립트가 같은 파일을 원격에 복사한다 |
| D의 메인 루프와 A/B/C 실제 구현의 불일치 | D는 Protocol+Fake로만 개발, 실제 배선은 Step 3에서 coordinator가 담당 |
| 5개 병렬 실행의 토큰 비용 | Worker당 범위를 소유 파일로 제한, 검토는 diff 중심 |

---

## 부록 A. Phase 0 확인 결과 (2026-12-07)

### A.1 기준 데이터 로깅
- `scripts/baseline_log.sh 60`을 백그라운드로 실행 중. 출력: `~/.local/share/gpuq/baseline/{local.csv, rtx5090.csv}` (로컬 GPU 1·2, rtx5090 GPU 0, 1분 간격).
- rtx5090 GPU UUID: `GPU-4ce68a8b-2e61-7620-a3d0-ed8714a21d30` (로컬과 달리 Allowlist 검증용 UUID를 설정에 추가할 수 있음).

### A.2 vLLM 0.26.0 메모리 동작 (research env 소스 확인)
- `gpu_memory_utilization`(기본 **0.92**)은 **인스턴스별 예산 = GPU 전체 메모리 × util** (`v1/worker/utils.py: request_memory`). 같은 GPU의 다른 인스턴스와 무관 → PLAN §7.2 가정(절대량이 GPU 모델마다 다름, Host 고정, `--margin 0`) 확인됨.
- 기동 시 **물리 free < total × util 이면 즉시 ValueError로 실패**. gpuq는 effective free ≥ 예약일 때만 배치하므로, `--vram`을 `total × util` 이상으로 선언하면 이 검사는 통과한다.
- KV cache = 요청량 − 프로파일링으로 측정한 비-KV 메모리. 프로파일링 중 **같은 GPU의 다른 프로세스가 메모리를 해제하면 assert로 실패**하고(`gpu_worker.py` "Error in memory profiling"), 다른 프로세스가 할당하면 측정이 오염된다 → PLAN §8.6 기동 시차의 근거 확인. 단, 기동 시차는 "다른 작업 종료로 인한 해제"까지는 막지 못한다(한계로 기록, 발생 시 실패 → 일반 재시도 정책 적용 대상 아님. Agent가 판단).
- Agent 정책(`gpuq help agents`)에 추가할 내용: vLLM 작업은 `gpu_memory_utilization`을 **반드시 명시**하고(기본 0.92면 B200에서 약 165G), `--vram`은 `total × util`(B200: 179G × util, RTX 5090: 31.8G × util), `--margin 0`, `--host` 고정. → 2026-12-08 철회: vLLM 전용 안내는 넣지 않고 일반 규칙(미리 잡는 양을 `--vram`으로 선언)만 둔다(PLAN-1 부록 B).

## 부록 B. 구현 결과와 PLAN-1 대비 차이 (2026-12-07, Step 4)

### B.1 PLAN-1과 다르게 구현된 부분
PLAN-1.md는 FROZEN이므로 차이는 여기에만 기록한다.
- **`gpuq run` 종료 코드** (2026-12-08 사용자 승인, PLAN-1 rev.2.1 반영): 작업의 실제 종료 코드를 그대로 전달하지 않는다. 0(COMPLETED) / 1(실패) / 2(timeout, 작업 유지)이고, 실제 종료 코드는 `gpuq show ID`에서 확인한다. 이유: `wait`와 같은 규약을 써서 Agent가 해석해야 할 코드를 줄인다.
- **OOM 재시도 시 job 디렉터리 회전**: 재시도는 같은 job ID를 쓴다. 다시 실행하기 전에 이전 실행의 디렉터리를 `jobs/failed/<id>.a<k>`로 옮긴다(2026-12-08: 한곳에 모아 지우기 쉽게)(`wiring.RetryAwareExecutor`, `jobdir.rotate_job_dir`). 이전 시도의 로그는 보존된다. 정리(30일, cancel/cleanup) 시 회전된 디렉터리도 함께 삭제한다.
- **원격 실행 환경 매핑** (§9.3 구체화, `wiring.RemoteProjectExecutor`):
  - 명령 맨 앞의 `python`/`python3`는 프로젝트의 원격 `python`으로 바꾼다.
  - cwd는 로컬 `working_directory` 기준 상대 경로를 원격 `working_directory`에 붙인다. 로컬 경로 밖이면 원격 `working_directory`를 그대로 쓴다.
  - env는 비밀 값, 실험 관련 접두사(`HF_`, `WANDB_`, `TORCH*`, `NCCL_`, `CUDA_`, `VLLM_`, `GPUQ_` …)와 일부 이름만 전달한다. `PATH`는 원격 python 디렉터리와 시스템 경로로 만들고, `HOME`/`USER`/`SHELL`/`LANG`/`TMPDIR` 등은 원격 agent가 원격 로그인 환경에서 채운다.
- **IPC 응답 형태**: `jobs` → `{jobs, total}`, `retry` → `{job_id, state, reserved_vram_mib}`, `profiles` 데이터 타입을 계약(`contracts/ipc.py`)에 추가했다. status의 `totals`는 프로젝트 필터와 무관하게 전체를 센다.
- **quickstart 문구**: Agent 실사용 피드백을 반영했다. CUDA context(~0.5–1G) 포함 안내, effective free 정의, 실제 host 목록, `--margin` 의미, local 작업이 제출자의 env/cwd를 쓴다는 설명을 추가했다(60줄 상한 유지).

### B.2 알려진 한계 (구현 후)
- ~~로컬 launch 응답 timeout(35s)~~ → 해결(2026-12-08): shim 시작을 최대 5분 기다리고, launch는 데몬 tick 밖에서 실행한다. 단, 시작이 진행 중일 때 데몬이 재시작되면 복구 루프가 `gone`으로 보고 다시 대기열에 넣을 수 있다(shim의 meta.json 멱등성 검사로 대부분 막히지만 경합 여지가 있음).
- `spec.json`(0600)은 cleanup 전까지 env(비밀 포함)를 보관한다. 사용자가 허용함(2026-12-08).
- 로컬 cancel은 `meta.json`을 읽을 수 없을 때도 True를 반환한다.
- 작업이 STARTING에서 RUNNING으로 바뀌는 것은 "VRAM 관측 또는 30초"이다. VRAM이 관측된 뒤에도 잠시 STARTING으로 보일 수 있다.

### B.3 §21/§23 검증 상태
| 항목 | 상태 | 근거 |
|---|---|---|
| 로컬 GPU 1, 2만 사용 / RTX 5090 원격 실행 | ✅ 실기 | 실기 smoke: job 1이 local:2(`CUDA_VISIBLE_DEVICES=2`), job 2가 rtx5090:0(cwd /tmp)에서 COMPLETED |
| 한 GPU 다중 작업, effective free, 미사용 예약 보호 | ✅ 테스트 | unit/scheduler, unit/daemon(`concurrent_oversubscription_never_double_books`) |
| 동시 제출(120개), idempotency, CP-SAT/BFD, Multi-GPU, backfill | ✅ 테스트 | `test_120_concurrent_submits…`, scheduler/simulation, E2E `pending_explain_and_backfill` |
| drain(6h, `--urgent`) | ✅ 테스트 | unit/scheduler/test_sched_drain (실제 6h 대기는 미관찰) |
| 작업 종료 후 5초 이내 재배치 | ⬜ 미측정 | 실운영 측정 필요 |
| Peak 기록, 프로파일 재사용, OOM 재시도 | ✅ 부분 실기 | 실기 peak 1.6G(선언 2.0G) 기록. OOM 재시도·로그 보존은 E2E |
| systemd 없이 데몬 재시작 후 작업 유지 | ✅ 테스트 | E2E `daemon_restart_keeps_job`, integration `state_survives_restart` (실기 재부팅은 미검증) |
| SSH 장애 시 중복 실행 방지, 예약 유지 | ✅ 테스트만 | unit/remote, unit/daemon(`host_unreachable…`). 실제 SSH 단절은 미검증 |
| `gpuq wait`로 폴링 제거 | ✅ 테스트+실사용 | unit/cli/test_cli_wait_run, Agent 실사용 |
| 사전 지식 없는 Agent의 제출·대기·결과 확인 | ✅ 실사용 | 새 Agent가 gpuq 명령 4개로 job 3 완료(`gpuq run`) |
| 4개 이상 프로젝트 동시 사용, baseline 대비 활용률 개선 | ⬜ 미검증 | 운영 데이터 필요. baseline 로깅은 진행 중(A.1) |

테스트: `uv run pytest` 687 passed, ruff clean.

### B.4 2026-12-08 후속 변경
PLAN-1 부록 B 참고: `failed/` 시도 디렉터리, 작업 시작 대기 5분(백그라운드 launch), 원격 Host 날짜 기준 정리(`cleanup.sweep_hosts`), vLLM 전용 안내 제거(일반 규칙만), rtx5090 안전 여유분 1024 MiB.

### B.5 2026-12-21 데몬 수명
데몬과 baseline 로거가 Agent 세션 종료와 함께 조용히 죽던 문제 해결: 처음엔 `systemd-run --user --scope`로 cgroup만 옮겼으나, orca-provider-exec가 subreaper로 프로세스 트리 전체를 죽여 여전히 죽었다(2026-12-21 19:36). 그래서 transient user **service**로 바꿨다(`gpuq.userunit`; systemd가 fork하므로 트리 밖, flock은 데몬이 직접 대기 후 획득, 실패 시 기존 분리 실행). `gpuq doctor`의 `daemon_service`/`linger` 점검. 데몬 로그에 시작 시 cgroup, 종료 시 받은 신호를 남긴다.

### B.6 2026-12-22 설정 자동 반영
데몬이 설정 파일을 2초마다 확인하고, 두 번 연속 같으면(쓰는 중인 파일 방지) 다시 읽어 `JobManager.apply_config`로 Host/GPU/스케줄러 설정을 교체한다. 제거된 Host의 실행기는 남겨 실행 중 작업을 끝까지 추적한다. 실패 시 이전 설정 유지 + doctor `config_reload` 오류. `storage`는 재시작 필요.
