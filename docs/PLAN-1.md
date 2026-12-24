# VRAM 기반 Multi-Project GPU Scheduler 구현 계획 (rev.2)

> rev.2 (FROZEN, 2026-12-07): 구현 기준 확정본. 변경은 coordinator 승인 후 부록 A에 기록한다. rev.2.1(2026-12-08): 사용자 승인 변경을 본문에 반영하고 부록 B에 기록했다. 구현 분할은 docs/IMPL-PLAN.md 참고.

## 1. 프로젝트 개요

### 1.1 목적

여러 연구 프로젝트에서 AI Coding Agent(Claude Code, ARIS 등)가 동시에 제출하는 GPU 실험을 중앙에서 관리하고, GPU별 가용 VRAM 기준으로 자동 배치하는 경량 스케줄러 `gpuq`를 구현한다.

해결할 문제:

- GPU 메모리 확인과 작업 실행 사이의 경쟁 상태
- 잔여 VRAM의 비효율적 활용, 실험 종료 후 다음 실험까지의 유휴 시간
- 프로젝트별 독립 GPU 모니터링과 Agent의 반복 상태 확인에 따른 토큰 소모
- 로컬/원격 GPU의 비효율적 배치

### 1.2 최우선 목표

**사용 가능한 VRAM 내에서 최대한 많은 실험을 동시에 실행하여 VRAM 활용률을 극대화한다.**

최적화 대상이 아닌 것: GPU 연산 사용률, 연산 속도, 개별 실험 실행 시간, 연산 경합, 전력, GPU 모델별 성능 차이.
한 GPU에 여러 프로세스가 올라 느려지더라도 VRAM이 충분하면 추가 배치한다. 단, 불필요하게 큰 예약으로 활용률을 부풀리지 않는다.

### 1.2A 인터페이스 목표: Agent 우선

**gpuq의 1차 사용자는 AI Coding Agent다.** 모든 CLI 명령, 옵션, 출력, 오류 메시지는 사전 지식이 없는 Agent가 `gpuq` 출력만 읽고 올바르게 사용할 수 있도록 설계한다. 사람이 쓰기 편한 기능(대시보드 등)은 이 목표를 해치지 않는 범위에서 추가한다. 구체 규칙은 §13A.

### 1.3 불변 원칙 (설정으로 노출하지 않음)

아래는 설정 옵션이 아니라 코드 수준에서 고정된 원칙이다.

- 다른 사용자의 프로세스를 종료/중단하지 않는다. 외부 프로세스는 읽기 전용으로만 관찰한다.
- 실행 중인 작업을 선점/이동하지 않는다.
- OOM 등을 이유로 Batch Size, Model Size, Precision, Dataset Size, 실험 파라미터를 변경하지 않는다.
- GPU Allowlist 밖의 GPU에는 배치하지 않는다.
- 관리자 권한 없이 동작한다.
- GPU당/프로젝트당 동시 작업 수에는 제한을 두지 않는다.

### 1.4 환경 및 사용자 범위

- 사용자는 `<user>` 한 명이다. 모든 프로젝트는 같은 계정에서 실행된다.
  - Unix Socket 권한은 0600. 멀티유저 인증은 범위 밖이다.
- 프로젝트 이름 `gpuq`, 모든 기능은 `gpuq` CLI로 제공한다.

---

## 2. 실행 환경 (2026-12-07 서버 확인 결과)

### 2.1 관리 대상 GPU

| Host | GPU | Model | Nominal VRAM |
|---|---:|---|---:|
| local | 1 | B200 | 183359 MiB |
| local | 2 | B200 | 183359 MiB |
| rtx5090 | 0 | RTX 5090 | 32607 MiB |

- 실제 용량은 NVML/nvidia-smi로 조회하고 하드코딩하지 않는다. 내부 단위는 MiB.
- 확인된 사실:
  - 로컬 GPU 1·2는 현재 외부 프로세스(vLLM EngineCore, sft 등 전부 `<user>` 소유)로 거의 가득 차 있다. 도입 초기에는 대부분의 작업이 대기하게 된다.
  - 컨테이너 환경이 아니어서 NVML에서 프로세스별 PID/VRAM 조회가 가능하다.
  - 로컬 Python 3.14, rtx5090 Python 3.12(접속 계정 `<remote-user>`). ortools/nvidia-ml-py는 두 버전 모두 설치 가능.
  - rtx5090은 다른 사용자가 데스크톱 세션으로 로그인해 있다. 안전 여유분을 Host별로 따로 둔다.

### 2.2 로컬 GPU Allowlist

- 로컬 8개 B200 중 **GPU 1, 2만** 사용한다. 0, 3~7은 절대 사용하지 않는다.
- Allowlist는 **UUID 기준**으로 설정에 기록하고, 데몬 시작 시와 작업 실행 직전에 index↔UUID 매핑을 검증한다. 불일치하면 해당 GPU 실행을 중단한다.
- 작업 실행 환경:
  - `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `CUDA_VISIBLE_DEVICES=<할당된 인덱스>` 를 스케줄러가 설정한다. (UUID 형식은 일부 라이브러리가 정수로 파싱해 깨질 수 있어 사용하지 않고, UUID는 실행 직전 검증에만 쓴다.)
  - 사용자가 제출한 환경 변수에 GPU 선택 관련 값이 있어도 덮어쓴다.
- **사후 탐지**: 스크립트가 내부에서 환경 변수를 바꿔 다른 GPU를 쓰는 경우를 막을 수는 없다. 대신 작업 태그(§12.2)가 붙은 프로세스가 할당되지 않은 GPU에 나타나는지 매 폴링마다 확인하고, 발견 시 이벤트/경고를 기록한다. (종료시키지는 않는다.)

### 2.3 원격 GPU

- `ssh rtx5090`으로 접근, RTX 5090 1개. 단일 GPU 작업만 가능하며 로컬+원격 혼합 Multi-GPU는 없다.
- 로컬과 **공유 스토리지가 없다.** 결과: §9.3.

### 2.4 도입 전 기준 데이터

성능 평가(§22)를 위해 gpuq 도입 **전**의 VRAM 사용 이력이 필요하다. Phase 0에서 nvidia-smi 로깅(로컬 GPU 1·2, rtx5090)을 먼저 시작한다.

---

## 3. 핵심 설계 원칙

1. **중앙 집중**: 모든 프로젝트는 GPU를 직접 고르지 않고 스케줄러에 제출한다.
2. **GPU는 공유 가능한 메모리 자원**: 연산 사용률과 무관하게 VRAM이 충분하면 배치. MIG/MPS는 사용하지 않는다.
3. **비선점**: 대기 중 작업만 최적화한다.
4. **안전 우선**: 기존 작업의 예상 최대 메모리를 침해하지 않는다. 예약은 논리적 예약이며 실제 CUDA 메모리를 선점 할당하지 않는다.
5. **systemd 비의존**: 데몬/작업 실행/복구는 systemd 없이 동작한다. (재시작 시 작업이 죽는 문제 회피, 로컬/원격 코드 공유)
6. **Agent 우선 인터페이스**: CLI는 Agent가 읽고 쓰기 쉬운 것을 기준으로 설계한다(§1.2A, §13A).

---

## 4. 시스템 아키텍처

```text
 Project A..D (Agent)
        │  gpuq CLI  (데몬 미실행 시 자동 기동)
        ▼
 Unix Domain Socket (0600)
        ▼
 Scheduler Daemon (flock 단일 실행, setsid)
   ├─ Monitor (NVML / remote agent)
   ├─ Reservation + Placement (CP-SAT)
   ├─ Job Manager / Recovery
   └─ SQLite (WAL)
        │ spawn (setsid)                       │ ssh (ControlMaster)
        ▼                                      ▼
   gpuq-shim ── fork ─▶ 작업                gpuq-agent ─▶ gpuq-shim ─▶ 작업
   (로컬, 데몬과 독립)                       (rtx5090, 표준 라이브러리 단일 파일)
```

| Component | Responsibility |
|---|---|
| CLI | 제출/조회, 데몬 자동 기동 |
| Daemon | 스케줄링 루프, IPC, 모니터링 |
| Placement | CP-SAT 최적 배치 (BFD는 예외 대비) |
| Reservation | VRAM 예약, Atomic 처리 |
| Shim | 작업 1개당 1개. 작업을 실행하고 종료 코드를 파일로 기록 |
| gpuq-agent | 원격용 단발 명령 (`gpus`, `launch`, `status`, `cancel`, `logs`) |
| Recovery | 재시작 후 상태 복구 |
| Profiler | 작업별 Peak VRAM 기록, 프로파일 저장 |

---

## 5. 기술 스택

| Component | Technology |
|---|---|
| Language | Python 3.11+ |
| CLI / UI | Typer / Rich |
| GPU 모니터링 | `nvidia-ml-py` (로컬), nvidia-smi 파싱 (원격) |
| DB | SQLite (WAL) |
| 비동기 | asyncio |
| IPC | Unix Domain Socket |
| 최적화 | OR-Tools CP-SAT |
| 설정 | YAML |
| 테스트 | pytest |
| 패키징 | pyproject.toml (uv) |

사용하지 않음: systemd, Kubernetes, Docker 클러스터, Redis, Celery, Slurm, 웹 서버, 외부 DB.
원격 `gpuq-agent`는 **Python 표준 라이브러리만** 사용하여 원격에 패키지를 설치할 필요가 없게 한다.

---

## 6. GPU 모니터링

### 6.1 로컬 (기본 2초)

NVML: UUID, index, model, total/used/free, GPU별 프로세스와 프로세스별 VRAM, 조회 성공 여부. GPU 연산 사용률은 사용하지 않는다.

### 6.2 원격 (기본 5초)

SSH ControlMaster(연결 재사용)로 `gpuq-agent gpus`를 호출한다. 매번 새 연결을 만들지 않는다.

### 6.3 조회 실패

- 해당 GPU 신규 배치 중단. 마지막 관측값을 현재값으로 간주하지 않는다.
- 기존 작업은 종료하지 않고 예약을 유지한다. 복구되면 재검증한다.

---

## 7. VRAM 예약 시스템

### 7.1 변수

Total / Physical Free(NVML) / Current / Peak / Reserved / Pending Reservation / Safety Buffer / Effective Free.

### 7.2 예약량

```text
Reserved = Estimated Peak × (1 + margin)      # margin 기본 0.10
```

- `--vram`은 **GPU당** 예상 Peak. 작업별 `--margin`으로 마진을 조정한다.
- **vLLM 등 시작 시 메모리를 미리 잡는 작업**은 Peak가 설정값과 같으므로 `--margin 0`을 권장한다. 또한 `gpu_memory_utilization`은 GPU 전체 용량에 대한 비율이라 GPU 모델마다 절대량이 달라지므로 `--host`로 Host를 고정한다. (rev.2.1: gpuq는 vLLM을 따로 다루지 않는다. 메모리를 미리 잡는 프로그램은 미리 잡는 양을 `--vram`으로 선언한다는 일반 규칙만 둔다.)

### 7.3 실질 가용 VRAM

```text
Pending Reservation = Σ max(0, Job Reserved − Job Current)
Effective Free      = max(0, Physical Free − Pending Reservation − Safety Buffer(host))
```

Physical Free에는 실행 중 작업의 실제 사용량이 이미 반영되어 있으므로 중복 차감하지 않는다. 미사용 예약량은 보호한다.

### 7.4 작업별 VRAM 추적

NVML이 주는 PID를 **작업 태그**로 작업에 매핑하고 합산한다 (§12.2).

- 1차: `/proc/<pid>/environ`의 `GPUQ_JOB_ID` — torchrun worker, vLLM EngineCore, multiprocessing 자식이 모두 상속한다.
- 2차: shim이 만든 세션 ID(`/proc/<pid>/stat`).
- PID는 시작 시각과 함께 식별한다(PID 재사용 방지). 매핑 불가 프로세스는 외부 프로세스로 취급하며, 신뢰할 수 없으면 예약을 보수적으로 유지한다.

### 7.5 Atomic Reservation

배치는 데몬에서 직렬 처리한다: GPU 상태 조회 → Effective Free 계산 → 최적 배치 → **DB Transaction으로 예약 등록 + 상태 변경** → 실행 직전 GPU 재확인 → 실행.
Multi-GPU 작업은 모든 GPU 예약을 한 Transaction에서 처리하며, 일부만 예약된 채 실행하지 않는다.

### 7.6 예약 해제 조건

정상/실패 종료 확인, 취소 및 프로세스 종료 확인, 프로세스 미생성 확인, **재부팅 확인**(boot_id 변경 → 작업은 확실히 종료됨). SSH 단절이나 상태 불명만으로는 해제하지 않는다.

### 7.7 예약량 초과

Peak 기록 갱신, Effective Free 재계산, 필요 시 해당 GPU 신규 배치 중단. 기존 작업은 종료하지 않는다.

### 7.8 한계 (명시)

논리 예약은 강제력이 없다. vLLM처럼 기동 시 큰 메모리를 잡는 작업이 다른 작업의 미사용 예약 공간을 차지할 수 있고, 외부 프로세스도 마찬가지다.

---

## 8. 스케줄링

### 8.1 모델

GPU = Bin, 작업 = Item인 Multiple Knapsack. Multi-GPU 작업은 같은 Host의 서로 다른 GPU에 동시 배치 제약을 추가한다. CP-SAT로 풀며, 모델 자체가 backfill이므로 별도 backfill 모듈은 두지 않는다.

### 8.2 목적함수

실행 중 작업의 배치는 고정하고, 신규 배치할 작업의 **예상 Peak 합**을 최대화한다. 단일 가중합 목적함수에 타이브레이커를 계수로 포함한다(별도 순차 비교 없음):

1. 대기 시간이 긴 작업
2. 더 많은 작업 수
3. 잔여 공간 파편화 감소
4. Host Preference

제약: GPU별 Σ Reserved ≤ Effective Free, GPU 개수 충족, Allowlist, 의존성 충족, 원격 실행 환경 준비, 상태 조회 가능한 GPU만, drain 중인 GPU 제외.
예약량이 큰 작업이 단지 예약량이 크다는 이유로 선택되지 않도록 목적함수에는 예상 Peak를 쓴다.

### 8.3 Solver

GPU가 3개뿐이어서 CP-SAT는 대개 즉시 최적해를 낸다. 시간 제한(기본 1초) 내 가능해를 사용하고, 예외/무해 시 Best Fit Decreasing으로 대체한다. Solver 실패가 대기열 전체를 멈추면 안 된다.

### 8.4 기아 방지 (drain, 기본 ON)

- 작업이 **6시간**(설정 가능) 이상 대기하면 "기아 작업"으로 간주한다.
- 해당 작업이 들어갈 수 있는 GPU 집합(단일 GPU 작업은 후보 GPU, Multi-GPU 작업은 필요한 개수만큼의 GPU)에 대해 신규 배치를 멈춘다(drain). 실행 중 작업은 건드리지 않고 자연 종료로 공간이 확보되길 기다린다.
- 확보 즉시 그 작업을 먼저 배치한다. 동시에 기아 작업이 여러 개면 대기 시간이 긴 순서로 처리한다.
- drain 대상과 해제는 이벤트로 기록하고 `gpuq status`에 표시한다.
- 프로젝트별 우선순위는 MVP에서 제외한다.

### 8.4A 긴급 작업 (`--urgent`)

- `--urgent` 작업은 대기 시간 기준(6시간)을 기다리지 않고 **제출 즉시 기아 작업과 동일하게 취급**한다. 즉시 배치가 불가하면 바로 drain을 걸어 공간을 확보한다.
- 긴급 작업끼리는 제출 순서대로, 일반 기아 작업보다 먼저 처리한다. 실행 중 작업은 여전히 건드리지 않는다(비선점 유지).
- **사용자가 명시적으로 지시한 경우에만** 사용한다. Agent 정책(§19.2)에 규칙으로 넣고, 사용 시 이벤트로 기록하여 `history`에서 확인할 수 있게 한다.
- 기존 대기 작업의 urgent 전환: `gpuq urgent ID`.

### 8.5 재스케줄링 트리거

신규 제출, 작업 종료/실패/취소, VRAM 증가, GPU 상태 복구, 의존성 충족, 주기적 점검. 종료 후 재배치 5초 이내를 목표로 한다.

### 8.6 같은 GPU의 기동 시차 (startup stagger)

- vLLM은 기동할 때 메모리를 측정해 KV cache 크기를 정하므로, 같은 GPU에서 여러 작업이 동시에 기동하면 측정이 꼬일 수 있다(사용 버전에서 Phase 0에 확인).
- 한 GPU에서 직전 작업이 STARTING이거나 기동 직후 메모리가 아직 증가 중이면, 그 GPU에는 다음 작업을 시작하지 않는다.
- 해제 조건: 직전 작업의 VRAM이 일정 시간(기본 20초) 동안 안정되거나, 기동 후 최대 대기 시간(기본 120초)이 지남.
- 다른 GPU에는 영향을 주지 않으며, 일반 PyTorch 작업에도 무해하다. 예약은 배치 시점에 이미 잡혀 있으므로 대기 중에도 공간은 보호된다.

---

## 9. 로컬 / 원격 배치 정책

### 9.1 Unified Pool

기본은 B200 2개 + RTX 5090 1개를 하나의 풀로 취급한다. 연산 성능 차이는 고려하지 않는다.

### 9.2 Local First

설정으로 선택 가능: 로컬 GPU에서 가능한 작업을 먼저 배치하고, 불가한 작업만 rtx5090에 배치한다.

### 9.3 원격 실행 조건 (공유 스토리지 없음 가정)

원격 실행은 **프로젝트별 명시적 허용(`projects.<name>.rtx5090.enabled: true`)** 일 때만 가능하다.

- 코드/데이터/Python 경로/모델 접근을 프로젝트별 설정으로 선언하고, 작업 실행 전에 해당 항목을 점검한다(`gpuq doctor`).
- 원격 Python은 **절대경로**로 지정한다. 로컬 환경 변수(PATH, CONDA_PREFIX 등)는 원격으로 전달하지 않는다. SSH 비대화형 세션에는 conda/uv가 PATH에 없다.
- **결과물은 rtx5090에 남는다.** 자동 동기화는 MVP 제외.
- 따라서 **의존성(`--after-ok`)으로 연결된 작업은 같은 Host에 고정**한다(선행 작업이 원격이면 후속도 원격). 로컬에서 원격 결과가 필요한 후속 작업은 원격 허용 시에만 자동 배치하지 않는다.
- 코드/데이터 자동 동기화는 MVP에서 제외한다.

---

## 10. VRAM 프로파일링

### 10.1 예상 VRAM 결정 (MVP)

1. 사용자 지정 `--vram`
2. `--vram auto`: 같은 프로파일 키의 과거 **성공** 실행 중 최대 Peak
3. 둘 다 없으면 제출을 거부하고 `--vram` 지정을 요구한다.

첫 실행은 `--vram`이 필수이고, 그 실행 결과가 자동으로 프로파일이 되어 다음부터 `auto`를 쓸 수 있다. 별도의 Profiling Run, probe 실행, "유사 실험" 추정은 MVP에서 제외한다(향후 확장).

- **추정 요령 제공**: Agent가 첫 `--vram` 값을 합리적으로 정할 수 있도록 `gpuq help agents`에 추정 요령을 넣는다(§19.2).
- **모든 실행의 Peak 기록**: 성공/실패와 관계없이 모든 작업의 관측 Peak를 기록한다. 작업 종료 시 `wait`/`show` 요약에 **선언값 대비 관측 Peak**를 함께 표시한다(`peak 38.2G / declared 40.0G (96%)`). 선언값이 관측 Peak보다 지나치게 크면(예: 2배 이상) 다음 제출에 쓸 권장 값을 hint로 보여준다.

### 10.2 프로파일 키

명령어에서 모델/배치/정밀도를 자동 추출할 수 없고, 명령어 해시는 `--run-name ..._날짜` 같은 값 때문에 매번 달라진다. 따라서:

```text
key = (project, --profile-key 또는 --name, gpu_model, gpu_count)
```

GPU 모델이 다르면 다른 프로파일이다. 설정을 바꾼 실험은 `--profile-key`를 바꿔서 구분한다.

### 10.3 측정

NVML 폴링으로 작업별 current/peak/average를 기록한다. 폴링은 순간 Peak를 놓칠 수 있으므로 측정값을 절대 상한으로 보지 않는다. PyTorch 사용 시 `max_memory_allocated/reserved`를 선택적으로 수집한다.

### 10.4 OOM과 프로파일

- OOM으로 실패한 실행의 Peak는 실제 요구량의 **하한**이므로 성공 실행의 Peak와 섞지 않고 별도(`oom_peak`)로 기록한다.
- `oom_count`를 프로파일에 기록하고, `auto` 추정 시 OOM 이력이 있으면 `max(성공 Peak, oom_peak × 1.25)` 이상을 사용한다.

---

## 11. 작업 상태

| State | 설명 |
|---|---|
| PENDING | GPU 자원 대기 (재시도 대기 포함. `retry_count`로 구분) |
| BLOCKED | 선행 작업 미완료 / 환경 미충족 |
| RESERVED | 예약 완료, 실행 직전 |
| STARTING | 프로세스 기동 중 |
| RUNNING | 실행 중 |
| COMPLETED | 정상 종료 |
| FAILED | 실패 종료 |
| OOM | CUDA OOM으로 실패 |
| CANCELLED | 사용자 취소 |
| DEPENDENCY_FAILED | 선행 작업 실패/취소로 실행 불가 |

- **UNKNOWN은 상태가 아니라 플래그**(`host_unreachable` 또는 `state_uncertain`)로 둔다. 상태는 RUNNING을 유지하여 정보를 잃지 않는다.
- 전이: PENDING→RESERVED→STARTING→RUNNING→{COMPLETED, FAILED, OOM, CANCELLED}, PENDING/BLOCKED→CANCELLED, STARTING→FAILED, BLOCKED→DEPENDENCY_FAILED, OOM→PENDING(재시도).
- 선행 작업이 실패하면 후속은 자동 실행하지 않고 `DEPENDENCY_FAILED`가 된다.

---

## 12. 실행 및 프로세스 관리 (systemd 없음)

### 12.1 데몬

- `gpuq daemon start`: `setsid`로 터미널과 분리된 백그라운드 프로세스를 띄운다.
- **단일 실행**: `flock` 잠금 파일. 데몬이 죽으면 잠금이 자동 해제된다.
- **자동 기동**: CLI가 소켓에 연결하지 못하면 데몬을 직접 띄운다. 동시 호출은 같은 flock으로 직렬화된다. 부팅 후 자동 시작이 필요하면 사용자 crontab `@reboot`.

### 12.2 작업 실행: 작업당 shim 1개

```text
daemon ─spawn(setsid)─▶ gpuq-shim ─fork─▶ 작업 (python / torchrun / vllm ...)
                          └ waitpid → jobs/<id>/exit_code  (임시 파일 쓰고 rename)
```

- shim은 데몬의 자식이 아니므로 데몬 재시작과 무관하게 작업이 유지된다.
- 작업에 `GPUQ_JOB_ID=<id>`를 환경 변수로 넣고(작업 태그), 별도 세션/Process Group으로 실행한다.
- `PYTHONUNBUFFERED=1`을 기본 주입하여 실시간 로그가 보이게 한다.
- **비밀 값 보호**: 제출 시 캡처한 환경 변수는 권한 0600 파일/DB에 저장한다. 이름에 `TOKEN`, `KEY`, `SECRET`, `PASSWORD`, `CREDENTIAL`이 포함된 변수는 `show`, `--json`, 로그, 이벤트 등 **모든 출력에서 값을 가린다**(`HF_TOKEN=***`). Agent 대화 기록에 남지 않게 하기 위함이다.
- **로그 크기 상한**: 작업당 stdout/stderr 파일 크기 상한(기본 각 200 MiB)을 두고, 초과 시 앞부분을 잘라 마지막 부분을 보존한다. 잘림 사실은 `logs` 출력에 표시한다.
- **상태 파일 버전**: shim이 쓰는 `meta`, `exit_code` 등 상태 파일과 `gpuq-agent` 응답에 `format_version` 필드를 둔다. gpuq를 업그레이드해도 실행 중이던 옛 버전 shim의 파일을 새 데몬이 읽을 수 있어야 하며, 모르는 버전이면 작업을 `state_uncertain`으로 두고 예약을 유지한다.
- 작업 디렉터리 `jobs/<id>/`에 `meta`(PID, 시작 시각, boot_id, 세션 ID), `stdout`, `stderr`, `exit_code`를 둔다.
- 로컬과 원격이 같은 shim 코드를 사용한다.

### 12.3 원격 실행

- `ssh rtx5090 gpuq-agent launch <id> ...`가 shim을 `setsid`로 띄우고 즉시 반환한다. 표준 입출력은 모두 파일로 돌려 SSH가 끊겨도 작업이 유지되고 SSH 명령이 멈추지 않게 한다.
- **중복 실행 방지**: 원격 `jobs/<id>`를 `mkdir`(원자적)로 생성한다. 이미 있으면 재실행하지 않고 기존 상태를 반환한다(idempotent).
- 상태는 단발성 `gpuq-agent status`로 폴링한다(상주 데몬 없음).

### 12.4 취소

`gpuq cancel JOB_ID`는 명시적 요청 시에만 동작한다. 해당 작업 세션에 SIGTERM → 유예 후 SIGKILL, 이후 `GPUQ_JOB_ID`가 일치하고 소유자·시작 시각이 맞는 잔여 프로세스만 정리한다. 다른 작업/사용자 프로세스는 건드리지 않는다.

### 12.5 코드 변경 문제 (Agent 환경)

작업이 대기하는 동안 Agent가 저장소 코드를 바꿀 수 있다. 제출 시 **git HEAD와 미커밋 변경 여부를 기록**하고 `gpuq show`에 표시한다. 스냅샷 실행(`--snapshot`, git worktree)은 향후 확장.

---

## 13. CLI

### 13.1 submit

```bash
gpuq submit --project P --name N --vram 40G -- python experiment.py
gpuq submit --gpus 2 --vram 60G -- torchrun --nproc_per_node=2 experiment.py   # vram은 GPU당
gpuq submit --vram auto -- python experiment.py
gpuq submit --host rtx5090 --vram 20G -- python experiment.py
gpuq submit --vram 40G --margin 0.15 -- ...
gpuq submit --vram 40G --after-ok 1001,1002 -- python analysis.py
gpuq submit --idempotency-key KEY ...
gpuq submit --retry-on-oom / --no-retry / --max-oom-retries N ...
gpuq submit --profile-key KEY ...
gpuq submit --urgent ...          # 사용자가 지시한 경우에만 (§8.4A)

gpuq run --vram 4G -- python smoke.py   # 짧은 테스트용 동기 실행 (§13A.6A)
```

- `--project`를 생략하면 현재 git 저장소 이름을 사용한다.
- `--idempotency-key`: Agent가 응답을 못 받고 재시도해도 중복 작업이 생기지 않는다.
- 의존성은 `--after-ok`만 지원한다(선행 실패 시 `DEPENDENCY_FAILED`).

### 13.2 관리 명령

`status [--watch]`, `queue`, `jobs [--project]`, `show ID`, `logs ID [-f]`, `wait ID`, `cancel ID`, `retry ID [--vram X]`, `urgent ID`, `run`, `history`, `profiles`, `doctor`, `daemon start|stop|status`. 주요 명령은 `--json`을 지원한다.

### 13.3 `gpuq wait` 규약 (Agent 연동)

- `gpuq wait ID [--timeout SEC]` (여러 ID 가능).
- 종료 코드: `0` COMPLETED, `1` FAILED/OOM/CANCELLED/DEPENDENCY_FAILED, `2` timeout.
- Claude Code의 Bash 도구는 최대 10분만 대기하므로, Agent는 `gpuq wait`를 **`run_in_background`로 실행**하여 작업 종료 시 자동으로 깨어나게 한다. 반복 상태 확인이 필요 없다.

### 13.4 JSON 출력 예

```json
{"job_id": 1001, "status": "PENDING", "project": "protein-research",
 "estimated_peak_vram_mib": 40960, "reserved_vram_mib": 45056}
```

OOM 종료 시 `show --json`에는 아래를 포함하여 Agent가 판단할 수 있게 한다: `status: "OOM"`, 관측 Peak, 사용한 예약량, 자동 재시도 여부/횟수, OOM 로그 발췌, 권장 `retry` 명령.

---

## 13A. Agent 친화 인터페이스

### 13A.1 원칙

- **CLI 자체가 단일 출처(single source of truth)**: 사용법은 `gpuq help` 출력이 기준이며, CLAUDE.md·문서는 이를 가리키는 짧은 포인터만 둔다. 도움말은 Typer 명령 정의에서 생성하여 코드와 어긋나지 않게 한다.
- **비대화형**: 어떤 명령도 사용자 입력을 기다리지 않는다(확인 프롬프트 없음).
- **토큰 효율**: 기본 출력은 짧게, 상세는 옵션으로. 긴 출력은 잘라내고 잘렸다는 사실과 전체를 보는 방법을 함께 표시한다.
- **다음 행동 제시**: 출력과 오류에 "다음에 무엇을 하면 되는지"를 한 줄로 포함한다.

### 13A.1a 명령어 설계 규칙

Agent가 추측해서 입력해도 맞을 가능성이 높도록 일관성을 우선한다.

- **명명**: 명령은 짧은 동사 또는 명사 하나(`submit`, `wait`, `show`, `logs`, `cancel`, `retry`, `explain`, `jobs`, `queue`, `status`). 하위 명령 중첩은 `daemon start|stop|status`, `help <topic>`만 허용한다.
- **인자 위치 통일**: 대상 Job ID는 항상 첫 번째 위치 인자(`gpuq <cmd> ID`). 여러 ID를 받는 명령은 공백으로 구분(`gpuq wait 1001 1002`).
- **옵션 통일**: 같은 의미는 모든 명령에서 같은 이름(`--project`, `--json`, `--tail`, `--timeout`). 단축 옵션은 흔한 것만(`-f`, `-n`). 값 단위는 명시적 접미사(`40G`, `512M`, `30m`, `6h`).
- **관대한 입력**: `40G`/`40GB`/`40GiB`/`40g`를 모두 GiB로 해석한다. 오타 명령/옵션에는 "Did you mean ...?"를 제안한다. 잘못된 값에는 허용 형식 예시를 보여준다.
- **위험 명령의 안전장치**: 프롬프트 대신 명시적 대상 지정으로 보호한다(`cancel`은 ID 필수, 일괄 취소는 `--project P --all`처럼 범위를 명시해야 함).
- **멱등성**: 같은 요청을 다시 보내도 안전하게 한다(`cancel` 재호출은 성공, `submit`은 `--idempotency-key`, 이미 끝난 작업의 `wait`는 즉시 결과 반환).
- **`--` 구분자**: `submit`에서 `--` 뒤는 전부 사용자 명령으로 그대로 전달한다. `--`를 빠뜨리면 오류와 함께 올바른 예시를 보여준다.

### 13A.1b 출력 설계 규칙

- **첫 줄이 결론**: 첫 줄에 결과를 요약하고(`job 1001 submitted: RUNNING on local:1`) 세부 사항은 그 아래에 둔다.
- **안정적이고 파싱하기 쉬운 텍스트**: `key: value` 또는 고정 열 표. 장식용 박스·이모지·스피너 없음. 진행 표시는 TTY에서만 표시하고 stderr로 보낸다.
- **stdout/stderr 분리**: 결과는 stdout, 진단과 경고는 stderr. `--json` 사용 시 stdout에는 JSON만 출력한다.
- **ID와 상태 표기 통일**: 상태는 항상 대문자 상태명(`PENDING`, `OOM`), GPU는 `host:index`(`local:1`, `rtx5090:0`) 한 가지 형식만 사용한다.
- **상대값과 절대값 병기**: 시간은 `2h13m (since 2026-12-07T09:00Z)`처럼, 메모리는 `40.0G`와 JSON의 MiB 정수로.
- **빈 결과도 명시**: 결과가 없으면 빈 출력 대신 `no pending jobs for project 'X'`처럼 한 줄로 알린다.
- **잘림 표시**: 출력을 자를 때는 `... 1,240 more lines (gpuq logs 1001 --tail 2000)`처럼 남은 양과 전체 보기 명령을 표시한다.

### 13A.2 `gpuq` / `gpuq help` — Agent용 Quickstart

인자 없이 `gpuq` 또는 `gpuq help`를 실행하면 Agent가 그것만 읽고 바로 사용할 수 있는 요약을 출력한다(목표 60줄 이하, 색상 없음).

```text
gpuq — shared GPU queue. Submit GPU jobs here; never run them directly.

STATE   daemon: running | local:1 free 23.4G | local:2 free 5.9G | rtx5090 free 31.3G
        project 'protein-research' (from git): 2 running, 1 pending

WORKFLOW
  1. gpuq submit --vram 40G -- python train.py     # --vram = peak VRAM per GPU
  2. gpuq wait <ID>        (run in background; exit 0=ok 1=failed 2=timeout)
  3. gpuq show <ID>        gpuq logs <ID> --tail 50
  If a job stays pending: gpuq explain <ID>

KEY OPTIONS  --gpus N  --vram auto  --after-ok ID,..  --host rtx5090
             --margin F  --no-retry  --idempotency-key K  --json

RULES   don't pick GPU indices · don't poll · don't shrink batch/model/precision
MORE    gpuq help <command> | gpuq help --json | gpuq help agents
```

- 상단 `STATE`는 실시간 정보(데몬 상태, GPU별 가용량, 현재 프로젝트의 작업 수)다. 데몬이 꺼져 있으면 정적 도움말만 출력하고 자동 기동 여부를 안내한다.
- `gpuq help <command>`: 해당 명령의 옵션, 예시 2~3개, 종료 코드, 흔한 실수.
- `gpuq help --json`: 모든 명령/옵션/타입/기본값/상태값/종료 코드/오류 코드를 기계 판독용 스키마로 출력한다.
- `gpuq help agents`: §19.2의 정책 전문(VRAM 추정 요령, OOM 판단 기준, 메모리를 미리 잡는 프로그램 안내 포함).
- `gpuq --version`, `gpuq help --json`에는 `schema_version`을 포함한다.

### 13A.3 출력 형식

- 모든 조회/제출 명령은 `--json`을 지원하며, 환경 변수 `GPUQ_OUTPUT=json`으로 한 번에 기본값을 바꿀 수 있다.
- TTY가 아니면 색상과 Rich 표 장식을 끈다. 텍스트 출력은 형식을 자동으로 JSON으로 바꾸지 않는다(예측 가능성).
- JSON은 `schema_version`이 붙은 안정 스키마로 하고, 호환을 깨는 변경 시에만 버전을 올린다.
- 스트리밍(`status --watch --json`, `wait` 진행 상황)은 NDJSON(한 줄에 JSON 하나)으로 출력한다.
- 시각은 ISO 8601(UTC), 메모리는 MiB 정수와 사람이 읽는 값(`"40.0G"`)을 함께 제공한다.

### 13A.4 오류와 종료 코드

- 오류는 안정된 코드와 고치는 방법을 포함한다.

  ```text
  error[NO_PROFILE]: no VRAM profile for key 'protein-research/exp-01' on B200
  hint: pass --vram <peak>, e.g. --vram 40G  (profiles: gpuq profiles --project protein-research)
  ```

  ```json
  {"error": {"code": "NO_PROFILE", "message": "...", "hint": "pass --vram <peak> ..."}}
  ```

- 전체 명령 공통 종료 코드:

  | Code | 의미 |
  |---:|---|
  | 0 | 성공 (wait: COMPLETED) |
  | 1 | 작업 실패 (wait: FAILED/OOM/CANCELLED/DEPENDENCY_FAILED) |
  | 2 | timeout (wait) |
  | 3 | 사용법 오류 (잘못된 옵션/값) |
  | 4 | 대상 없음 (존재하지 않는 Job ID 등) |
  | 5 | 데몬 연결 불가 / 내부 오류 |

- 오류 코드 목록(`NO_PROFILE`, `VRAM_EXCEEDS_CAPACITY`, `HOST_NOT_ENABLED`, `UNKNOWN_DEPENDENCY`, `DAEMON_UNAVAILABLE` 등)은 `gpuq help --json`에 포함한다.

### 13A.5 대기 이유 설명과 사전 점검

Agent가 "왜 안 도는지" 확인하려고 반복 조회하지 않도록 한다.

- `gpuq explain ID`: PENDING/BLOCKED 이유를 구체적으로 출력한다.

  ```text
  job 1024 PENDING 2h13m: needs 66.0G reserved on 1 GPU
    local:1  effective free 23.4G   (short by 42.6G)
    local:2  effective free  5.9G   (short by 60.1G)
    rtx5090  not enabled for project 'protein-research'
  will start automatically when space frees up; drain kicks in after 6h
  ```

- `gpuq submit --dry-run`: 예약량 계산 결과, 현재 배치 가능 여부와 후보 GPU, 불가 시 이유를 보여주고 실제로 제출하지 않는다.
- 제출 결과에는 바로 시작됐는지, 대기 중이면 짧은 이유(`queued: no GPU has 66.0G free`)를 포함한다.

### 13A.6 토큰 절약형 조회

- `gpuq logs ID --tail N`(기본 50줄), `--grep PATTERN`, `--stderr`.
- **진행 바 정리**: tqdm 등이 `\r`로 한 줄을 덮어쓰는 출력은 `logs`에서 마지막 상태만 보여준다(원본 파일은 그대로 보존, `--raw`로 원본 출력). 한 줄이 지나치게 길면(기본 2000자) 잘라서 표시한다.
- `gpuq show ID`의 기본 출력은 핵심 필드만, `--full`로 전체.
- 실패한 작업의 `show`에는 stderr 마지막 몇 줄과 OOM 판정 근거를 자동으로 포함한다.
- `gpuq wait`는 종료 시 결과를 한 줄로 요약한다(`job 1001 COMPLETED in 1h02m, peak 38.2G`). 여러 ID를 받으며 `--any` 옵션을 지원한다.

### 13A.6A 짧은 테스트용 동기 실행 (`gpuq run`)

- `gpuq run [submit 옵션] -- COMMAND`: 제출 → 대기 → 실행 → 출력 스트리밍을 한 번에 수행하고, **`gpuq wait`와 같은 종료 코드**를 반환한다: 0 COMPLETED, 1 실패(FAILED/OOM/CANCELLED), 2 timeout. 작업의 실제 종료 코드는 출력과 `gpuq show ID`에 표시한다(rev.2.1). "import가 되는지", "1 step만 돌려보기" 같은 짧은 확인용이다.
- 스케줄링은 일반 작업과 동일하다(예약, 배치, 기아 방지 규칙 모두 적용). 즉시 배치가 불가하면 대기 이유를 stderr에 표시하며 기다린다.
- Agent의 Bash 도구 제한(최대 10분)을 고려하여 **짧은 작업 전용**임을 도움말에 명시한다. 기본 `--timeout 9m`; 시간이 초과되면 작업은 계속 실행되도록 두고 Job ID와 `gpuq wait` 안내를 출력한 뒤 종료 코드 2로 끝난다.
- Ctrl-C(SIGINT)는 대기만 중단하고 작업은 취소하지 않는다. 취소는 `gpuq cancel`로만 한다.

### 13A.7 프로젝트 연동 도구

- **연동 방식은 CLAUDE.md / AGENTS.md 블록으로 통일한다.** Claude Code와 ARIS 등 다른 Agent 모두 같은 방식으로 적용된다.
- `gpuq agent-setup`: 현재 프로젝트의 CLAUDE.md와 AGENTS.md(있는 파일, 없으면 CLAUDE.md 생성)에 마커(`<!-- gpuq:begin -->` ~ `<!-- gpuq:end -->`)로 감싼 짧은 블록을 추가하거나 갱신한다. 명시적으로 실행했을 때만 파일을 수정하며, 여러 번 실행해도 결과가 같다(멱등). `--claude`/`--agents`로 대상을 한정할 수 있다. (부록 B: 대상 선택 방식으로 변경)
- 블록은 5줄 내외로 유지하고 상세는 `gpuq help agents`를 가리킨다(§19). gpuq 버전이 올라가 블록 내용이 바뀌면 `gpuq doctor`가 오래된 블록을 알려준다.

---

## 14. 데이터베이스

SQLite WAL. 테이블: `jobs`, `gpu_reservations`, `vram_profiles`, `job_processes`, `job_dependencies`, `job_events`, `gpu_metrics`.

rev.1 대비 추가/변경 필드:

- `jobs`: `idempotency_key`, `profile_key`, `git_head`, `git_dirty`, `env`(제출 시 캡처, GPU 변수는 덮어씀, 비밀 값은 출력 시 마스킹), `retry_policy`, `retry_count`, `urgent`, `state_uncertain`(플래그), `boot_id`, `observed_peak_vram_mib`

**기록 정리**: 종료된 지 30일(설정 가능)이 지난 작업은 DB 행(`jobs`, `job_events`, `job_processes`, `gpu_reservations`)과 작업 디렉터리(로그 포함)를 함께 삭제한다. VRAM 프로파일(`vram_profiles`)은 삭제하지 않고 유지한다. 정리는 데몬이 하루 한 번 수행하며, 원격 작업 디렉터리도 `gpuq-agent`로 동일하게 정리한다.
- `vram_profiles`: `oom_peak_vram_mib` (성공 Peak와 분리)
- `gpu_metrics`: 저장 주기/보존 기간 설정(기본 10초/30일)

---

## 15. OOM 및 장애 대응

### 15.1 OOM 판정

종료 코드로는 판별할 수 없다. stderr에서 `OutOfMemoryError`, `CUDA out of memory`, `CUBLAS_STATUS_ALLOC_FAILED` 등의 패턴을 찾아 판정한다(패턴은 설정 가능).

### 15.2 OOM 처리와 재시도

처리 순서: 종료 확인 → OOM 로그/Peak 저장(`oom_peak`) → 프로파일 갱신 → 예약 해제 → 재시도 판단.

**재시도 정책: 기본 ON이며, Agent가 작업별로 판단한다.**

- 기본값: 예약량 ×1.25로 **1회** 자동 재시도 (`PENDING`, `retry_count=1`).
- Agent는 제출 시점에 작업 성격에 따라 `--no-retry`(결과 파일 덮어쓰기/손상 우려), `--max-oom-retries N`으로 조정한다. CLAUDE.md/AGENTS.md에 판단 기준을 명시한다(§19).
- 자동 재시도 후에도 OOM이면 `OOM` 상태로 종료하고, Agent가 `show --json`의 OOM 정보를 보고 `gpuq retry ID --vram X`로 수동 재시도할지 결정한다.
- 예약량 증가만으로 해결할 수 없는 OOM(예약이 이미 GPU 용량 이상)은 재시도하지 않는다.
- 어떤 경우에도 배치 크기 등 실험 설정은 변경하지 않는다.

### 15.3 외부 VRAM 증가

Effective Free를 재계산하고 신규 배치를 중단한다. 기존 작업/외부 프로세스는 건드리지 않고 위험 상황을 기록한다.

### 15.4 데몬 재시작 복구 (신규 배치는 복구 완료 후)

1. DB에서 미종료 작업 조회
2. 각 작업의 `jobs/<id>`를 확인:
   - `exit_code` 파일 존재 → 종료 확정, 종료 코드 처리
   - 없고 shim 생존(PID + 시작 시각 일치) → RUNNING 유지
   - **boot_id가 현재와 다름** → 재부팅으로 확실히 종료, 예약 해제
   - 그 외 → `state_uncertain` 플래그, **예약 유지**
3. 원격은 `gpuq-agent status`로 동일하게 확인
4. GPU 상태 재확인 후 스케줄링 재개

shim이 죽어 종료 코드를 잃은 경우 프로세스 추적과 예약은 유지하고 종료 코드만 "알 수 없음"으로 기록한다.

### 15.5 SSH 장애

원격 신규 배치 중단, 원격 작업 예약 유지, `host_unreachable` 플래그, 복구 후 동기화. 종료 근거가 확실할 때만 예약 해제. 원격 작업은 SSH와 독립적으로 유지된다.

---

## 16. 모니터링 / 대시보드

Rich 터미널 대시보드. 구분하여 표시: 전체 실제 사용량, 관리 작업 사용량, 외부 프로세스 사용량, 미사용 예약, 전체 예약, Effective Free, 실행/대기 작업 수, 프로젝트별 작업 수, 대기 시간, Peak VRAM, OOM 횟수, 종료 후 재배치 지연, drain 상태.

장기 통계: Actual / Managed / Committed VRAM Utilization과 시간 가중 평균. 예약량과 실제 사용량을 같은 지표로 취급하지 않는다.

---

## 17. 설정 파일 (`~/.config/gpuq/config.yaml`)

노출하지 않는 항목(불변 원칙, §1.3)은 제거하고 실제로 바뀔 수 있는 값만 둔다.

```yaml
hosts:
  local:
    type: local
    gpus:
      - {physical_index: 1, uuid: GPU-a49aac58-1076-d753-e327-f428a83fc3ea, model: B200}
      - {physical_index: 2, uuid: GPU-ef96b875-c754-c8ec-6ca5-1d8668842196, model: B200}
    safety_buffer_mib: 2048
  rtx5090:
    type: ssh
    hostname: rtx5090
    agent_path: ~/.local/bin/gpuq-agent
    gpus:
      - {physical_index: 0, model: RTX5090}
    safety_buffer_mib: 1024      # 데스크톱 세션 사용량이 작음(rev.2.1: 3072 → 1024)

scheduler:
  placement_policy: unified_pool     # unified_pool | local_first
  poll_interval_seconds: 2
  remote_poll_interval_seconds: 5
  solver_timeout_seconds: 1
  drain:
    enabled: true
    wait_threshold_seconds: 21600    # 6시간

memory:
  reservation_margin: 0.10
  oom_retry: true
  max_oom_retries: 1
  oom_reservation_multiplier: 1.25
  oom_patterns: [OutOfMemoryError, "CUDA out of memory", CUBLAS_STATUS_ALLOC_FAILED]

monitoring:
  metrics_interval_seconds: 10
  metrics_retention_days: 30

storage:
  database: ~/.local/share/gpuq/jobs.db
  jobs_dir: ~/.local/share/gpuq/jobs/
  job_retention_days: 30             # 종료 후 30일 지난 작업 기록·로그 삭제 (프로파일은 유지)
  log_max_bytes_per_stream: 209715200   # 200 MiB, 초과 시 앞부분 잘림
  socket: ~/.local/share/gpuq/gpuq.sock
```

프로젝트별 설정:

```yaml
projects:
  protein-research:
    local:   {working_directory: /path/local,  python: /path/venv/bin/python}
    rtx5090: {enabled: true, working_directory: /path/remote, python: /abs/path/venv/bin/python}
  unlearning:
    local:   {working_directory: /path/local, python: /path/venv/bin/python}
    rtx5090: {enabled: false}
```

---

## 18. 디렉터리 구조

```text
gpuq/
├── pyproject.toml  README.md  CLAUDE.md  AGENTS.md  PLAN-1.md
├── configs/        example.yaml  projects.example.yaml
├── src/gpuq/
│   ├── cli.py daemon.py config.py models.py database.py ipc.py
│   ├── scheduler/  engine.py optimizer.py reservation.py dependencies.py
│   ├── monitor/    nvml.py remote.py profiler.py metrics.py
│   ├── executor/   local.py remote.py shim.py process.py
│   ├── agent/      gpuq_agent.py      # 원격용, 표준 라이브러리만
│   ├── recovery/   oom.py reconcile.py
│   └── ui/         dashboard.py tables.py
├── tests/          unit/  integration/  simulation/
├── scripts/        install.sh  install_remote_agent.sh  baseline_log.sh
└── docs/           architecture.md cli_reference.md configuration.md
                    agent_integration.md troubleshooting.md
```

(`backfill.py`, `gpuq.service`는 제거.)

---

## 19. AI Coding Agent 연동 (CLAUDE.md / AGENTS.md 정책)

### 19.1 프로젝트에 넣는 짧은 블록 (`gpuq agent-setup`이 설치)

```markdown
<!-- gpuq:begin -->
## GPU jobs
All GPU work goes through `gpuq`. Never run GPU jobs directly (python, torchrun, nohup, ssh).
Run `gpuq` first to see current state and usage; `gpuq help agents` for the full policy.
Wait for jobs with `gpuq wait <ID>` in the background — do not poll.
<!-- gpuq:end -->
```

### 19.2 전체 정책 (`gpuq help agents` 출력 내용)

```markdown
# GPU Experiment Execution Policy

All GPU experiments must be submitted through the centralized gpuq scheduler.

## Submission
- Never launch GPU experiments directly (python, torchrun, nohup, ssh).
- Submit: gpuq submit --project NAME --vram GPU_PEAK_VRAM -- COMMAND
- Use --vram auto only when a profile for this experiment exists.
- For a new experiment, estimate --vram as peak VRAM per GPU:
  weights (params × bytes/param) + gradients + optimizer state (Adam fp32 ≈ 8 bytes/param)
  + activations (grows with batch × seq_len) + ~1–2G CUDA context/allocator overhead.
  For inference-only, count weights + KV cache + overhead. Round up modestly; do not pad wildly.
- After a job finishes, check "peak X / declared Y" in `gpuq wait`/`gpuq show` and use it
  to set --vram (or --vram auto) next time.
- Use `gpuq run` only for short checks (< 9 minutes); use submit + wait otherwise.
- Use --urgent ONLY when the user explicitly asks for that job to run first.
- Submit independent experiments together. Use --after-ok for dependent ones.
- Use --idempotency-key when a submit might be retried.
- Programs that preallocate GPU memory at startup hold that amount regardless of model size: declare the preallocated amount as --vram.

## Waiting
- Wait with `gpuq wait ID` run in the background (run_in_background); do not poll.
- Exit codes: 0 completed, 1 failed/oom/cancelled/dependency_failed, 2 timeout.

## OOM Handling (agent decides)
- Default: one automatic retry with 1.25x reservation.
- Use --no-retry if a re-run could overwrite or corrupt results.
- After a final OOM, read `gpuq show ID --json`; retry with `gpuq retry ID --vram X`
  only if the observed peak justifies it.
- Never reduce batch size, model size, dataset size, or precision without user approval.

## Restrictions
- Do not select physical GPU indices, poll GPU availability, or implement placement loops.
- Do not terminate other users' processes.
```

---

## 20. 단계별 구현 계획 (Agent 연동 우선 순서)

Agent가 상태 확인을 반복하지 않는 것이 가장 큰 가치이므로, 로컬 실행과 Agent 연동을 먼저 완성한다.

### Phase 0. 기준 데이터 (즉시)
- [ ] 로컬 GPU 1·2, rtx5090 nvidia-smi 로깅 시작 (도입 전 활용률 baseline)
- [ ] vLLM 사용 버전의 메모리 동작 확인, rtx5090 환경(경로/Python) 확인

### Phase 1. 인프라
- [ ] 프로젝트 초기화(pyproject, uv), CLI 골격, YAML 설정
- [ ] SQLite + 마이그레이션, Unix Socket IPC, 데몬(flock, setsid, CLI 자동 기동)
- [ ] NVML 모니터링, Allowlist + UUID 검증, `gpuq doctor`

완료: GPU 1·2만 조회·관리, CLI→데몬 제출, SQLite 저장.

### Phase 2. 로컬 스케줄러
- [ ] 상태 관리, 예약, Effective Free, Atomic Reservation, Multi-GPU 예약
- [ ] CP-SAT 배치 + BFD 대체, drain(기아 방지), `--urgent`
- [ ] 같은 GPU 기동 시차(startup stagger)
- [ ] 환경 변수 비밀 값 마스킹, 로그 크기 상한, 상태 파일 `format_version`
- [ ] 30일 기록 정리
- [ ] shim 기반 로컬 실행, 작업 태그, 로그, 종료 감지, 예약 해제와 즉시 재스케줄링
- [ ] 데몬 재시작 복구 (작업 유지, boot_id 판단, 예약 복구)
- [ ] 작업 취소

완료: 한 GPU 다중 작업, 동시 제출 충돌 없음, 데몬 재시작 후 작업 유지.

### Phase 3. Agent 연동 / CLI
- [ ] `wait`(종료 코드 규약), `--json`, `logs -f`, `show`, `queue`, `jobs`, `history`
- [ ] `gpuq run`(동기 실행), `logs`의 `\r` 진행 바 정리, 선언값 대비 관측 Peak 표시, VRAM 추정 요령(`help agents`)
- [ ] 의존성(`--after-ok`, DEPENDENCY_FAILED), `--idempotency-key`, git HEAD/dirty 기록
- [ ] `gpuq` / `gpuq help` Quickstart(실시간 STATE 포함), `help <command>`, `help --json`, `help agents`
- [ ] 오류 코드 + hint, 공통 종료 코드, `GPUQ_OUTPUT=json`, 비TTY 출력, NDJSON 스트리밍
- [ ] `gpuq explain`, `submit --dry-run`, `logs --tail/--grep`, 실패 작업 `show`의 stderr 요약
- [ ] 명령어/출력 설계 규칙(§13A.1a, §13A.1b) 적용: 인자·옵션 통일, 단위 관대 해석, "Did you mean", 첫 줄 결론, stdout/stderr 분리
- [ ] `gpuq agent-setup` (CLAUDE.md/AGENTS.md 마커 블록, 멱등), `doctor`의 오래된 블록 감지
- [ ] Rich 대시보드

완료: 여러 프로젝트가 독립 제출, Agent가 GPU 선택·폴링 불필요.

### Phase 4. VRAM 프로파일링 / OOM
- [ ] 작업별 Peak/Average 기록, 프로파일 저장/조회, `--vram auto`
- [ ] OOM 패턴 판정, `oom_peak` 분리 기록, 예약량 갱신, 재시도 정책(Agent 판단)

### Phase 5. 원격 GPU
- [ ] `gpuq-agent`(표준 라이브러리), SSH ControlMaster, 원격 GPU 조회
- [ ] 원격 실행(mkdir 기반 idempotent launch), 상태/로그/취소, 프로젝트별 환경 점검
- [ ] Unified Pool / Local First, 의존 작업 Host 고정
- [ ] SSH 장애 처리, 원격 상태 복구

### Phase 6. 검증 및 성능 평가
- [ ] Unit/Integration/Simulation 테스트 (§21), GPU Mock
- [ ] 허용된 GPU에서만 실제 Smoke Test, 4개 프로젝트 통합 테스트
- [ ] 도입 전 baseline 대비 VRAM 활용률 비교

---

## 21. 테스트 계획

| Test | 성공 기준 |
|---|---|
| GPU Isolation | 허용 외 GPU 사용 0건, UUID 불일치 시 차단, 환경 변수 충돌 방지, **할당 외 GPU 사용 사후 탐지** |
| Concurrent Submission | 100개 이상 동시 제출: ID 중복/예약 중복/작업 유실/중복 실행 0건, idempotency-key 동작 |
| VRAM Reservation | 미사용 예약 보호, 사용량 중복 차감 없음, 예약 초과 배치 없음 |
| Bin Packing | 소규모는 완전탐색과 CP-SAT 목적값 일치, 제약 충족, Timeout/예외 시 BFD 대체 |
| Backfill / Drain | 큰 작업이 불가해도 작은 작업 실행, 6시간 초과 작업에 대한 drain 동작과 해제, `--urgent`의 즉시 drain과 처리 순서 |
| Startup Stagger | 같은 GPU에서 기동 중인 작업이 있으면 다음 작업 시작 보류, 안정화/최대 대기 후 해제, 다른 GPU 영향 없음 |
| 비밀 값 / 로그 | 마스킹 대상 변수가 모든 출력에서 가려짐, 로그 크기 상한 동작, `\r` 진행 바 정리 |
| 업그레이드 / 정리 | 옛 `format_version` 상태 파일 읽기, 모르는 버전은 예약 유지, 30일 정리 후 프로파일 보존 |
| `gpuq run` | 종료 코드 규약(0 완료 / 1 실패, 실제 코드는 출력에 표시), timeout 시 작업 유지 + 종료 코드 2, Ctrl-C가 작업을 취소하지 않음 |
| External Process | 외부 증가 시 재계산·배치 중단, 외부 프로세스 종료 0건 |
| Recovery | **systemd 없이** 데몬 재시작 시 작업 유지, boot_id 판단, 예약 복구, 중복 실행 0건 |
| OOM | 패턴 판정, oom_peak 분리, 재시도 정책(기본/--no-retry/횟수), 설정 불변 |
| Remote Failure | SSH 단절 시 작업 유지·원격 배치 중단·예약 유지·복구 후 동기화·중복 실행 0건 |
| Agent `wait` | 종료 코드 규약, timeout, 백그라운드 실행 시나리오 |
| Agent 인터페이스 | `help` 출력 스냅샷 테스트와 길이 상한(60줄), `help --json`이 모든 명령·옵션·오류 코드를 포함, 모든 오류에 code+hint, 비대화형(프롬프트 0건), 비TTY 출력에 ANSI 코드 없음 |
| Agent 실사용 | 사전 지식이 없는 Agent에게 "`gpuq`를 실행해 보고 실험을 제출해라"만 지시했을 때 올바르게 submit → wait → logs를 수행하는지 확인 |

---

## 22. 성능 평가

- 비교 대상 (범위 축소): **기존 방식(도입 전 baseline)**, 시뮬레이터에서 **CP-SAT vs BFD**. FIFO/First Fit/Best Fit 비교는 선택.
- 지표: 시간 가중 실제 VRAM 활용률, Managed 활용률, Committed 활용률, 유휴 가용 VRAM, 파편화, 동시 실행 작업 수, 재배치 지연(목표 5초), 예약 충돌 0, 허용 외 GPU 사용 0, 중복 실행 0, 외부 프로세스 종료 0, 설정 임의 변경 0, **Agent의 GPU 상태 확인 횟수**.
- 연산 속도와 개별 실험 완료 시간은 성공 기준이 아니다. 예약률 상승만으로 개선으로 판단하지 않는다.

---

## 23. 최종 성공 기준

- [ ] 로컬 GPU 1, 2만 사용 / RTX 5090 원격 실행 지원
- [ ] 한 GPU 다중 작업, 실질 가용 VRAM 정확 계산, 미사용 예약 보호
- [ ] 동시 제출 시 예약 충돌 없음, 대기열 전체 최적 배치, Multi-GPU, backfill
- [ ] 6시간 이상 대기 작업의 기아 방지(drain)
- [ ] 작업 종료 후 5초 이내 재배치
- [ ] Peak VRAM 자동 기록, 프로파일 재사용, OOM 정책(Agent 판단) 동작
- [ ] systemd 없이 데몬 재시작 후 작업 유지·상태 복구
- [ ] SSH 장애 시 중복 실행 방지, 외부 프로세스 보호, 설정 임의 변경 없음
- [ ] `gpuq wait`(백그라운드)로 Agent 폴링 제거
- [ ] 사전 지식이 없는 Agent가 `gpuq` 출력만 보고 제출·대기·결과 확인을 올바르게 수행
- [ ] 4개 이상 프로젝트 동시 사용, baseline 대비 시간 평균 VRAM 활용률 개선

---

## 24. 한계

- **외부 사용자/프로세스**: 논리 예약을 준수하지 않으므로 OOM이 발생할 수 있다.
- **vLLM류 선점 할당**: 다른 작업의 미사용 예약 공간을 차지할 수 있다.
- **VRAM 추정 오차**: 과거 기록과 마진으로도 OOM을 완전히 막을 수 없다.
- **비선점**: 전역 최적 배치를 보장하지 않는다. 최적화는 실행 중 작업을 고정한 상태의 신규 배치로 한정한다.
- **Peak 기반 예약**: Peak 이하 구간에서 유휴 메모리가 생긴다.
- **원격**: 코드/데이터/환경이 준비된 프로젝트만 가능, 결과물은 rtx5090에 남는다.
- **태그 추적의 한계**: 자식이 `setsid`와 환경 변수 제거를 모두 하면 추적에서 빠진다(일반 ML 워크로드에서는 드묾). shim이 죽으면 종료 코드를 잃을 수 있다.
- **OS 수준 GPU 접근 차단 불가**: Allowlist는 gpuq로 제출된 정상 작업에 적용되며, 우회는 사후 탐지로만 대응한다.

---

## 25. 향후 확장 (핵심 안정화 이전에는 구현하지 않음)

Profiling Run과 유사 실험 추정, 단계별 VRAM 프로파일링, 동적 예약 조정, `--snapshot`(git worktree), 자동 코드/데이터 동기화, 프로젝트별 우선순위, Web Dashboard, 완료 알림, Agent 완료 이벤트 연동, 추가 Host 등록, 멀티유저 지원.

---

## 26. 구현 에이전트 작업 지침

1. 구현 전 서버 GPU/CUDA/Python/SSH/권한을 확인한다(Phase 0).
2. 기존 서버 설정과 다른 작업을 변경하지 않는다.
3. Phase 순서대로 구현하고, 각 Phase 완료 시 테스트를 작성·실행한다.
4. Mock 테스트를 우선하고, 실제 GPU 테스트는 허용된 GPU에서만, VRAM을 불필요하게 점유하지 않는다.
5. 실행/예약의 안정성을 UI보다 우선한다.
6. 설계 변경은 문서에 기록하고, 검증되지 않은 기능을 완료로 표시하지 않는다.
7. 최종적으로 설치/사용/설정/장애 대응을 README.md에 작성한다.

목표는 범용 HPC 스케줄러가 아니라, 여러 AI 연구 프로젝트가 공유하는 경량 중앙 작업 대기열로서 실제 가용 VRAM을 효율적으로 활용하는 것이다.

---

## 부록 A. rev.1 → rev.2 변경 요약

| 구분 | 변경 |
|---|---|
| 실행 | systemd --user 제거 → flock 데몬 + 작업당 shim + 작업 태그 + boot_id |
| 원격 | 상주 Worker → 단발성 `gpuq-agent`(표준 라이브러리), mkdir 기반 idempotent |
| 스케줄링 | drain 기본 ON(6시간), backfill 모듈 제거, 타이브레이커를 목적함수 가중치로 통합, Solver 3단 구조 단순화 |
| 상태 | 14개 → 10개, UNKNOWN은 플래그, DEPENDENCY_FAILED 추가, SUBMITTED/RETRY_PENDING/PROFILING* 제거 |
| 프로파일링 | Profiling Run/유사 실험 MVP 제외, 키를 (project, profile-key/name, gpu_model, gpu_count)로 변경, oom_peak 분리 |
| OOM | 패턴 기반 판정 정의, 기본 재시도 ON이되 Agent가 작업별로 판단(`--no-retry`, `--max-oom-retries`, `retry --vram`) |
| 원격 | 공유 스토리지 없음 가정: 프로젝트별 명시 허용, 의존 작업 Host 고정, 결과는 rtx5090에 잔류 |
| 추가 | idempotency-key, git HEAD/dirty 기록, `wait` 종료 코드 규약과 백그라운드 사용, vLLM 마진/Host 고정, 할당 외 GPU 사후 탐지, Host별 안전 여유분, baseline 로깅(Phase 0) |
| 추가 (2차) | `--urgent`(사용자 지시 시만), 같은 GPU 기동 시차, VRAM 추정 요령 + 선언값 대비 관측 Peak 표시, 비밀 값 마스킹, 로그 크기 상한과 `\r` 정리, `gpuq run`, 상태 파일 `format_version`, 30일 기록 정리(프로파일 유지). vLLM은 배치 작업으로 취급(서비스 유형 불필요) |
| 제거 | 구현되지 않을 설정 플래그(불변 원칙으로 이동), 전역 `export CUDA_VISIBLE_DEVICES=1,2` 예시, UUID 기반 CUDA_VISIBLE_DEVICES, 6개 알고리즘 비교 |
| 순서 | Agent 연동(Phase 3)을 원격(Phase 5)보다 앞으로 |
| Agent 친화 | §13A 신설: CLI가 단일 출처인 자기 설명형 `gpuq`/`help`(+`--json`, `agents`), 오류 코드+hint, 공통 종료 코드, `explain`, `--dry-run`, 토큰 절약형 조회, `agent-setup`(CLAUDE.md/AGENTS.md 마커 블록). CLAUDE.md에는 짧은 포인터만 둠. §1.2A로 "Agent 우선 인터페이스"를 목표로 격상, 명령어/출력 설계 규칙(§13A.1a/b) 추가 |
| 사용자 범위 | `<user>` 단독, 소켓 0600 |

## 부록 B. rev.2.1 승인 변경 (2026-12-08)

| 구분 | 변경 |
|---|---|
| `gpuq run` | 작업의 실제 종료 코드 대신 `wait`와 같은 규약(0/1/2)을 반환한다. 실제 코드는 출력과 `show`에 표시한다 (§13A.6A) |
| OOM 재시도 | 재시도는 같은 job ID를 쓴다. 이전 시도의 작업 디렉터리는 `jobs/failed/<id>.a<k>`로 옮긴다. `failed/` 아래는 모두 끝난 시도라 통째로 지워도 된다. 30일 정리 대상에도 포함한다 |
| 작업 시작 대기 | shim이 작업을 시작할 때까지 최대 5분 기다린다(이전 30초). 시작은 데몬 tick 밖(백그라운드)에서 진행하므로 그동안 제출·취소·배치는 막히지 않는다. 예약은 결과가 나올 때까지 유지하고, 그사이 취소하면 시작 직후 취소한다 |
| 원격 정리 | 하루 한 번 정리 시 작업별 삭제에 더해 각 원격 Host에서 `gpuq-agent cleanup --older-than-days 30`을 실행한다(DB 행이 없어진 디렉터리, `failed/` 포함). 실행 중이거나 상태를 모르는 작업은 지우지 않는다 |
| vLLM | gpuq는 vLLM을 따로 다루지 않는다. vLLM 전용 안내(표준 util 값, `--margin 0`, Host 고정)를 빼고 "미리 잡는 양을 `--vram`으로 선언"이라는 일반 규칙만 둔다. vLLM이 시작 중 실패하는 것은 일반 작업 실패로 처리하고 Agent가 판단한다 |
| 안전 여유분 | rtx5090 3072 → 1024 MiB (데스크톱 세션 사용량이 작음) |
| 비밀 값 | `spec.json`(0600)이 정리 전까지 env(비밀 포함)를 보관하는 것은 허용한다 |
| GPU UUID | 로컬 GPU의 `uuid`를 필수에서 선택으로 바꾼다. Allowlist는 nvidia-smi index 목록이고, `uuid`를 적은 GPU만 index↔UUID를 검증한다(불일치 시 사용 중단). 사용자가 자기 GPU 번호를 알고 있으므로 UUID 복사 부담을 없앤다(§3 UUID 기준 문구를 대체) |
| 설정 반영 | 데몬이 설정 파일을 2초마다 확인해 바뀌면 다시 읽는다(재시작 불필요). GPU/Host 추가는 바로 배치 대상이 되고, 제거하면 새 배치만 멈추며 이미 실행 중인 작업은 끝까지 추적한다. 잘못된 파일이면 이전 설정을 유지하고 `gpuq doctor`가 오류로 알린다. `storage` 경로만 재시작해야 반영된다 |
| 데몬 수명 | 자동 시작 시 `systemd-run --user --collect --service-type=exec -p KillMode=process -p OOMPolicy=continue -p TasksMax=infinity`로 데몬을 transient user service(`gpuq-daemon-<rand>.service`)로 띄운다. 설치하는 unit 파일은 없다. setsid나 `--scope`로는 부족하다: Agent 실행기(orca-provider-exec)가 subreaper로서 세션 종료 시 자기 프로세스 트리 전체를 죽이기 때문이다(2026-12-21 scope 방식 데몬이 그렇게 죽음). service는 systemd가 fork하므로 트리 밖이다. flock은 데몬이 직접 잡는다(시작한 쪽이 놓을 때까지 최대 15초 대기). `KillMode=process`라 데몬을 멈춰도 작업은 계속된다. systemd를 쓸 수 없으면 기존 분리 실행으로 돌아가고 `gpuq doctor`가 경고한다. linger는 확인만 한다. `GPUQ_SYSTEMD=0`으로 끈다 |
| agent-setup 대상 | `gpuq agent-setup claude`(CLAUDE.md) / `codex`(AGENTS.md) / `all`(둘 다)로 대상을 고른다. 인자 없이 실행하면 이미 gpuq 블록이 있는 파일만 갱신하고, 블록이 있는 파일이 없으면 사용법 오류(종료 코드 3)로 선택을 요구한다. `--claude`/`--agents`는 없앴다. 실제 시험에서 기본 동작이 CLAUDE.md만 만들어 Codex 프로젝트에 따로 `--agents`가 필요했던 것이 계기 |
