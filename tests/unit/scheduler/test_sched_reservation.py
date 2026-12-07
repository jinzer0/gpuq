from __future__ import annotations

from sched_helpers import G, gpu, inp, job

from gpuq.contracts.models import GpuRef, Reservation
from gpuq.scheduler.reservation import (
    DEFAULT_PROJECT_HOSTS,
    build_candidate,
    compute_gpu_states,
    pending_reservations,
)

L1 = GpuRef("local", 1)


def _eff(i):
    return compute_gpu_states(i)[L1].effective_free_mib


def test_no_double_subtraction_of_actual_usage():
    # 40G used by the running job (already in physical free); reservation 50G, current 40G.
    i = inp(
        [gpu(free_g=140, total_g=180)],
        reservations=[Reservation(1, L1, 50 * G, current_mib=40 * G)],
    )
    assert pending_reservations(i)[L1] == 10 * G
    assert _eff(i) == 130 * G  # 140 - 10, not 140 - 50


def test_unused_reservation_is_protected():
    i = inp([gpu(free_g=180)], reservations=[Reservation(1, L1, 50 * G, current_mib=0)])
    assert _eff(i) == 130 * G


def test_usage_above_reservation_clamped_to_zero():
    i = inp([gpu(free_g=100)], reservations=[Reservation(1, L1, 50 * G, current_mib=70 * G)])
    assert pending_reservations(i)[L1] == 0
    assert _eff(i) == 100 * G


def test_unreliable_attribution_assumes_zero_current():
    i = inp(
        [gpu(free_g=140)],
        reservations=[Reservation(1, L1, 50 * G, current_mib=40 * G, attribution_reliable=False)],
    )
    assert _eff(i) == 90 * G


def test_reservations_sum_and_other_gpus_unaffected():
    i = inp(
        [gpu(index=1, free_g=100), gpu(index=2, free_g=100)],
        reservations=[
            Reservation(1, L1, 30 * G, current_mib=10 * G),
            Reservation(2, L1, 20 * G),
        ],
    )
    st = compute_gpu_states(i)
    assert st[L1].effective_free_mib == (100 - 20 - 20) * G
    assert st[GpuRef("local", 2)].effective_free_mib == 100 * G


def test_safety_buffer_per_host_and_clamp():
    i = inp(
        [gpu(index=1, free_g=10), gpu("r", 0, free_g=100)],
        safety={"local": 20 * G, "r": 5 * G},
    )
    st = compute_gpu_states(i)
    assert st[L1].effective_free_mib == 0
    assert st[GpuRef("r", 0)].effective_free_mib == 95 * G
    assert st[L1].capacity_mib == 160 * G


def test_not_ok_gpu_has_zero_effective_free():
    i = inp([gpu(free_g=100, ok=False)])
    st = compute_gpu_states(i)[L1]
    assert st.effective_free_mib == 0 and not st.ok


def test_reservation_on_unknown_gpu_ignored():
    i = inp([gpu(free_g=100)], reservations=[Reservation(1, GpuRef("x", 9), 50 * G)])
    assert _eff(i) == 100 * G


def test_candidate_project_and_pin_rules():
    gpus = [gpu(index=1), gpu("rtx", 0)]
    i = inp(gpus, project_hosts={"proj": frozenset({"local"})})
    st = compute_gpu_states(i)
    c = build_candidate(job(1), i, st)
    assert c.eligible == (GpuRef("local", 1),)
    assert "not enabled for project 'proj'" in c.static_reasons[GpuRef("rtx", 0)]

    i = inp(gpus, project_hosts={"proj": frozenset({"local", "rtx"})})
    c = build_candidate(job(1, host="rtx"), i, st)
    assert c.eligible == (GpuRef("rtx", 0),)
    assert c.static_reasons[L1] == "pinned to host rtx"


def test_candidate_unknown_project_defaults_to_local():
    assert DEFAULT_PROJECT_HOSTS == {"local"}
    i = inp([gpu(index=1), gpu("rtx", 0)], project_hosts={})
    c = build_candidate(job(1), i, compute_gpu_states(i))
    assert c.eligible == (GpuRef("local", 1),)


def test_candidate_skips_failed_gpu_and_uses_authoritative_reservation():
    i = inp([gpu(index=1, ok=False), gpu(index=2)])
    j = job(1, peak_g=10, margin=0.5)
    c = build_candidate(j, i, compute_gpu_states(i))
    assert c.eligible == (GpuRef("local", 2),)
    assert c.static_reasons[L1] == "gpu query failed"
    assert c.reserved_mib == j.reserved_mib_per_gpu == 15 * G
    assert c.value == 10 * G  # peak, not reservation
