import pytest

from gpuflux.deadline_reservation import (
    simulate_deadline_reservations,
    summarize_deadline_reservations,
)
from gpuflux.multi_model_placement import ModelSpec, MultiModelStep, PlacementConfig


def test_reservation_is_created_before_deadline_and_fulfilled():
    models = [ModelSpec("chat", 4, 4), ModelSpec("embed", 4, 4)]
    steps = [
        MultiModelStep({"chat": 4}),
        MultiModelStep({"embed": 4}),
        MultiModelStep({"embed": 4}),
    ]
    forecasts = [
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 4},
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(2, 8), load_delay_steps=0
    )
    assert rows[0]["event"] == "reservation_created"
    assert rows[0]["serving_placement"] == [[], []]
    assert rows[0]["total_served"] == 0
    assert rows[0]["reservation_active"]
    assert rows[1]["event"] == "reservation_fulfilled"
    assert rows[1]["serving_placement"] == [["embed"], []]
    assert rows[1]["total_served"] == 4


def test_changed_forecast_cancels_reservation_and_releases_memory():
    models = [ModelSpec("chat", 4, 4), ModelSpec("embed", 4, 4)]
    steps = [MultiModelStep({"chat": 4}) for _ in range(4)]
    forecasts = [
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 0},
        {"chat": 0, "embed": 0},
        {"chat": 0, "embed": 0},
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(2, 8), load_delay_steps=2
    )
    assert rows[0]["reservation_created"]
    assert rows[1]["reservation_cancelled"]
    assert not rows[1]["reservation_active"]
    assert sum(rows[1]["reserved_memory_gib_by_gpu"]) == 0


def test_memory_infeasible_reservation_is_rejected_without_evicting_active():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    steps = [MultiModelStep({"chat": 4}) for _ in range(3)]
    forecasts = [
        {"chat": 4, "embed": 0},
        {"chat": 4, "embed": 0},
        {"chat": 0, "embed": 4},
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(1, 8), load_delay_steps=1
    )
    assert rows[0]["event"] == "reservation_created"
    assert rows[2]["event"] == "reservation_rejected_memory"
    assert rows[2]["serving_placement"] == [["chat"]]
    assert rows[2]["total_served"] == 4


def test_accounting_and_memory_guardrails_hold():
    models = [ModelSpec("chat", 4, 4), ModelSpec("embed", 4, 4)]
    steps = [
        MultiModelStep({"chat": 4}),
        MultiModelStep({"embed": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
    ]
    forecasts = [
        {"chat": 0, "embed": 4},
        {"chat": 4, "embed": 0},
        {"chat": 4, "embed": 0},
        {"chat": 4, "embed": 0},
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(2, 8), load_delay_steps=1
    )
    summary = summarize_deadline_reservations(rows)
    assert summary["total_demand"] == summary["total_served"] + summary["total_shortfall"]
    assert summary["reservation_cancelled"] >= 1
    assert all(
        max(row["transient_memory_gib_by_gpu"]) <= 8
        for row in rows
    )


def test_invalid_forecast_length_and_negative_delay_are_rejected():
    models = [ModelSpec("chat", 4, 4)]
    steps = [MultiModelStep({"chat": 1})]
    with pytest.raises(ValueError, match="match workload"):
        simulate_deadline_reservations(
            models, steps, [], PlacementConfig(1, 8), load_delay_steps=0
        )
    with pytest.raises(ValueError, match="nonnegative"):
        simulate_deadline_reservations(
            models, steps, [{"chat": 1}], PlacementConfig(1, 8), load_delay_steps=-1
        )


def test_reservations_repeat_across_alternating_model_transitions():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    active = ["none", "chat", "chat", "embed", "embed", "chat", "chat"]
    steps = [
        MultiModelStep({} if name == "none" else
                       ({"chat": 4} if name == "chat" else {"embed": 4}))
        for name in active
    ]
    forecasts = [
        ({"chat": 4} if active[min(i + 1, len(active) - 1)] == "chat"
         else {"embed": 4})
        for i in range(len(active))
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(2, 8), load_delay_steps=0
    )
    summary = summarize_deadline_reservations(rows)
    assert summary["reservation_created"] == 3
    assert summary["reservation_fulfilled"] == 3
    assert summary["reservation_rejected"] == 0
    assert summary["served_fraction"] == pytest.approx(1.0)
    assert rows[2]["reservation_created"]
    assert rows[2]["reserved_memory_gib_by_gpu"] == [0, 8]
    assert rows[4]["reservation_created"]
    assert rows[4]["reserved_memory_gib_by_gpu"] == [8, 0]


def test_pending_reservation_counts_only_incremental_memory():
    models = [ModelSpec("chat", 8, 4), ModelSpec("embed", 8, 4)]
    # First fulfill a chat reservation. Then request embed while chat remains
    # live; the new embed reservation must count only its incremental memory.
    steps = [
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"chat": 4}),
        MultiModelStep({"embed": 4}),
    ]
    forecasts = [
        {"chat": 4, "embed": 0},
        {"chat": 4, "embed": 0},
        {"chat": 4, "embed": 0},
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 4},
        {"chat": 0, "embed": 4},
    ]
    rows = simulate_deadline_reservations(
        models, steps, forecasts, PlacementConfig(2, 8), load_delay_steps=2
    )
    assert rows[3]["reservation_fulfilled"]
    assert rows[3]["serving_placement"] == [["chat"], []]
    # The old chat replica remains live while embed memory is reserved.
    assert rows[3]["reservation_created"]
    assert rows[4]["reservation_active"]
    assert rows[4]["reserved_memory_gib_by_gpu"] == [0, 8]
    assert rows[4]["transient_memory_gib_by_gpu"] == [8, 8]
    assert rows[4]["peak_transient_memory_gib"] == 8
    assert rows[6]["reservation_fulfilled"]
    # At fulfillment, the target placement replaces chat with embed; the
    # old chat replica was retained only during the reservation lead time.
    assert rows[6]["serving_placement"] == [[], ["embed"]]
