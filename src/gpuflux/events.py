"""Deterministic discrete-event engine."""

import heapq
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass(order=True)
class SimulationEvent:
    time: float
    event_id: int
    event_type: str = field(compare=False)
    payload: Any = field(compare=False, default=None)


class EventEngine:
    def __init__(self):
        self.current_time = 0.0
        self.event_queue = []
        self.next_event_id = 0
        self.processed_events = 0

    def schedule(self, event_time, event_type, payload=None):
        event_time = float(event_time)
        if event_time < self.current_time:
            raise ValueError("Cannot schedule an event in the past.")
        if not event_type:
            raise ValueError("event_type is required")
        event = SimulationEvent(
            time=event_time,
            event_id=self.next_event_id,
            event_type=event_type,
            payload=payload,
        )
        heapq.heappush(self.event_queue, event)
        self.next_event_id += 1
        return event.event_id

    def run(self, event_handler: Callable, until=float("inf")):
        until = float(until)
        if until < self.current_time:
            raise ValueError("until cannot be earlier than current_time")

        while self.event_queue:
            event = heapq.heappop(self.event_queue)
            if event.time > until:
                heapq.heappush(self.event_queue, event)
                break
            self.current_time = event.time
            event_handler(event, self)
            self.processed_events += 1

        return {
            "final_time": self.current_time,
            "processed_events": self.processed_events,
            "remaining_events": len(self.event_queue),
        }
