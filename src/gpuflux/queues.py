"""Per-model FIFO queues and queue inspection helpers."""

from collections import deque


class RequestQueueManager:
    def __init__(self, model_ids):
        ids = list(model_ids)
        if len(ids) != len(set(ids)):
            raise ValueError("model_ids must be unique")
        self.queues = {model_id: deque() for model_id in ids}

    def enqueue(self, request):
        if request.model_id not in self.queues:
            raise ValueError(f"Unknown model: {request.model_id}")
        queue = self.queues[request.model_id]
        if queue and request.arrival_time < queue[-1].arrival_time:
            raise ValueError("Requests must be enqueued in arrival order per model")
        queue.append(request)

    def peek_next_fifo(self):
        candidates = [q[0] for q in self.queues.values() if q]
        if not candidates:
            return None
        return min(candidates, key=lambda r: (r.arrival_time, r.request_id))

    def pop_next_fifo(self):
        request = self.peek_next_fifo()
        if request is None:
            return None
        return self.queues[request.model_id].popleft()

    def total_queued(self):
        return sum(len(queue) for queue in self.queues.values())

    def queue_lengths(self):
        return {model_id: len(queue) for model_id, queue in self.queues.items()}

    def is_empty(self):
        return self.total_queued() == 0
