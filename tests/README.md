# Tests

Run the simulator unit and runner tests from the repository root:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

The tests cover event ordering, configuration validation, transactional model
eviction, per-model FIFO ordering, warm-replica execution and the online
scale-up event lifecycle.
