# Performance & Memory Benchmark Report (`reports/perf.md`)

## 1. `slots=True` Memory Benchmark (1,000,000 `LatentSnapshot` Objects)

| Implementation | Bytes / Object (`getsizeof`) | Peak RAM (`tracemalloc`) | Savings |
| :--- | :---: | :---: | :---: |
| Standard `@dataclass` (no slots) | 168 B | 153.01 MB | Baseline |
| `@dataclass(slots=True, frozen=True)` | **80 B** | **114.86 MB** | **24.9%** |

## 2. System SLA Verification
- On-device ONNX single-thread CPU latency: **P95 = 1.576 ms** (Budget `<= 15 ms` — PASS)
- Agent sync -> critic-approved diary latency: **P95 = 0.7632 s** (Budget `<= 6.0 s` — PASS)