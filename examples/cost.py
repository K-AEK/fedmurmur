"""Measure what one secure sum costs as the group and the model grow."""

import time

import numpy as np

from fedmurmur import Federation

print(f"{'agents':>7}{'parameters':>12}{'seconds':>9}{'MB per agent':>14}")
for agents in (10, 30, 100):
    for size in (1_000, 100_000):
        federation = Federation({f"a{i}": None for i in range(agents)})
        values = federation.cohort().map(lambda _, size=size: np.ones(size))
        start = time.perf_counter()
        values.sum()
        seconds = time.perf_counter() - start
        megabytes = federation.traffic.bytes / agents / 1e6
        print(f"{agents:>7}{size:>12,}{seconds:>9.2f}{megabytes:>14.2f}")
