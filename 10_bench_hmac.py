"""Micro-benchmark of HMAC-SHA256 sign/verify on this machine (laptop, NOT an MCU).
Run: python src/10_bench_hmac.py"""
import hashlib
import hmac
import time
import numpy as np
from config import *
from mqtt_common import KEY, _mac, make_wire

body = make_wire(1, 1, 0.5, "none")[:-(64 + 1)]
tag = _mac(KEY, TOPIC, body)
N, REPS = 100_000, 7

def bench(fn):
    out = []
    for _ in range(REPS):
        t = time.perf_counter_ns()
        for _ in range(N):
            fn()
        out.append((time.perf_counter_ns() - t) / N / 1e3)   # microseconds per call
    return np.mean(out), np.std(out, ddof=1)

for name, fn in [("sha256 only", lambda: hashlib.sha256(body).digest()),
                 ("hmac sign", lambda: _mac(KEY, TOPIC, body)),
                 ("hmac verify (recompute+compare)", lambda: hmac.compare_digest(_mac(KEY, TOPIC, body), tag))]:
    m, s = bench(fn)
    print(f"{name:34s} {m:8.3f} +/- {s:6.3f} us   (body {len(body)} B, {REPS} reps x {N} calls)")
