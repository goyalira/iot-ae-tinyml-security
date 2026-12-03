"""Connection setup, TLS handshake and per-message latency for: plain, tls, tls_hmac.
Needs Mosquitto running (see README). Stop-and-wait, QoS 0, publisher and subscriber in one process.
Latency = from just before message construction/signing until after subscriber-side verification.
Run: python src/11_bench_mqtt.py --runs 5 --n 1000 --conn 30"""
import argparse
import random
import socket
import ssl
import threading
import time
import numpy as np
import pandas as pd
from config import *
from mqtt_common import *

CFG = {"plain": (PORT_PLAIN, False, "none"),
       "tls": (PORT_TLS, True, "none"),
       "tls_hmac": (PORT_TLS, True, "hmac")}
MS = 1e-6


def connect_once(cfg):
    port, tls, _ = CFG[cfg]
    c = new_client(f"c{time.time_ns()}", tls)
    ev = threading.Event()
    c.on_connect = lambda *a: ev.set()
    t0 = time.perf_counter_ns()
    c.connect(BROKER_HOST, port, keepalive=60)       # TCP (+ TLS handshake)
    c.loop_start()
    ok = ev.wait(5)                                   # until CONNACK
    t1 = time.perf_counter_ns()
    ver = ""
    if tls and ok and c.socket() is not None:
        ver = c.socket().version()
    c.loop_stop(); c.disconnect()
    return (t1 - t0) * MS, ver


def raw_handshake(n):
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_verify_locations(str(CA))
    out = []
    for _ in range(n):
        t0 = time.perf_counter_ns()
        s = socket.create_connection((BROKER_HOST, PORT_TLS))
        t1 = time.perf_counter_ns()
        ss = ctx.wrap_socket(s, server_hostname=BROKER_HOST)   # TLS handshake only
        t2 = time.perf_counter_ns()
        out.append(dict(tcp_ms=(t1 - t0) * MS, tls_ms=(t2 - t1) * MS,
                        version=ss.version(), cipher=ss.cipher()[0]))
        ss.close()
    return pd.DataFrame(out)


def run_messages(cfg, n, warm):
    port, tls, mode = CFG[cfg]
    pub, sub = new_client("pub", tls), new_client("sub", tls)
    ver, ev, rec = Verifier(mode), threading.Event(), {}

    def on_msg(c, u, m):
        a = time.perf_counter_ns()
        r = ver.check(m.topic, m.payload)
        b = time.perf_counter_ns()
        rec.update(res=r, verify_ns=b - a, done=b)
        ev.set()

    sub.on_message = on_msg
    sub.connect(BROKER_HOST, port); sub.loop_start(); sub.subscribe(TOPIC, qos=0)
    pub.connect(BROKER_HOST, port); pub.loop_start()
    time.sleep(0.3)
    rows, lost = [], 0
    for i in range(1, n + warm + 1):
        ev.clear()
        t0 = time.perf_counter_ns()
        wire = make_wire(i, 1, 0.5, mode)
        t1 = time.perf_counter_ns()
        pub.publish(TOPIC, wire, qos=0)
        if not ev.wait(2.0):
            lost += 1
            continue
        if i > warm:
            rows.append(dict(cfg=cfg, sign_us=(t1 - t0) / 1e3, verify_us=rec["verify_ns"] / 1e3,
                             e2e_ms=(rec["done"] - t0) * MS, ok=rec["res"] == "ok", wire_bytes=len(wire)))
    for c in (pub, sub):
        c.loop_stop(); c.disconnect()
    return rows, lost


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--warm", type=int, default=100)
    ap.add_argument("--conn", type=int, default=30)
    a = ap.parse_args()
    random.seed(SEED)

    # 1) connection setup (fresh client each time), configs interleaved
    conn = []
    for _ in range(a.conn):
        for cfg in random.sample(list(CFG), len(CFG)):
            ms, v = connect_once(cfg)
            conn.append(dict(cfg=cfg, connect_ms=ms, tls_version=v))
    cdf = pd.DataFrame(conn)
    cdf.to_csv(RESULTS / "mqtt_connect_raw.csv", index=False)
    print("\nConnection setup (TCP [+TLS] + MQTT CONNECT/CONNACK), ms:")
    print(cdf.groupby("cfg").connect_ms.agg(["mean", "std", "median", "count"]))
    print("negotiated:", cdf[cdf.tls_version != ""].tls_version.unique())

    # 2) raw TCP vs TLS handshake
    h = raw_handshake(a.conn)
    h.to_csv(RESULTS / "tls_handshake_raw.csv", index=False)
    print("\nRaw TCP connect vs TLS handshake, ms:")
    print(h[["tcp_ms", "tls_ms"]].agg(["mean", "std", "median"]))
    print(h[["version", "cipher"]].drop_duplicates())

    # 3) per-message latency, configs interleaved across runs
    allrows, lost = [], {c: 0 for c in CFG}
    for run in range(a.runs):
        for cfg in random.sample(list(CFG), len(CFG)):
            rows, l = run_messages(cfg, a.n, a.warm)
            for r in rows:
                r["run"] = run
            allrows += rows; lost[cfg] += l
    df = pd.DataFrame(allrows)
    df.to_csv(RESULTS / "mqtt_messages_raw.csv", index=False)
    out = []
    for cfg, g in df.groupby("cfg"):
        pr = g.groupby("run").e2e_ms.mean()
        out.append(dict(cfg=cfg, n=len(g), lost=lost[cfg], wire_bytes=int(g.wire_bytes.iloc[0]),
                        e2e_mean_ms=pr.mean(), e2e_sd_across_runs_ms=pr.std(ddof=1),
                        p50=g.e2e_ms.quantile(.5), p95=g.e2e_ms.quantile(.95), p99=g.e2e_ms.quantile(.99),
                        sign_us_mean=g.sign_us.mean(), verify_us_mean=g.verify_us.mean(),
                        verify_ok_rate=g.ok.mean()))
    s = pd.DataFrame(out)
    s.to_csv(RESULTS / "mqtt_summary.csv", index=False)
    print("\nPer-message latency summary:")
    print(s.to_string(index=False))
