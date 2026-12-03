"""Security cases that were NOT tested before. Needs the Mosquitto broker running (TLS port 8883).
  A. Delayed delivery: a validly signed, never-seen message is held back > 30 s and then delivered.
     The sequence number is fine and the MAC is valid, so only the timestamp window can reject it.
  B. Receiver restart: replay of an old valid message right after the verifier restarts
     (volatile sequence counter) and again after the 30 s window; plus a variant whose last
     accepted sequence number is persisted to a file.
  C. Per-device keys (no broker needed): what an attacker holding ONE leaked key can forge.
Writes ONLY to results_security_cases/.   Run from the project root:  python src/16_security_cases.py"""
import hmac
import json
import time
import pandas as pd
from config import *
from mqtt_common import *
from mqtt_common import _mac

OUT = ROOT / "results_security_cases"
OUT.mkdir(exist_ok=True)
WINDOW = 30


class PersistentVerifier(Verifier):
    """Verifier whose last accepted sequence number survives a restart (kept in a file)."""
    def __init__(self, mode, path, **kw):
        super().__init__(mode, **kw)
        self.path = path
        try:
            self.last_seq = int(open(path).read())
        except Exception:
            self.last_seq = 0

    def check(self, topic, wire):
        r = super().check(topic, wire)
        if r == "ok" and self.mode == "hmac":
            open(self.path, "w").write(str(self.last_seq))
        return r


def broker_scenario(mode):
    path = OUT / f"last_seq_{mode}.txt"
    path.write_text("0")
    state = {"volatile": Verifier(mode, window_s=WINDOW),
             "persistent": PersistentVerifier(mode, path, window_s=WINDOW)}
    got = []
    sub, pub, relay = (new_client(n, True) for n in ("sub", "pub", "relay"))
    sub.on_message = lambda c, u, m: got.append({k: v.check(m.topic, m.payload) for k, v in state.items()})
    for c in (sub, pub, relay):
        c.connect(BROKER_HOST, PORT_TLS)
        c.loop_start()
    sub.subscribe(TOPIC, qos=0)
    time.sleep(0.3)

    def send(client, wire):
        n0 = len(got)
        client.publish(TOPIC, wire, qos=0)
        t = time.time()
        while len(got) == n0 and time.time() - t < 1.0:
            time.sleep(0.005)
        return got[-1] if len(got) > n0 else {"volatile": "not_delivered", "persistent": "not_delivered"}

    captured = {}
    for i in range(1, 21):                       # 20 legitimate messages, verifiers advance to seq 20
        captured[i] = make_wire(i, 1, 0.9, mode)
        send(pub, captured[i])
    held = make_wire(21, 1, 0.9, mode)           # legitimately signed, withheld from the receiver
    t_held = time.time()

    state["volatile"] = Verifier(mode, window_s=WINDOW)                       # receiver restarts
    state["persistent"] = PersistentVerifier(mode, path, window_s=WINDOW)     # reloads last seq (20)
    rows = []
    r = send(relay, captured[5])
    rows.append(("B1 replay of old msg #5 right after receiver restart (inside 30 s window)", r))
    time.sleep(max(0.0, WINDOW + 1 - (time.time() - t_held)))
    r = send(relay, held)
    rows.append(("A  delayed delivery of validly signed msg #21 after >30 s", r))
    r = send(relay, captured[5])
    rows.append(("B2 replay of old msg #5 after the 30 s window, receiver already restarted", r))
    for c in (sub, pub, relay):
        c.loop_stop()
        c.disconnect()
    return rows


def wire_dev(dev, seq, key, topic=TOPIC):
    body = json.dumps({"dev": dev, "seq": seq, "ts": time.time_ns(), "flag": 1, "score": 0.9},
                      sort_keys=True, separators=(",", ":")).encode()
    return body + b"|" + _mac(key, topic, body)


class PerDeviceVerifier:
    """One key per device; sequence state per device. (Parses the body before verifying: fine for a demo.)"""
    def __init__(self, keys):
        self.keys, self.last = keys, {}

    def check(self, topic, wire):
        body, tag = wire.rsplit(b"|", 1)
        dev = json.loads(body).get("dev")
        if dev not in self.keys:
            return "unknown_dev"
        if not hmac.compare_digest(_mac(self.keys[dev], topic, body), tag):
            return "bad_mac"
        m = json.loads(body)
        if abs(time.time_ns() - m["ts"]) > WINDOW * 1e9:
            return "stale"
        if m["seq"] <= self.last.get(dev, 0):
            return "replay"
        self.last[dev] = m["seq"]
        return "ok"


def key_cases():
    K1, K2, KS = b"key-for-device-1-only", b"key-for-device-2-only", b"one-shared-key-for-all-devices"
    rows = []
    # shared key: attacker holds KS
    shared = PerDeviceVerifier({"dev1": KS, "dev2": KS})
    rows.append(("shared key leaked: forge as dev1", shared.check(TOPIC, wire_dev("dev1", 1, KS))))
    rows.append(("shared key leaked: forge as dev2", shared.check(TOPIC, wire_dev("dev2", 1, KS))))
    # per-device keys: attacker holds only dev2's key K2
    per = PerDeviceVerifier({"dev1": K1, "dev2": K2})
    rows.append(("legitimate dev1 message (key K1)", per.check(TOPIC, wire_dev("dev1", 1, K1))))
    rows.append(("dev2 key leaked: forge as dev2", per.check(TOPIC, wire_dev("dev2", 1, K2))))
    rows.append(("dev2 key leaked: forge as dev1 (signed with K2)", per.check(TOPIC, wire_dev("dev1", 2, K2))))
    rows.append(("dev2 key leaked: claim unknown device dev3", per.check(TOPIC, wire_dev("dev3", 1, K2))))
    rows.append(("legitimate dev1 message still accepted afterwards", per.check(TOPIC, wire_dev("dev1", 3, K1))))
    return rows


if __name__ == "__main__":
    out = []
    for mode, label in (("none", "TLS only"), ("hmac", "TLS + HMAC + seq + timestamp")):
        print(f"\nRunning broker scenario: {label} (about 35 s) ...", flush=True)
        for name, r in broker_scenario(mode):
            out.append(dict(config=label, case=name, volatile_receiver=r["volatile"],
                            persistent_seq_receiver=r["persistent"]))
    df = pd.DataFrame(out)
    df.to_csv(OUT / "broker_cases.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 90)
    print("\n'ok' = message ACCEPTED; otherwise rejected with that reason\n")
    print(df.to_string(index=False))

    k = pd.DataFrame(key_cases(), columns=["case", "result"])
    k.to_csv(OUT / "key_cases.csv", index=False)
    print("\n=== Key-management cases (in process) ===\n")
    print(k.to_string(index=False))