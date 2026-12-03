"""Functional security tests through the real broker: replay, tamper, forgery.
Attacker model (state it in the paper): a client that can publish to the topic (compromised relay/broker
or authenticated-but-malicious client) but does NOT hold the HMAC key.
Run: python src/12_attack_tests.py"""
import time
import pandas as pd
from config import *
from mqtt_common import *

CFG = {"plain": (PORT_PLAIN, False, "none"),
       "tls": (PORT_TLS, True, "none"),
       "tls_hmac": (PORT_TLS, True, "hmac")}


def scenario(port, tls, mode):
    got = []
    ver = Verifier(mode)
    sub, pub, relay = new_client("sub", tls), new_client("pub", tls), new_client("relay", tls)
    sub.on_message = lambda c, u, m: got.append((m.payload, ver.check(m.topic, m.payload)))
    sub.connect(BROKER_HOST, port); sub.loop_start(); sub.subscribe(TOPIC, qos=0)
    pub.connect(BROKER_HOST, port); pub.loop_start()
    relay.connect(BROKER_HOST, port); relay.loop_start()
    time.sleep(0.3)

    def send(client, wire):
        n0 = len(got)
        client.publish(TOPIC, wire, qos=0)
        t = time.time()
        while len(got) == n0 and time.time() - t < 1.0:
            time.sleep(0.005)
        return got[-1][1] if len(got) > n0 else "not_delivered"

    captured, legit = {}, []
    for i in range(1, 21):
        w = make_wire(i, 1, 0.9, mode)          # flag=1 means 'anomaly alert'
        captured[i] = w
        legit.append(send(pub, w))

    results = {"legit_ok_of_20": sum(r == "ok" for r in legit)}
    results["replay of old msg #5"] = send(relay, captured[5])
    results["tamper (alert flag 1->0)"] = send(relay, captured[6].replace(b'"flag":1', b'"flag":0'))
    forged = make_wire(21, 0, 0.0, "hmac" if mode == "hmac" else "none", key=b"attacker-guess-key")
    results["forgery (attacker key)"] = send(relay, forged)
    for c in (sub, pub, relay):
        c.loop_stop(); c.disconnect()
    return results


rows = {name: scenario(port, tls, mode) for name, (port, tls, mode) in CFG.items()}
df = pd.DataFrame(rows)
print("\n'ok' = receiver ACCEPTED the message (attack succeeded); otherwise rejected with that reason\n")
print(df.to_string())
df.to_csv(RESULTS / "attack_tests.csv")
