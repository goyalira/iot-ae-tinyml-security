"""Message format, HMAC signing, verification with replay protection, client factory.

Wire format (constant WIRE_BYTES in all configs):  <json body> | <64 hex chars>
  - configs 'none' (plain, TLS-only): tag is a dummy 64 x '0' so message size is identical
  - config 'hmac': tag = HMAC-SHA256(key, topic | body); receiver also checks seq and timestamp
"""
import hashlib
import hmac
import json
import time
import paho.mqtt.client as mqtt
from config import *

KEY = b"demo-only-shared-secret-change-me"   # per-device random key in any real deployment
CA = CERTS / "ca.crt"
TAG_LEN = 64


def _mac(key, topic, body):
    return hmac.new(key, topic.encode() + b"|" + body, hashlib.sha256).hexdigest().encode()


def make_wire(seq, flag, score, mode, topic=TOPIC, key=KEY):
    base = {"dev": "dev1", "seq": seq, "ts": time.time_ns(), "flag": flag,
            "score": round(float(score), 6), "pad": ""}
    base_len = len(json.dumps(base, sort_keys=True, separators=(",", ":")))
    base["pad"] = "x" * max(0, WIRE_BYTES - (TAG_LEN + 1) - base_len)
    body = json.dumps(base, sort_keys=True, separators=(",", ":")).encode()
    tag = _mac(key, topic, body) if mode == "hmac" else b"0" * TAG_LEN
    return body + b"|" + tag


class Verifier:
    """mode 'none': parses only (no authentication). mode 'hmac': MAC, then timestamp window, then seq."""
    def __init__(self, mode, key=KEY, window_s=30):
        self.mode, self.key, self.window_ns = mode, key, int(window_s * 1e9)
        self.last_seq = 0

    def check(self, topic, wire):
        body, tag = wire.rsplit(b"|", 1)
        if self.mode == "hmac":
            if not hmac.compare_digest(_mac(self.key, topic, body), tag):
                return "bad_mac"
        m = json.loads(body)
        if self.mode == "hmac":
            if abs(time.time_ns() - m["ts"]) > self.window_ns:
                return "stale"
            if m["seq"] <= self.last_seq:
                return "replay"
            self.last_seq = m["seq"]
        return "ok"


def new_client(cid, tls):
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=cid)
    if tls:
        c.tls_set(ca_certs=str(CA))
    return c
