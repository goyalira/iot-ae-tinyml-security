import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path

R = Path("results")
m = pd.read_csv(R / "mqtt_messages_raw.csv")
c = pd.read_csv(R / "mqtt_connect_raw.csv")
order = ["plain", "tls", "tls_hmac"]
pr = m.groupby(["cfg", "run"]).e2e_ms.mean().groupby("cfg").agg(["mean", "std"]).loc[order]
cs = c.groupby("cfg").connect_ms.agg(["mean", "std"]).loc[order]

fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
ax[0].bar(order, cs["mean"], yerr=cs["std"], capsize=4)
ax[0].set_ylabel("ms"); ax[0].set_title("Connection setup (mean ± SD, n=30)")
ax[1].bar(order, pr["mean"] * 1000, yerr=pr["std"] * 1000, capsize=4)
ax[1].set_ylabel("µs"); ax[1].set_title("Per-message latency (mean of 5 runs ± SD)")
plt.tight_layout()
plt.savefig(R / "security_overhead.png", dpi=150)
print("saved results/security_overhead.png")
