from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"          # unzip N-BaIoT anywhere under here
PROC = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
CERTS = ROOT / "certs"
for p in (PROC, MODELS, RESULTS, CERTS):
    p.mkdir(parents=True, exist_ok=True)

SEED = 42
DEVICE_ID = "1"                      # N-BaIoT device 1 = Danmini Doorbell (verify in device_info.csv)
DEVICE_NAME = "Danmini_Doorbell"
SPLIT = (0.6, 0.2, 0.2)              # chronological split of BENIGN rows: train / val / test
ATTACK_CAP = 5000                    # max rows sampled per attack file for the test set
THRESH_PCT = 99.0                    # fixed a priori; fitted on benign validation errors only
N_FEATURES = 115

BROKER_HOST = "127.0.0.1"
PORT_PLAIN, PORT_TLS = 1883, 8883
TOPIC = "iot/dev1/alert"
WIRE_BYTES = 258                     # constant on-the-wire message size for all three MQTT configs
