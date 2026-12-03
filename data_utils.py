import pandas as pd
from config import RAW, DEVICE_ID, DEVICE_NAME

SKIP = ("device_info", "features", "data_summary", "readme")


def find_device_files():
    """Return (benign_csv, [attack_csvs]) for the chosen device. Handles the flat UCI layout
    ('1.benign.csv', '1.mirai.ack.csv', ...) and the per-device-folder layout."""
    csvs = [p for p in RAW.rglob("*.csv") if not any(s in p.name.lower() for s in SKIP)]
    flat = [p for p in csvs if p.name.startswith(f"{DEVICE_ID}.")]
    sel = flat or [p for p in csvs if DEVICE_NAME.lower() in str(p).lower()]
    if not sel:
        raise SystemExit(f"No CSVs found for device {DEVICE_ID}/{DEVICE_NAME} under {RAW}. "
                         "Unzip the dataset there and adapt data_utils.py to your layout.")
    benign = [p for p in sel if "benign" in p.name.lower()]
    attacks = sorted(p for p in sel if p not in benign)
    assert len(benign) == 1, f"expected exactly one benign file, got {benign}"
    return benign[0], attacks


def attack_label(p):
    stem = p.stem
    if stem[0].isdigit() and "." in stem:
        return stem.split(".", 1)[1]              # '1.mirai.ack' -> 'mirai.ack'
    parent = str(p.parent).lower()
    if "mirai" in parent:
        return "mirai." + stem
    if "gafgyt" in parent:
        return "gafgyt." + stem
    return stem


def load_csv(p):
    return pd.read_csv(p)
