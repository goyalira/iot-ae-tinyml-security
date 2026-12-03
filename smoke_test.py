"""Day-1 smoke test: TensorFlow + full-integer INT8 conversion + paho-mqtt import + cert files.
Run: python scripts/smoke_test.py"""
from pathlib import Path
import numpy as np

import tensorflow as tf
from tensorflow import keras
import paho.mqtt.client as mqtt

m = keras.Sequential([keras.Input(shape=(115,)), keras.layers.Dense(8, activation="relu"),
                      keras.layers.Dense(115)])
c = tf.lite.TFLiteConverter.from_keras_model(m)
c.optimizations = [tf.lite.Optimize.DEFAULT]
c.representative_dataset = lambda: ([np.random.randn(1, 115).astype("float32")] for _ in range(50))
c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
c.inference_input_type = tf.int8
c.inference_output_type = tf.int8
print("TensorFlow", tf.__version__, "| INT8 model bytes:", len(c.convert()))
print("paho-mqtt", mqtt.__version__ if hasattr(mqtt, "__version__") else "ok")

certs = Path(__file__).resolve().parents[1] / "certs"
for f in ("ca.crt", "server.crt", "server.key"):
    print(f, "OK" if (certs / f).exists() else "MISSING (run scripts/make_certs.sh)")
