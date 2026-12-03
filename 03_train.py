"""Train the autoencoder on benign TRAIN rows only. Run: python src/03_train.py"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from config import *

tf.keras.utils.set_random_seed(SEED)
d = np.load(PROC / "prep.npz")
Xtr, Xva = d["X_train"], d["X_val"]

inp = keras.Input(shape=(N_FEATURES,))
x = layers.Dense(32, activation="relu")(inp)
x = layers.Dense(16, activation="relu")(x)
x = layers.Dense(8, activation="relu")(x)        # bottleneck
x = layers.Dense(16, activation="relu")(x)
x = layers.Dense(32, activation="relu")(x)
out = layers.Dense(N_FEATURES)(x)                # linear output
model = keras.Model(inp, out, name="ae_115_32_16_8")
model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mse")
model.summary()

hist = model.fit(Xtr, Xtr, validation_data=(Xva, Xva), epochs=500, batch_size=256,
                 callbacks=[keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True)],
                 verbose=2)
model.save(MODELS / "ae_fp32.keras")

plt.figure(figsize=(5, 3))
plt.plot(hist.history["loss"], label="train")
plt.plot(hist.history["val_loss"], label="val (benign)")
plt.yscale("log"); plt.xlabel("epoch"); plt.ylabel("MSE"); plt.legend(); plt.tight_layout()
plt.savefig(RESULTS / "training_curve.png", dpi=150)
print("params:", model.count_params(), "| saved models/ae_fp32.keras")
