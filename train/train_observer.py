"""Train the observer: MobileNetV2 + [sin x5, cos x5] head on rendered frames.

Smoke test (laptop):  python train/train_observer.py --max_train 1000 --max_val 200 --epochs 1
Full run (RunPod):    python train/train_observer.py --epochs 40
"""
import argparse, glob, json, math, os, time
import numpy as np
import tensorflow as tf

p = argparse.ArgumentParser()
p.add_argument("--data", default="data/frames")
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--batch", type=int, default=64)
p.add_argument("--lr", type=float, default=1e-3)
p.add_argument("--alpha", type=float, default=1.0)
p.add_argument("--height", type=int, default=192)
p.add_argument("--width", type=int, default=256)
p.add_argument("--weights", default="imagenet", help="'imagenet' or 'none'")
p.add_argument("--max_train", type=int, default=0, help="limit images (0 = all), for quick tests")
p.add_argument("--max_val", type=int, default=0)
p.add_argument("--out", default="runs/observer_v1")
args = p.parse_args()
H, W, N_JOINTS = args.height, args.width, 5
AUTOTUNE = tf.data.AUTOTUNE
os.makedirs(args.out, exist_ok=True)


# ---------- data ----------
def load(pattern, limit=0):
    X, Y = [], []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f)
        X.append(d["images"]); Y.append(d["angles"])
        if limit and sum(len(x) for x in X) >= limit:
            break
    if not X:
        raise SystemExit(f"no data found for {pattern}")
    X, Y = np.concatenate(X), np.concatenate(Y)
    if limit:
        X, Y = X[:limit], Y[:limit]
    assert X.shape[1:] == (H, W, 3), f"image shape {X.shape[1:]} != {(H, W, 3)}"
    return X, Y


def to_target(angles):
    """angles (N,5) in radians -> (N,10) = [sin x5, cos x5]"""
    return np.concatenate([np.sin(angles), np.cos(angles)], axis=1).astype(np.float32)


def to_angles(pred):
    return np.arctan2(pred[:, :N_JOINTS], pred[:, N_JOINTS:])


Xtr, Ytr = load(f"{args.data}/train*/shard_*.npz", args.max_train)
Xva, Yva = load(f"{args.data}/val/shard_*.npz", args.max_val)
Ttr, Tva = to_target(Ytr), to_target(Yva)
print(f"train {len(Xtr)} images, val {len(Xva)} images")


def make_ds(X, T, training):
    def gen():
        idx = np.random.permutation(len(X)) if training else np.arange(len(X))
        for i in idx:
            yield X[i], T[i]

    def prep(x, t):
        x = tf.cast(x, tf.float32) / 255.0
        if training:  # light photometric augmentation only (no flips/shifts: they'd change the angles)
            x = tf.image.random_brightness(x, 0.1)
            x = tf.image.random_contrast(x, 0.8, 1.2)
            x = tf.clip_by_value(x, 0.0, 1.0)
        return x * 2.0 - 1.0, t  # MobileNetV2 expects [-1, 1]

    ds = tf.data.Dataset.from_generator(gen, output_signature=(
        tf.TensorSpec((H, W, 3), tf.uint8), tf.TensorSpec((2 * N_JOINTS,), tf.float32)))
    return ds.map(prep, num_parallel_calls=AUTOTUNE).batch(args.batch).prefetch(AUTOTUNE)


train_ds, val_ds = make_ds(Xtr, Ttr, True), make_ds(Xva, Tva, False)


# ---------- model ----------
def build_model(batch_size=None):
    inp = tf.keras.Input(shape=(H, W, 3), batch_size=batch_size)
    backbone = tf.keras.applications.MobileNetV2(
        input_tensor=inp, alpha=args.alpha, include_top=False,
        weights=None if args.weights == "none" else args.weights)
    x = tf.keras.layers.GlobalAveragePooling2D()(backbone.output)
    x = tf.keras.layers.Dense(2 * N_JOINTS)(x)
    out = tf.keras.layers.Activation("tanh")(x)
    return tf.keras.Model(inp, out)


model = build_model()
steps = math.ceil(len(Xtr) / args.batch) * args.epochs
model.compile(optimizer=tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(args.lr, steps)),
              loss="mse")


# ---------- per-joint angle error on val after each epoch ----------
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]


class AngleEval(tf.keras.callbacks.Callback):
    def __init__(self):
        super().__init__()
        self.best, self.history = float("inf"), []

    def on_epoch_end(self, epoch, logs=None):
        pred = self.model.predict(val_ds, verbose=0)
        err = np.rad2deg(np.angle(np.exp(1j * (to_angles(pred) - Yva))))  # wrapped to [-180, 180]
        mae, std = np.abs(err).mean(0), err.std(0)
        row = dict(epoch=epoch + 1, loss=float(logs["loss"]), val_mae_deg=mae.round(3).tolist(),
                   val_std_deg=std.round(3).tolist(), mean_mae_deg=float(mae.mean()))
        self.history.append(row)
        print(f"\n  val error (deg)  " + "  ".join(f"{j}: {m:.2f}" for j, m in zip(JOINTS, mae))
              + f"   | mean {mae.mean():.2f}")
        if mae.mean() < self.best:
            self.best = mae.mean()
            self.model.save_weights(os.path.join(args.out, "best.weights.h5"))
            print(f"  saved new best ({self.best:.2f} deg mean)")
        json.dump(self.history, open(os.path.join(args.out, "history.json"), "w"), indent=2)


json.dump(dict(vars(args), output_order="[sin x5, cos x5]", joints=JOINTS,
               input_range="[-1, 1] = pixels/127.5 - 1"),
          open(os.path.join(args.out, "config.json"), "w"), indent=2)

t0 = time.time()
cb = AngleEval()
model.fit(train_ds, validation_data=val_ds, epochs=args.epochs, callbacks=[cb], verbose=2)
print(f"done in {(time.time() - t0) / 60:.1f} min, best mean val error {cb.best:.2f} deg -> {args.out}")