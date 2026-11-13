"""Export the trained observer to int8 + Edge TPU, and compare float vs int8 accuracy on the test set.

Usage:  python export/export_trained.py --run runs/observer_v1
"""
import argparse, glob, json, os, subprocess
import numpy as np
import tensorflow as tf

p = argparse.ArgumentParser()
p.add_argument("--run", default="runs/observer_v1")
p.add_argument("--data", default="data/frames")
p.add_argument("--n_rep", type=int, default=300, help="real frames used to calibrate int8 scales")
args = p.parse_args()

cfg = json.load(open(os.path.join(args.run, "config.json")))
H, W, N = cfg["height"], cfg["width"], 5
JOINTS = cfg["joints"]
COMPILER = os.path.expanduser("~/tools/edgetpu-compiler/usr/bin/edgetpu_compiler")


def load(files):
    X, Y = [], []
    for f in files:
        d = np.load(f)
        X.append(d["images"]); Y.append(d["angles"])
    return np.concatenate(X), np.concatenate(Y)


def build_model(batch_size):
    inp = tf.keras.Input(shape=(H, W, 3), batch_size=batch_size)
    backbone = tf.keras.applications.MobileNetV2(
        input_tensor=inp, alpha=cfg["alpha"], include_top=False, weights=None)
    x = tf.keras.layers.GlobalAveragePooling2D()(backbone.output)
    x = tf.keras.layers.Dense(2 * N)(x)
    out = tf.keras.layers.Activation("tanh")(x)
    return tf.keras.Model(inp, out)


def to_float_input(imgs):
    return imgs.astype(np.float32) / 127.5 - 1.0     # same scaling as training


def errors_deg(pred, Y):
    ang = np.arctan2(pred[:, :N], pred[:, N:])
    return np.rad2deg(np.angle(np.exp(1j * (ang - Y))))   # wrapped to [-180, 180]


def report(name, err):
    mae, bias, std = np.abs(err).mean(0), err.mean(0), err.std(0)
    print(f"\n{name}")
    print(f"  {'joint':14s} {'MAE':>6s} {'bias':>7s} {'std':>6s}   (degrees)")
    for j, a, b, s in zip(JOINTS, mae, bias, std):
        print(f"  {j:14s} {a:6.2f} {b:7.2f} {s:6.2f}")
    print(f"  {'mean':14s} {mae.mean():6.2f}")
    return dict(mae=mae.round(3).tolist(), bias=bias.round(3).tolist(), std=std.round(3).tolist())


# ---------- full-precision model on the test set ----------
model = build_model(None)
model.load_weights(os.path.join(args.run, "best.weights.h5"))
Xte, Yte = load(sorted(glob.glob(f"{args.data}/test/shard_*.npz")))
print(f"test set: {len(Xte)} images")

pred_f = np.concatenate([model.predict(to_float_input(Xte[i:i + 100]), verbose=0)
                         for i in range(0, len(Xte), 100)])
res_float = report("FLOAT model (full precision) on TEST set", errors_deg(pred_f, Yte))

# ---------- convert to int8, calibrated on real training frames ----------
model1 = build_model(1)                       # fixed batch of 1 for the Edge TPU
model1.set_weights(model.get_weights())
Xrep, _ = load(sorted(glob.glob(f"{args.data}/train*/shard_000.npz")))
rng = np.random.default_rng(0)
rep_imgs = Xrep[rng.choice(len(Xrep), args.n_rep, replace=False)]


def rep():
    for img in rep_imgs:
        yield [to_float_input(img[None])]


conv = tf.lite.TFLiteConverter.from_keras_model(model1)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = rep
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = tf.uint8
conv.inference_output_type = tf.uint8
tfl_path = os.path.join(args.run, "observer_int8.tflite")
with open(tfl_path, "wb") as f:
    f.write(conv.convert())
print("\nsaved", tfl_path)

# ---------- int8 model on the test set (runs on the laptop CPU, same int8 math as the Coral) ----------
interp = tf.lite.Interpreter(model_path=tfl_path)
interp.allocate_tensors()
inp, out = interp.get_input_details()[0], interp.get_output_details()[0]
s_in, z_in = inp["quantization"]
s_out, z_out = out["quantization"]
print(f"input quantization: scale={s_in:.6f}, zero_point={z_in}  "
      f"(raw camera pixels can be fed directly if these are ~{2 / 255:.6f} and 128)")

preds = []
for img in Xte:
    q = np.clip(np.round(to_float_input(img) / s_in + z_in), 0, 255).astype(np.uint8)
    interp.set_tensor(inp["index"], q[None])
    interp.invoke()
    o = interp.get_tensor(out["index"])[0].astype(np.float32)
    preds.append((o - z_out) * s_out)
res_int8 = report("INT8 model on TEST set", errors_deg(np.array(preds), Yte))

print("\nQuantization cost (int8 MAE - float MAE), degrees:")
for j, a, b in zip(JOINTS, res_int8["mae"], res_float["mae"]):
    print(f"  {j:14s} {a - b:+.2f}")

# ---------- compile for the Edge TPU ----------
outc = subprocess.run([COMPILER, "-s", "-o", args.run, tfl_path], capture_output=True, text=True)
text = outc.stdout + outc.stderr
total = mapped = 0
for line in text.splitlines():
    parts = [s.strip() for s in line.split("  ") if s.strip()]
    if len(parts) >= 3 and parts[1].isdigit():
        total += int(parts[1])
        mapped += int(parts[1]) if parts[2].startswith("Mapped to Edge TPU") else 0
ok = "Compilation succeeded" in text
print("\nEdge TPU compile:", f"{mapped}/{total} operations on the Edge TPU" if ok else "FAILED")
for line in text.splitlines():
    if "Off-chip memory" in line or "On-chip memory used" in line:
        print(" ", line.strip())

json.dump(dict(float=res_float, int8=res_int8, input_quant=[float(s_in), int(z_in)],
               output_quant=[float(s_out), int(z_out)], edgetpu=f"{mapped}/{total}" if ok else "FAILED"),
          open(os.path.join(args.run, "test_results.json"), "w"), indent=2)
print(f"\nresults saved to {args.run}/test_results.json")