"""Build the observer model (MobileNetV2 + sin/cos head), export to int8, compile for the Edge TPU.

Untrained by default: this checks that the architecture compiles 100% onto the Edge TPU.
Usage:  python export/build_observer.py --alpha 1.0
"""
import argparse, os, subprocess
import numpy as np
import tensorflow as tf

COMPILER = os.path.expanduser("~/tools/edgetpu-compiler/usr/bin/edgetpu_compiler")
N_JOINTS = 5  # shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll

p = argparse.ArgumentParser()
p.add_argument("--alpha", type=float, default=1.0, help="MobileNetV2 width (0.35, 0.5, 0.75, 1.0)")
p.add_argument("--height", type=int, default=192)
p.add_argument("--width", type=int, default=256)
p.add_argument("--name", default="observer_v0")
args = p.parse_args()


def build_model(h, w, alpha):
    inp = tf.keras.Input(shape=(h, w, 3), batch_size=1)     # fixed batch of 1 for the Edge TPU
    backbone = tf.keras.applications.MobileNetV2(
        input_tensor=inp, alpha=alpha, include_top=False, weights=None)
    x = tf.keras.layers.GlobalAveragePooling2D()(backbone.output)   # feature map is ~6x8 here
    x = tf.keras.layers.Dense(2 * N_JOINTS)(x)
    out = tf.keras.layers.Activation("tanh")(x)             # [sin, cos] per joint, in [-1, 1]
    return tf.keras.Model(inp, out)


def to_int8(model, h, w):
    def rep():
        # MobileNetV2 expects pixels scaled to [-1, 1]. Calibrating on that range means the
        # uint8 input maps 0..255 -> -1..1, so the Pi can feed raw camera pixels directly.
        # The real model will calibrate on real rendered frames.
        for _ in range(100):
            yield [np.random.uniform(-1, 1, (1, h, w, 3)).astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.uint8
    c.inference_output_type = tf.uint8
    return c.convert()


model = build_model(args.height, args.width, args.alpha)
print(f"parameters: {model.count_params():,}")

path = f"export/{args.name}_int8.tflite"
with open(path, "wb") as f:
    f.write(to_int8(model, args.height, args.width))
print("saved", path)

out = subprocess.run([COMPILER, "-s", "-o", "export", path], capture_output=True, text=True)
text = out.stdout + out.stderr
print(text)

# Count how many operations were mapped to the Edge TPU
total = mapped = 0
for line in text.splitlines():
    parts = [s.strip() for s in line.split("  ") if s.strip()]
    if len(parts) >= 3 and parts[1].isdigit():
        total += int(parts[1])
        if parts[2].startswith("Mapped to Edge TPU"):
            mapped += int(parts[1])

if "Compilation succeeded" not in text:
    print("RESULT: compilation FAILED")
else:
    pct = 100 * mapped / total if total else 0
    print(f"RESULT: {mapped}/{total} operations on the Edge TPU ({pct:.0f}%)")