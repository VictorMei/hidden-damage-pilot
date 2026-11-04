"""Find which layer makes the Edge TPU compiler fail.
Builds the dummy model step by step, converts each to int8, compiles it, reports PASS/FAIL."""
import os, subprocess
import numpy as np
import tensorflow as tf

COMPILER = os.path.expanduser("~/tools/edgetpu-compiler/usr/bin/edgetpu_compiler")
H, W = 224, 224
L = tf.keras.layers

def build(variant):
    inp = tf.keras.Input(shape=(H, W, 3), batch_size=1)
    x = L.ReLU(6.0)(L.Conv2D(16, 3, strides=2, padding="same")(inp))   # 224 -> 112
    x = L.DepthwiseConv2D(3, padding="same")(x)
    x = L.ReLU(6.0)(L.Conv2D(32, 1)(x))

    # Shrink the image further: 112 -> 56 -> 28 -> 14 -> 7, like MobileNet
    for filters in (32, 64, 64, 128):
        x = L.DepthwiseConv2D(3, strides=2, padding="same")(x)
        x = L.ReLU(6.0)(L.Conv2D(filters, 1)(x))

    if variant == 6:   # global average pool + dense
        x = L.GlobalAveragePooling2D()(x)
        x = L.Dense(10)(x)
    if variant == 7:   # Google-style ending at 7x7
        x = L.AveragePooling2D(pool_size=(x.shape[1], x.shape[2]))(x)
        x = L.Conv2D(10, 1)(x)
        x = L.Reshape((10,))(x)
    return tf.keras.Model(inp, x)

def to_int8(model):
    def rep():
        for _ in range(50):
            yield [np.random.rand(1, H, W, 3).astype(np.float32)]
    c = tf.lite.TFLiteConverter.from_keras_model(model)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = rep
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.uint8
    c.inference_output_type = tf.uint8
    return c.convert()

names = {6: "downsample to 7x7 + global pool + dense",
         7: "downsample to 7x7 + Google-style ending"}

results = {}
for v in names:
    path = f"export/bisect_v{v}.tflite"
    with open(path, "wb") as f:
        f.write(to_int8(build(v)))
    out = subprocess.run([COMPILER, "-o", "export", path], capture_output=True, text=True)
    ok = "Compilation succeeded" in out.stdout + out.stderr
    results[v] = ok
    print(f"\n=== variant {v} ({names[v]}): {'PASS' if ok else 'FAIL'}")
    if not ok:
        print(out.stdout[-1500:], out.stderr[-1500:])

print("\nSUMMARY")
for v, ok in results.items():
    print(f"  v{v} {names[v]:28s} {'PASS' if ok else 'FAIL'}")