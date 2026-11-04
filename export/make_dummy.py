"""Build a tiny untrained model, convert it to full-int8 TFLite for the Edge TPU."""
import numpy as np
import tensorflow as tf

H, W = 224, 224

# Small MobileNet-style network using Edge TPU-friendly layers
inp = tf.keras.Input(shape=(H, W, 3), batch_size=1)
x = tf.keras.layers.Conv2D(16, 3, strides=2, padding="same")(inp)
x = tf.keras.layers.ReLU(6.0)(x)
x = tf.keras.layers.DepthwiseConv2D(3, padding="same")(x)
x = tf.keras.layers.Conv2D(32, 1)(x)
x = tf.keras.layers.ReLU(6.0)(x)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
out = tf.keras.layers.Dense(10)(x)  # e.g. 5 joints x (sin, cos)
model = tf.keras.Model(inp, out)

def representative_data():
    # Sample inputs so the converter can choose int8 scales.
    # The real model will use real rendered frames here.
    for _ in range(100):
        yield [np.random.rand(1, H, W, 3).astype(np.float32)]

converter = tf.lite.TFLiteConverter.from_keras_model(model)
converter.optimizations = [tf.lite.Optimize.DEFAULT]
converter.representative_dataset = representative_data
converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
converter.inference_input_type = tf.uint8
converter.inference_output_type = tf.uint8

with open("export/dummy_int8.tflite", "wb") as f:
    f.write(converter.convert())
print("saved export/dummy_int8.tflite")