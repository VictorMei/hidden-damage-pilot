"""Run the compiled dummy model on the Coral and time it."""
import sys, time
import numpy as np
from pycoral.utils.edgetpu import make_interpreter
from pycoral.adapters import common

path = sys.argv[1] if len(sys.argv) > 1 else "dummy_edgetpu.tflite"
interpreter = make_interpreter(path)
interpreter.allocate_tensors()

w, h = common.input_size(interpreter)
frame = np.random.randint(0, 256, (h, w, 3), dtype=np.uint8)
common.set_input(interpreter, frame)

times = []
for _ in range(50):
    t0 = time.perf_counter()
    interpreter.invoke()
    times.append((time.perf_counter() - t0) * 1000)

print("input size:", (w, h))
print("output:", common.output_tensor(interpreter, 0).flatten())
print(f"first run: {times[0]:.1f} ms, median after: {np.median(times[1:]):.2f} ms")