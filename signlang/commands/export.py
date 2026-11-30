"""Export the active model to TensorFlow Lite and verify it against the Keras model.

The LSTM is unrolled to a fixed number of steps before conversion. The TF 2.16 converter cannot
handle the dynamic loop that Keras 3 uses by default, and that loop is only needed for training.

Run from the project root:
    signlang export                  float32 TFLite (exact, about the same size as the weights)
    signlang export --quantize       dynamic-range quantized (about 4x smaller)
    signlang export --float16        float16 weights
Writes sign1.tflite / sign1.quantized.tflite / sign1.float16.tflite next to the active model.
"""

import logging
import shutil
import sys
import tempfile

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import GRU, LSTM, Input, InputLayer
from tensorflow.keras.models import Sequential, load_model

from signlang.config import MODEL_NAME, NUM_FEATURES, sequence_length
from signlang.model_meta import check_meta, meta_path, require_model
from signlang.model_utils import check_model_input
from signlang.run_utils import setup_logging

log = logging.getLogger("export")
MAX_DIFFERENCE = 0.02  # largest allowed difference between Keras and TFLite probabilities


def unrolled_copy(model):
    """Same architecture and weights, with every LSTM/GRU unrolled to a fixed number of steps.

    Each layer is rebuilt from its own config, so any layer type that supports unroll (or has none,
    such as Conv1D and Dense) is copied without a hand-written list.
    """
    layers = [Input(shape=tuple(model.input_shape[1:]))]
    for layer in model.layers:
        if isinstance(layer, InputLayer):
            continue
        config = layer.get_config()
        if isinstance(layer, LSTM | GRU):
            config["unroll"] = True
        layers.append(type(layer).from_config(config))
    unrolled = Sequential(layers)
    trainable = [layer for layer in model.layers if layer.weights]
    targets = [layer for layer in unrolled.layers if layer.weights]
    for source, target in zip(trainable, targets, strict=False):
        target.set_weights(source.get_weights())
    return unrolled


def convert(model, quantize=False, float16=False):
    unrolled = unrolled_copy(model)
    workdir = tempfile.mkdtemp(prefix="signlang_export_")
    try:
        unrolled.export(workdir)  # SavedModel: the converter reads this more reliably than Keras objects
        converter = tf.lite.TFLiteConverter.from_saved_model(workdir)
        if quantize or float16:
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
        if float16:
            converter.target_spec.supported_types = [tf.float16]
        return converter.convert()
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def largest_difference(model, tflite_bytes, samples=20):
    """Run both models on the same random sequences and return the largest probability difference."""
    interpreter = tf.lite.Interpreter(model_content=tflite_bytes)
    interpreter.allocate_tensors()
    inp = interpreter.get_input_details()[0]
    out = interpreter.get_output_details()[0]
    rng = np.random.default_rng(0)
    batch = rng.random((samples, sequence_length, NUM_FEATURES)).astype(np.float32)
    keras_out = model.predict(batch, verbose=0)
    tflite_out = []
    for sequence in batch:
        interpreter.set_tensor(inp["index"], sequence[None])
        interpreter.invoke()
        tflite_out.append(interpreter.get_tensor(out["index"])[0])
    return float(np.max(np.abs(np.array(tflite_out) - keras_out)))


def main():
    setup_logging("export")
    quantize = "--quantize" in sys.argv
    float16 = "--float16" in sys.argv
    try:
        require_model(MODEL_NAME)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    model = load_model(MODEL_NAME)
    check_model_input(model, sequence_length, NUM_FEATURES)
    check_meta(MODEL_NAME)

    tflite_bytes = convert(model, quantize=quantize, float16=float16)
    suffix = ".float16" if float16 else ".quantized" if quantize else ""
    out_path = MODEL_NAME[: -len(".keras")] + suffix + ".tflite"
    with open(out_path, "wb") as f:
        f.write(tflite_bytes)
    shutil.copy2(meta_path(MODEL_NAME), meta_path(out_path))

    diff = largest_difference(model, tflite_bytes)
    log.info("Wrote %s (%.2f MB)", out_path, len(tflite_bytes) / 1e6)
    log.info("Largest probability difference vs Keras: %.5f", diff)
    if diff > MAX_DIFFERENCE:
        raise SystemExit(f"TFLite output differs from Keras by {diff:.4f} (limit {MAX_DIFFERENCE}). Not usable.")
    log.info("Export verified.")


if __name__ == "__main__":
    main()
