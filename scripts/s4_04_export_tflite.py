# -*- coding: utf-8 -*-
"""Build Keras twin from frozen PyTorch weights; export FP32 and full-integer W8A8 TFLite.
Runs under a separate TensorFlow environment. Reads calib_z.npy produced by 02_calibrate.
"""
from __future__ import annotations
import sys, json, hashlib
from pathlib import Path
import numpy as np

WORK = Path(__file__).resolve().parents[1]
assert (WORK/"calibration/calib_z.npy").exists(), "run 02_calibrate first"

def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1<<20), b""):
            h.update(c)
    return h.hexdigest()

def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def build_keras_unet():
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

    inp = keras.Input(shape=(1, 1200, 2), name="z")
    def conv(x, filters, k, s, name, activation="relu"):
        return layers.Conv2D(filters, (1, k), strides=(1, s), padding="same",
                             use_bias=True, activation=activation, name=name)(x)
    e0 = conv(inp, 4, 9, 1, "e0")
    e1 = conv(e0, 8, 7, 2, "e1")
    e2 = conv(e1, 16, 7, 2, "e2")
    e3 = conv(e2, 24, 7, 2, "e3")
    b1 = conv(e3, 24, 15, 1, "b1")
    b2 = conv(b1, 24, 15, 1, "b2", activation=None)
    b = layers.ReLU(name="b_relu")(layers.Add(name="b_add")([b2, e3]))
    up2 = layers.UpSampling2D(size=(1, 2), interpolation="nearest", name="up2")(b)
    c2 = conv(up2, 16, 7, 1, "c2", activation=None)
    d2 = layers.ReLU(name="d2_relu")(layers.Add(name="d2_add")([c2, e2]))
    up1 = layers.UpSampling2D(size=(1, 2), interpolation="nearest", name="up1")(d2)
    c1 = conv(up1, 8, 7, 1, "c1", activation=None)
    d1 = layers.ReLU(name="d1_relu")(layers.Add(name="d1_add")([c1, e1]))
    up0 = layers.UpSampling2D(size=(1, 2), interpolation="nearest", name="up0")(d1)
    c0 = conv(up0, 4, 7, 1, "c0", activation=None)
    d0 = layers.ReLU(name="d0_relu")(layers.Add(name="d0_add")([c0, e0]))
    out = conv(d0, 1, 9, 1, "out", activation=None)
    return keras.Model(inp, out, name="LightUNet")

def load_pt_weights_to_keras(model):
    # load via numpy dump prepared by companion script, or torch if available
    wdir = WORK/"weights"
    npz = wdir/"seed1_B_best_np.npz"
    if not npz.exists():
        raise SystemExit("missing seed1_B_best_np.npz — run dump_weights_npz first")
    data = np.load(npz)
    # mapping keras layer name -> (weight_key, bias_key) in npz with PT layout (Cout,Cin,1,K)
    names = ["e0","e1","e2","e3","b1","b2","c2","c1","c0","out"]
    for name in names:
        layer = model.get_layer(name)
        w_pt = data[f"{name}_weight"]  # (Cout,Cin,1,K)
        b_pt = data[f"{name}_bias"]
        # TF kernel: (1, K, Cin, Cout)
        w_tf = np.transpose(w_pt, (2, 3, 1, 0))
        layer.set_weights([w_tf.astype(np.float32), b_pt.astype(np.float32)])
    return model

def _json_safe(o):
    import numpy as np
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (tuple, list)):
        return [_json_safe(x) for x in o]
    if isinstance(o, dict):
        return {str(k): _json_safe(v) for k, v in o.items()}
    return o

def dump_ops(interpreter, path):
    details = []
    for i, d in enumerate(interpreter.get_tensor_details()):
        q = d.get("quantization_parameters") or {}
        details.append(_json_safe({
            "index": i, "name": d["name"], "shape": list(d["shape"]), "dtype": str(d["dtype"]),
            "quantization": d.get("quantization"),
            "scales": list(q.get("scales", [])) if q else None,
            "zero_points": list(q.get("zero_points", [])) if q else None,
            "quantized_dimension": q.get("quantized_dimension") if q else None,
        }))
    path.write_text(json.dumps(details, indent=2) + chr(10))


def main():
    import tensorflow as tf
    print("tf", tf.__version__)
    model = build_keras_unet()
    model = load_pt_weights_to_keras(model)
    model.trainable = False

    Z = np.load(WORK/"calibration/calib_z.npy")  # (320,1200,2)
    # NHWC [N,1,1200,2]
    Z_nhwc = Z[:, None, :, :].astype(np.float32)

    # quick keras vs saved pt cnn outputs on first window (r_norm)
    y0 = model.predict(Z_nhwc[:1], verbose=0)
    (WORK/"models/fp32").mkdir(exist_ok=True,parents=True)
    np.save(WORK/"models/fp32/keras_r_norm_calib0.npy", y0)

    # FP32 TFLite
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = []
    tflite_fp32 = conv.convert()
    fp32_path = WORK/"models/fp32/cnn_fp32.tflite"
    fp32_path.write_bytes(tflite_fp32)
    print("fp32 tflite", len(tflite_fp32), sha_file(fp32_path))

    # INT8 full integer
    def rep():
        for i in range(len(Z_nhwc)):
            yield [Z_nhwc[i:i+1]]

    conv2 = tf.lite.TFLiteConverter.from_keras_model(model)
    conv2.optimizations = [tf.lite.Optimize.DEFAULT]
    conv2.representative_dataset = rep
    conv2.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv2.inference_input_type = tf.int8
    conv2.inference_output_type = tf.int8
    try:
        tflite_int8 = conv2.convert()
        int8_path = WORK/"models/w8a8/cnn_w8a8.tflite"
        int8_path.parent.mkdir(parents=True, exist_ok=True)
        int8_path.write_bytes(tflite_int8)
        print("int8 tflite", len(tflite_int8), sha_file(int8_path))
        int8_ok = True
        int8_err = None
    except Exception as e:
        int8_ok = False
        int8_err = repr(e)
        int8_path = None
        print("INT8 export FAILED", int8_err)

    meta = {
        "tensorflow": tf.__version__,
        "keras": getattr(tf.keras, "__version__", None),
        "fp32_tflite_bytes": len(tflite_fp32),
        "fp32_tflite_sha256": sha_file(fp32_path),
        "int8_ok": int8_ok,
        "int8_error": int8_err,
        "int8_tflite_bytes": (len(tflite_int8) if int8_ok else None),
        "int8_tflite_sha256": (sha_file(int8_path) if int8_ok else None),
        "calib_z_sha256": sha_arr(Z),
        "weight_npz": "weights/seed1_B_best_np.npz",
    }
    (WORK/"models/export_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
    # inspect int8 ops with TF lite interpreter if available
    if int8_ok:
        it = tf.lite.Interpreter(model_path=str(int8_path))
        it.allocate_tensors()
        dump_ops(it, WORK/"models/w8a8/tensor_details.json")
        # check dtypes
        inn = it.get_input_details(); out = it.get_output_details()
        meta["input_dtype"] = str(inn[0]["dtype"]); meta["output_dtype"] = str(out[0]["dtype"])
        meta["input_quant"] = inn[0].get("quantization"); meta["output_quant"] = out[0].get("quantization")
        (WORK/"models/export_meta.json").write_text(json.dumps(meta, indent=2)+"\n")
        # also dump operator list via flatbuffer if possible
        print("input", meta["input_dtype"], meta["input_quant"])
        print("output", meta["output_dtype"], meta["output_quant"])
    print(json.dumps(meta, indent=2))

if __name__ == "__main__":
    main()
