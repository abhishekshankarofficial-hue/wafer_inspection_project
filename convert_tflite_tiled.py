import os
import shutil
import cv2
import numpy as np
import tensorflow as tf
from onnx2tf import convert
from scope import test_names
from tiling import TILE, tiled_predict, make_tflite_infer

ONNX_PATH = "unet_wafer_tile.onnx"
OUT_DIR = "tf_model_dir_tile"
TFLITE_PATH = "unet_wafer_tile_int8.tflite"
HEADER_PATH = "unet_wafer_model.h"
THRESHOLD = 0.5


def representative_dataset_gen():
    # calib_tiles.npy is built by make_calib_tiles.py from the TRAIN split only
    for t in np.load("calib_tiles.npy").astype(np.float32):
        yield [t.reshape(1, TILE, TILE, 1)]


def onnx_to_saved_model():
    shutil.rmtree(OUT_DIR, ignore_errors=True)
    convert(input_onnx_file_path=ONNX_PATH, output_folder_path=OUT_DIR,
            tflite_backend="tf_converter", non_verbose=True)
    for root, _, files in os.walk(OUT_DIR):
        if "saved_model.pb" in files:
            return root
    raise FileNotFoundError("No saved_model.pb found")


def quantize_int8(sm_dir):
    c = tf.lite.TFLiteConverter.from_saved_model(sm_dir)
    c.optimizations = [tf.lite.Optimize.DEFAULT]
    c.representative_dataset = representative_dataset_gen
    c.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c.inference_input_type = tf.int8
    c.inference_output_type = tf.int8
    return c.convert()


def write_c_array(path, header):
    data = open(path, "rb").read()
    with open(header, "w") as f:
        f.write("#pragma once\n#include <stdint.h>\n")
        f.write(f"const unsigned int unet_wafer_model_len = {len(data)};\n")
        f.write("alignas(16) const unsigned char unet_wafer_model[] = {\n")
        for i in range(0, len(data), 16):
            f.write("  " + ", ".join(f"0x{b:02x}" for b in data[i:i + 16]) + ",\n")
        f.write("};\n")


if __name__ == "__main__":
    model = quantize_int8(onnx_to_saved_model())
    with open(TFLITE_PATH, "wb") as f:
        f.write(model)
    print(f"\nSaved {TFLITE_PATH}: {os.path.getsize(TFLITE_PATH) / 1024:.1f} KB")

    # Quick accuracy check of the INT8 model on the HELD-OUT test images
    infer = make_tflite_infer(TFLITE_PATH)
    dices = []
    for n in test_names():
        img = cv2.imread(f"dataset/images/{n}", 0).astype(np.float32) / 255.0
        gt = cv2.imread("dataset/masks/" + n.replace("wafer_", "mask_"), 0) > 127
        p = tiled_predict(img, infer) > THRESHOLD
        s = p.sum() + gt.sum()
        dices.append(1.0 if s == 0 else 2 * np.logical_and(p, gt).sum() / s)
    print(f"INT8 tiled Mean Dice on {len(dices)} held-out images: {np.mean(dices):.4f}")

    write_c_array(TFLITE_PATH, HEADER_PATH)
    print("Wrote", HEADER_PATH)