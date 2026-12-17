import random
import struct
import sys
import time
import cv2
import numpy as np
import serial
from scope import test_names
from tiling import IMG, tiled_predict, make_tflite_infer

PORT = sys.argv[1] if len(sys.argv) > 1 else "COM5"
N = int(sys.argv[2]) if len(sys.argv) > 2 else 10
BOOT_WAIT_S = 24            # the board runs a ~19 s self-test after every reset
TFLITE_PATH = "unet_wafer_tile_int8.tflite"

# Random but repeatable sample of HELD-OUT test images
all_names = test_names()
random.seed(1)
names = random.sample(all_names, min(N, len(all_names)))

# Opening the port resets the ESP32, so wait for its boot self-test to finish
ser = serial.Serial(PORT, 921600, timeout=90)
print(f"Waiting {BOOT_WAIT_S} s for the ESP32 to finish its boot self-test...")
time.sleep(BOOT_WAIT_S)
ser.reset_input_buffer()

ref_infer = make_tflite_infer(TFLITE_PATH)

dice_esp, same, times = [], [], []

try:
    for n in names:
        img = cv2.imread(f"dataset/images/{n}", 0)
        gt = cv2.imread("dataset/masks/" + n.replace("wafer_", "mask_"), 0) > 127

        ser.write(b"\xA5\x5A" + img.tobytes())

        # Wait for the 0xA5 0x5A response header
        prev = b""
        while True:
            b = ser.read(1)
            if not b:
                raise TimeoutError("No response from ESP32 (check COM port, firmware and reset)")
            if prev == b"\xA5" and b == b"\x5A":
                break
            prev = b

        ms = struct.unpack("<I", ser.read(4))[0]
        raw = ser.read(IMG * IMG)
        if len(raw) != IMG * IMG:
            raise IOError(f"Incomplete mask: got {len(raw)} of {IMG * IMG} bytes")
        esp = np.frombuffer(raw, dtype=np.uint8).reshape(IMG, IMG) > 127

        # PC reference: same INT8 model, same tiling
        ref = tiled_predict(img.astype(np.float32) / 255.0, ref_infer) > 0.5

        s = esp.sum() + gt.sum()
        d = 1.0 if s == 0 else 2 * np.logical_and(esp, gt).sum() / s
        dice_esp.append(d)
        same.append((esp == ref).mean())
        times.append(ms)
        print(f"{n}\n   {ms} ms | Dice vs ground truth {d:.4f} | "
              f"{100 * same[-1]:.2f}% identical to PC reference")
finally:
    ser.close()

print(f"\nImages tested: {len(dice_esp)} (held-out, random sample)")
print(f"ESP32 Mean Dice vs ground truth: {np.mean(dice_esp):.4f}")
print(f"Pixels identical to PC INT8 result: {100 * np.mean(same):.2f}%")
print(f"Inference time per image: {np.mean(times):.0f} ms")