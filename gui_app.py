import base64
import os
import queue
import random
import struct
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np
import serial
from serial.tools import list_ports

try:
    from scope import test_names
except Exception:
    test_names = None

IMG = 96
SCALE = 3
BAUD = 921600
MIN_DEFECT_PIXELS = 3     # image counts as "defect found" at or above this many mask pixels (tune after the false-alarm test)


def read_exact(ser, n, deadline):
    out = b""
    while len(out) < n:
        if time.time() > deadline:
            raise TimeoutError("No response from the ESP32")
        out += ser.read(n - len(out))
    return out


def wait_ready(ser, timeout=70):
    buf, t0 = b"", time.time()
    while time.time() - t0 < timeout:
        buf += ser.read(256)
        if b"READY" in buf:
            return True
    return False


def infer_on_board(ser, img):
    ser.reset_input_buffer()
    ser.write(b"\xA5\x5A" + img.tobytes())
    deadline = time.time() + 90
    prev = b""
    while True:
        b = read_exact(ser, 1, deadline)
        if prev == b"\xA5" and b == b"\x5A":
            break
        prev = b
    ms = struct.unpack("<I", read_exact(ser, 4, deadline))[0]
    mask = np.frombuffer(read_exact(ser, IMG * IMG, deadline), np.uint8).reshape(IMG, IMG) > 127
    return mask, ms


def photo(arr):
    arr = cv2.resize(arr, (IMG * SCALE, IMG * SCALE), interpolation=cv2.INTER_NEAREST)
    ok, buf = cv2.imencode(".png", arr)
    return tk.PhotoImage(data=base64.b64encode(buf.tobytes()))


class App:
    def __init__(self, root):
        self.root = root
        root.title("Wafer defect inspection (ESP32, offline)")
        self.ser = None
        self.busy = False
        self.t_start = 0.0
        self.q = queue.Queue()
        self.photos = []

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Port:").pack(side="left")
        self.port = ttk.Combobox(top, width=10, values=self.ports())
        self.port.pack(side="left", padx=4)
        if self.port["values"]:
            self.port.current(len(self.port["values"]) - 1)
        ttk.Button(top, text="Refresh", command=self.refresh).pack(side="left")
        self.btn_conn = ttk.Button(top, text="Connect", command=self.toggle_connect)
        self.btn_conn.pack(side="left", padx=8)
        self.status = ttk.Label(top, text="Not connected")
        self.status.pack(side="left", padx=8)

        bar = ttk.Frame(root, padding=(8, 0))
        bar.pack(fill="x")
        self.btn_open = ttk.Button(bar, text="Open image...", command=self.open_image, state="disabled")
        self.btn_open.pack(side="left")
        self.btn_rand = ttk.Button(bar, text="Random held-out test image", command=self.random_image, state="disabled")
        self.btn_rand.pack(side="left", padx=6)
        self.progress = ttk.Progressbar(bar, mode="indeterminate", length=160)
        self.progress.pack(side="left", padx=10)
        self.elapsed = ttk.Label(bar, text="")
        self.elapsed.pack(side="left")

        panels = ttk.Frame(root, padding=8)
        panels.pack()
        self.views = []
        for title in ("Input", "Predicted mask", "Overlay"):
            f = ttk.Frame(panels)
            f.pack(side="left", padx=6)
            ttk.Label(f, text=title).pack()
            lab = tk.Label(f, width=IMG * SCALE, height=IMG * SCALE, bg="#222")
            lab.pack()
            self.views.append(lab)

        self.verdict = ttk.Label(root, text="", font=("Segoe UI", 16, "bold"))
        self.verdict.pack(pady=(4, 0))
        self.info = ttk.Label(root, text="")
        self.info.pack(pady=(0, 10))

        root.protocol("WM_DELETE_WINDOW", self.close)
        root.after(100, self.poll)

    def ports(self):
        return [p.device for p in list_ports.comports()]

    def refresh(self):
        self.port["values"] = self.ports()

    def toggle_connect(self):
        if self.ser:
            self.disconnect()
            return
        name = self.port.get()
        if not name:
            messagebox.showwarning("Port", "Choose a COM port first.")
            return
        self.btn_conn.config(state="disabled")
        self.status.config(text=f"Connecting to {name}, waiting for the board's boot self-test (about 25 s)...")
        self.progress.start(15)
        threading.Thread(target=self.connect_worker, args=(name,), daemon=True).start()

    def connect_worker(self, name):
        try:
            ser = serial.Serial(name, BAUD, timeout=0.5)
            if not wait_ready(ser):
                ser.close()
                raise RuntimeError("The board did not report READY. Check the firmware and the COM port.")
            ser.reset_input_buffer()
            self.q.put(("connected", ser))
        except Exception as e:
            self.q.put(("error", str(e)))

    def disconnect(self):
        if self.ser:
            self.ser.close()
        self.ser = None
        self.btn_conn.config(text="Connect")
        self.btn_open.config(state="disabled")
        self.btn_rand.config(state="disabled")
        self.status.config(text="Not connected")

    def open_image(self):
        path = filedialog.askopenfilename(filetypes=[("Images", "*.png *.jpg *.jpeg *.bmp *.tif")])
        if path:
            self.run(path)

    def random_image(self):
        if test_names is None:
            messagebox.showinfo("Held-out images", "scope.py was not found next to the GUI.")
            return
        name = random.choice(test_names())
        self.run(os.path.join("dataset", "images", name))

    def run(self, path):
        if self.busy or not self.ser:
            return
        img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            messagebox.showerror("Image", f"Could not read {path}")
            return
        note = ""
        if img.shape != (IMG, IMG):
            img = cv2.resize(img, (IMG, IMG), interpolation=cv2.INTER_AREA)
            note = " (resized to 96x96)"
        gt = None
        gt_path = os.path.join(os.path.dirname(os.path.dirname(path)), "masks",
                               os.path.basename(path).replace("wafer_", "mask_"))
        if os.path.exists(gt_path):
            g = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)
            if g is not None and g.shape == (IMG, IMG):
                gt = g > 127
        self.busy = True
        self.t_start = time.time()
        self.btn_open.config(state="disabled")
        self.btn_rand.config(state="disabled")
        self.progress.start(15)
        self.verdict.config(text="Running on the ESP32...", foreground="black")
        self.info.config(text=os.path.basename(path) + note)
        self.show(0, img)
        threading.Thread(target=self.infer_worker, args=(img, gt, os.path.basename(path) + note), daemon=True).start()

    def infer_worker(self, img, gt, label):
        try:
            mask, ms = infer_on_board(self.ser, img)
            self.q.put(("result", img, mask, ms, gt, label))
        except Exception as e:
            self.q.put(("error", str(e)))

    def show(self, i, arr):
        p = photo(arr)
        self.views[i].config(image=p, width=IMG * SCALE, height=IMG * SCALE)
        self.photos = self.photos[:i] + [p] + self.photos[i + 1:] if len(self.photos) > i else self.photos + [p]
        self.views[i].image = p

    def poll(self):
        if self.busy:
            self.elapsed.config(text=f"{time.time() - self.t_start:.0f} s")
        try:
            while True:
                msg = self.q.get_nowait()
                kind = msg[0]
                if kind == "connected":
                    self.ser = msg[1]
                    self.progress.stop()
                    self.btn_conn.config(text="Disconnect", state="normal")
                    self.btn_open.config(state="normal")
                    self.btn_rand.config(state="normal")
                    self.status.config(text="Connected, board ready")
                elif kind == "result":
                    self.finish(*msg[1:])
                elif kind == "error":
                    self.progress.stop()
                    self.busy = False
                    self.btn_conn.config(state="normal")
                    if self.ser:
                        self.btn_open.config(state="normal")
                        self.btn_rand.config(state="normal")
                    self.status.config(text="Error")
                    messagebox.showerror("Error", msg[1])
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def finish(self, img, mask, ms, gt, label):
        self.progress.stop()
        self.busy = False
        self.btn_open.config(state="normal")
        self.btn_rand.config(state="normal")
        self.elapsed.config(text="")
        n = int(mask.sum())
        self.show(1, (mask * 255).astype(np.uint8))
        over = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        over[mask] = (0.4 * over[mask] + 0.6 * np.array([0, 0, 255])).astype(np.uint8)
        self.show(2, over)
        if n >= MIN_DEFECT_PIXELS:
            self.verdict.config(text=f"DEFECT FOUND ({n} px)", foreground="#c00000")
        else:
            self.verdict.config(text="No defect found", foreground="#006400")
        text = f"{label}   |   {ms / 1000:.1f} s on the ESP32"
        if gt is not None:
            s = mask.sum() + gt.sum()
            d = 1.0 if s == 0 else 2 * np.logical_and(mask, gt).sum() / s
            text += f"   |   Dice vs ground truth {d:.3f}"
        self.info.config(text=text)

    def close(self):
        if self.ser:
            self.ser.close()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()