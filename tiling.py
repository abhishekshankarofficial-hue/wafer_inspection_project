import numpy as np

IMG = 96
TILE = 44                      # must be divisible by 4 (two max-pools)
MARGIN = 10                    # context discarded at each tile edge
STRIDE = TILE - 2 * MARGIN     # 32 -> 3 tiles per axis


def tile_starts():
    return list(range(0, IMG, STRIDE))


def padded(img):
    """(96,96) -> (112,112), edge-replicated."""
    return np.pad(img, MARGIN, mode="edge")


def tiled_predict(img, infer):
    """img: (96,96) float32 in [0,1]. infer: (TILE,TILE) float -> (TILE,TILE) probabilities."""
    p = padded(img)
    out = np.zeros((IMG, IMG), np.float32)
    for y in tile_starts():
        for x in tile_starts():
            prob = infer(p[y:y + TILE, x:x + TILE])
            out[y:y + STRIDE, x:x + STRIDE] = prob[MARGIN:TILE - MARGIN, MARGIN:TILE - MARGIN]
    return out


def make_tflite_infer(path):
    import tensorflow as tf
    interp = tf.lite.Interpreter(model_path=path)
    interp.allocate_tensors()
    inp = interp.get_input_details()[0]
    out = interp.get_output_details()[0]
    s_in, z_in = inp["quantization"]
    s_out, z_out = out["quantization"]

    def f(tile):
        q = np.clip(np.round(tile / s_in + z_in), -128, 127).astype(np.int8)
        interp.set_tensor(inp["index"], q.reshape(tuple(inp["shape"])))
        interp.invoke()
        y = (interp.get_tensor(out["index"]).astype(np.float32) - z_out) * s_out
        return y.reshape(TILE, TILE)
    return f