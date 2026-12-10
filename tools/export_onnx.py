"""Export the trained generators to ONNX for the in-browser demo (web/).

    python tools/export_onnx.py

Writes exports/onnx/<name>.onnx. Weights are stored as float16 and cast back to float32 inside
the graph, which halves the download (79-109 MB per model instead of twice that) while every
operation still runs in float32, so any ONNX runtime, including onnxruntime-web's WebAssembly
backend, can run it. Each export is checked against the PyTorch model.
"""
import os
import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper, TensorProto

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
from models import load_generator  # noqa: E402

MODELS = {
    "shoes": "checkpoints/edges2shoes_256/best_generator.pt",                  # 256 px (Kaggle GPU)
    "handbags": "checkpoints/experiments/upsampling/resize/best_generator.pt",  # 256 px, resize-conv
    "sketchy": "checkpoints/sketchy/best_generator.pt",                        # 128 px
}
OUT = os.path.join(ROOT, "exports", "onnx")


def store_weights_as_fp16(model):
    """Replace each large float32 initializer W with a float16 copy plus a Cast(W_fp16) -> W node."""
    graph = model.graph
    new_inits, casts = [], []
    for init in graph.initializer:
        if init.data_type == TensorProto.FLOAT and np.prod(init.dims) >= 1024:
            w = numpy_helper.to_array(init).astype(np.float16)
            new_inits.append(numpy_helper.from_array(w, init.name + "_fp16"))
            casts.append(helper.make_node("Cast", [init.name + "_fp16"], [init.name], to=TensorProto.FLOAT))
        else:
            new_inits.append(init)
    del graph.initializer[:]
    graph.initializer.extend(new_inits)
    nodes = list(graph.node)
    del graph.node[:]
    graph.node.extend(casts + nodes)
    return model


def main():
    import onnxruntime as ort
    os.makedirs(OUT, exist_ok=True)
    for name, ckpt in MODELS.items():
        G, size = load_generator(os.path.join(ROOT, ckpt), "cpu")
        x = torch.randn(1, 3, size, size)
        tmp = os.path.join(OUT, f"{name}_fp32.onnx")
        torch.onnx.export(G, x, tmp, input_names=["sketch"], output_names=["photo"],
                          opset_version=17, dynamo=False)
        model = store_weights_as_fp16(onnx.load(tmp))
        onnx.checker.check_model(model)
        path = os.path.join(OUT, f"{name}.onnx")
        onnx.save(model, path)
        os.remove(tmp)

        sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        with torch.no_grad():
            ref = G(x).numpy()
        got = sess.run(None, {"sketch": x.numpy()})[0]
        err = np.abs(ref - got).max()
        print(f"{name}: {size} px, {os.path.getsize(path) / 1e6:.0f} MB, max |torch - onnx| = {err:.4f}")


if __name__ == "__main__":
    main()
