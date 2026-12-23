"""Single-session CPU inference for the memory-limited Render container."""
import hashlib
import json
import threading
from pathlib import Path

import numpy as np
import onnxruntime as ort

from . import preprocess
from .errors import CheckpointError

_lock = threading.Lock()
_active = None
_session = None


def run(path: Path, rgb):
    global _active, _session
    with _lock:
        if path != _active:
            # Release the previous network before allocating the next one.
            _session = _active = None
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = opts.inter_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            if path.stem == "trufor":
                opts.add_session_config_entry("session.disable_prepacking", "1")
                opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
            _session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
            _active = path
        return _session.run(None, {"rgb": rgb})


def load_export(path, expected, threshold):
    from .checkpoint import LoadedCheckpoint, ModelMetadata
    info = json.loads(path.with_suffix(".json").read_text())
    if not expected or info["sha256"] != expected:
        raise CheckpointError("Export source checksum does not match the configured checkpoint.")
    metadata = ModelMetadata(**info.pop("metadata"))
    if threshold is not None:
        metadata.page_threshold = threshold
        metadata.sources["threshold"] = "MODEL_PAGE_THRESHOLD"
    run(path, np.zeros((1, 3, metadata.crop_side, metadata.crop_side), dtype=np.float32))
    return LoadedCheckpoint(model=path, metadata=metadata, **info)


def score_tiles(path, images, k):
    outputs = []
    # Only reuse identical padded crops within this page. Never cache across uploads.
    seen = {}
    for image in images:
        key = hashlib.sha256(image.tobytes()).digest()
        if key in seen:
            outputs.append(seen[key])
            continue
        logits = run(path, preprocess.to_model_input(image)[None])[0][0, 0]
        if not np.isfinite(logits).all():
            raise ValueError("Non-finite output from U-Net")
        prob = 1 / (1 + np.exp(-np.clip(logits, -80, 80)))
        top = np.partition(prob.ravel(), -k)[-k:]
        outputs.append((float(top.mean(dtype=np.float32)), (prob * 255).astype(np.uint8)))
        seen[key] = outputs[-1]
    return outputs
