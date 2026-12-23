"""Build private FP32 deployment artifacts from verified PyTorch checkpoints."""
import json
import sys
from dataclasses import asdict
from pathlib import Path
import onnx
import torch
from app.checkpoint import load_checkpoint
from app.trufor_adapter import TruForPredictor

torch.set_num_threads(1)
root, output = map(Path, sys.argv[1:3])
output.mkdir(parents=True, exist_ok=True)

def export(name, model, example, names, axes=None):
    path = output / (name + ".onnx")
    with torch.inference_mode():
        torch.onnx.export(model.eval(), example, str(path), input_names=["rgb"],
                          output_names=names, dynamic_axes=axes, opset_version=18, dynamo=False)
    # External tensors can be mapped from disk instead of copying a large protobuf.
    graph = onnx.load(path)
    onnx.save_model(graph, path, save_as_external_data=True, location=name+".data",
                    all_tensors_to_one_file=True, size_threshold=4096)
    onnx.checker.check_model(str(path))

ck = load_checkpoint(root / "models/unet_best.pt",
    expected_sha256="03bdfe0a08356f611869f22b548c1422f1fb6e00e2b1bb1f8b3e49df1ac5231b")
meta = {k:v for k,v in vars(ck).items() if k not in ("model","metadata")}
meta["metadata"] = asdict(ck.metadata)
(output / "unet.json").write_text(json.dumps(meta))
export("unet", ck.model, torch.zeros(1,3,512,512), ["logits"],
       {"rgb": {2:"height", 3:"width"}, "logits": {2:"height", 3:"width"}})
del ck

class TruForGraph(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, rgb):
        out, _, det, _ = self.net(rgb)
        return torch.softmax(out, 1)[0,1], torch.sigmoid(det)

tf = TruForPredictor(root/"trufor/TruFor/TruFor_train_test", root/"trufor/weights/weights/trufor.pth.tar", 512,
    expected_weights_sha256="ac1d90e329a72e0d66e8665e123a19e94bfae3209c3ef8a4f9ca3b91578c7844", allow_legacy_load=True)
tf.load()
assert tf.epoch == 81
export("trufor", TruForGraph(tf._model), torch.rand(1,3,160,192), ["heat","score"],
       {"rgb":{2:"h",3:"w"},"heat":{0:"h",1:"w"}})
