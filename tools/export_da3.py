"""Export DA3-Small for the fixed six-camera C++ depth interface."""
import argparse
import importlib
import importlib.util
import os
from pathlib import Path

import torch

from neuraldrive.small import MODEL


class Network(torch.nn.Module):
    """Leave camera geometry and metric alignment outside the learned graph."""

    def __init__(self, network):
        super().__init__()
        self.net = network

    def forward(self, image, pose):
        encoder = self.net.cam_enc
        token = encoder.trunk_norm(encoder.trunk(encoder.token_norm(encoder.pose_branch(pose))))
        features, _ = self.net.backbone(image, cam_token=token, export_feat_layers=[])
        depth = self.net.head(features, 196, 336, patch_start_idx=0)["depth"]
        # The first three decoder components are the predicted camera centers
        # in model units. The live renderer does not consume ray/confidence heads.
        centers = self.net.cam_dec(features[-1][1])[..., :3]
        return depth.reshape(6, 196, 336).contiguous(), centers.reshape(6, 3).contiguous()


def export_onnx(net, inputs, path):
    names = dict(input_names=["image", "pose"], output_names=["depth", "centers"])
    if importlib.util.find_spec("onnx") is not None:
        torch.onnx.export(net, inputs, path, dynamo=False, opset_version=17, **names)
        return
    # PyTorch 2.11 also ships a native ONNX serializer and checker. This
    # fixed graph has no external weights or custom ONNXScript functions.
    from torch.onnx._internal.torchscript_exporter import utils
    from torch.onnx._internal.torchscript_exporter._globals import GLOBALS
    for version in range(9, 18):
        importlib.import_module(f"torch.onnx._internal.torchscript_exporter.symbolic_opset{version}")
    GLOBALS.export_onnx_opset_version = 17
    graph, params, _ = utils._model_to_graph(net, inputs, **names)
    unsupported = {n.kind() for n in graph.nodes()
                   if not n.kind().startswith("onnx::") and n.kind() != "prim::Constant"}
    if unsupported:
        raise RuntimeError(f"Unexpected non-ONNX operators: {unsupported}")
    proto, external, _, _ = graph._export_onnx(
        params, 17, {}, False, torch.onnx.OperatorExportTypes.ONNX, True, False, {}, True, "", {})
    if external:
        raise RuntimeError("External ONNX weights are unsupported")
    torch._C._check_onnx_proto(proto)
    path.write_bytes(proto)


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--out", type=Path, default=Path("build/depth"))
    parser.add_argument("--format", choices=("onnx", "torchscript", "both"), default="onnx")
    args = parser.parse_args()
    os.environ.setdefault("DA3_LOG_LEVEL", "WARN")
    from depth_anything_3.api import DepthAnything3
    torch.set_num_threads(4)
    net = Network(DepthAnything3.from_pretrained(str(args.model.resolve()),
                                                local_files_only=True).model).cpu().eval()
    inputs = (torch.zeros(1, 6, 3, 196, 336), torch.zeros(1, 6, 9))
    inputs[1][..., 6:] = 1
    # This patch grid is fixed by the engine contract. Capture the constant
    # positions instead of emitting an unsupported aten::cartesian_prod.
    backbone = net.net.backbone.pretrained
    grid = backbone.position_getter(6, 14, 24, device=inputs[0].device)
    backbone.position_getter = lambda *_args, **_kwargs: grid
    net(*inputs)
    args.out.mkdir(parents=True, exist_ok=True)
    if args.format in ("torchscript", "both"):
        path = args.out / "da3-small.pt"
        net.cuda()
        grid = grid.cuda()
        traced = torch.jit.trace(net, tuple(t.cuda() for t in inputs), check_trace=False)
        traced.save(str(path))
        print("Exported", path, flush=True)
    if args.format in ("onnx", "both"):
        grid = grid.cpu()
        net.cpu()
        path = args.out / "da3-small.onnx"
        export_onnx(net, inputs, path)
        print("Exported", path, flush=True)


if __name__ == "__main__":
    main()
