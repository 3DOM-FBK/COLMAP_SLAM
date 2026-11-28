"""Export NetVLAD (VGG16 + NetVLAD + PCA whitening, Pitts30k) to ONNX.

The weights are the original MATLAB NetVLAD weights (Arandjelovic et al., 2016),
as converted for hloc (https://github.com/cvg/Hierarchical-Localization):
https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat

The PyTorch model below follows hloc's extractors/netvlad.py. The VLAD
aggregation is rewritten with a matrix product (same result, fewer ops and much
less memory) so that it exports to simple ONNX operators.

ONNX model:
  input  "image":      1 x 3 x H x W, float32, RGB, values 0-255 (H, W dynamic)
  output "descriptor": 1 x 4096, float32, L2-normalized

Usage (see README.md in this folder for the Docker command):
  python export_netvlad.py --mat Pitts30K_struct.mat --out netvlad_pitts30k.onnx
"""

import argparse

import numpy as np
import torch
import torch.nn as nn
import torchvision
from scipy.io import loadmat

EPS = 1e-12


def l2_normalize(x: torch.Tensor, dim: int) -> torch.Tensor:
    # Same as F.normalize, written out so it exports to basic ONNX operators.
    return x / torch.sqrt((x * x).sum(dim=dim, keepdim=True) + EPS)


class NetVLAD(nn.Module):
    def __init__(self, mat_path: str):
        super().__init__()
        vgg = list(torchvision.models.vgg16().children())[0]
        # conv5_3 without the last ReLU and max-pooling (as in NetVLAD).
        self.backbone = nn.Sequential(*list(vgg.children())[:-2])
        self.score_proj = nn.Conv1d(512, 64, kernel_size=1, bias=False)
        self.centers = nn.Parameter(torch.empty(512, 64))  # D x K
        self.whiten = nn.Linear(512 * 64, 4096)

        mat = loadmat(mat_path, struct_as_record=False, squeeze_me=True)
        layers = mat["net"].layers
        for layer, mat_layer in zip(self.backbone.children(), layers):
            if isinstance(layer, nn.Conv2d):
                w = mat_layer.weights[0]  # S x S x IN x OUT
                b = mat_layer.weights[1]  # OUT
                layer.weight = nn.Parameter(torch.tensor(w).float().permute(3, 2, 0, 1))
                layer.bias = nn.Parameter(torch.tensor(b).float())

        score_w = layers[30].weights[0]    # D x K
        center_w = -layers[30].weights[1]  # D x K (stored with the opposite sign)
        self.score_proj.weight = nn.Parameter(
            torch.tensor(score_w).float().permute(1, 0).unsqueeze(-1))
        self.centers = nn.Parameter(torch.tensor(center_w).float())

        w = layers[33].weights[0]  # 1 x 1 x IN x OUT
        b = layers[33].weights[1]  # OUT
        self.whiten.weight = nn.Parameter(torch.tensor(w).float().squeeze().permute(1, 0))
        self.whiten.bias = nn.Parameter(torch.tensor(np.squeeze(b)).float())

        mean = mat["net"].meta.normalization.averageImage[0, 0]  # RGB, 0-255
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        x = self.backbone(image - self.mean)        # 1 x D x h x w
        x = x.flatten(2)                            # 1 x D x N
        x = l2_normalize(x, dim=1)
        scores = torch.softmax(self.score_proj(x), dim=1)  # 1 x K x N
        # VLAD: sum_n s_kn (x_n - c_k) = x s^T - c * sum_n s_kn
        vlad = torch.matmul(x, scores.transpose(1, 2))     # 1 x D x K
        vlad = vlad - self.centers.unsqueeze(0) * scores.sum(dim=2).unsqueeze(1)
        vlad = l2_normalize(vlad, dim=1)                   # intra-normalization
        vlad = l2_normalize(vlad.flatten(1), dim=1)        # 1 x D*K
        desc = self.whiten(vlad)
        return l2_normalize(desc, dim=1)                   # 1 x 4096


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mat", default="Pitts30K_struct.mat")
    parser.add_argument("--out", default="netvlad_pitts30k.onnx")
    parser.add_argument("--height", type=int, default=360, help="height of the example input")
    parser.add_argument("--width", type=int, default=640, help="width of the example input")
    args = parser.parse_args()

    model = NetVLAD(args.mat).eval()
    example = torch.rand(1, 3, args.height, args.width) * 255
    with torch.no_grad():
        reference = model(example)
    torch.onnx.export(model, example, args.out, input_names=["image"],
                      output_names=["descriptor"], opset_version=13, dynamo=False,
                      dynamic_axes={"image": {2: "height", 3: "width"}})
    np.save(args.out.replace(".onnx", "_example_input.npy"), example.numpy())
    np.save(args.out.replace(".onnx", "_example_output.npy"), reference.numpy())
    print(f"Saved {args.out} (descriptor dim {reference.shape[1]})")


if __name__ == "__main__":
    main()
