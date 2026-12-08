"""FCGF descriptor network (ResUNetBN2C) and feature extraction.

Adapted from FCGF (https://github.com/chrischoy/FCGF, MIT License).
Copyright (c) Chris Choy (chrischoy@ai.stanford.edu).

Please cite:
  - Choy, Park, Koltun. Fully Convolutional Geometric Features. ICCV 2019.
  - Choy, Gwak, Savarese. 4D Spatio-Temporal ConvNets. CVPR 2019.
"""
import MinkowskiEngine as ME
import MinkowskiEngine.MinkowskiFunctional as MEF
import numpy as np
import torch
import torch.nn as nn


def conv(in_channels, out_channels, kernel_size=3, stride=1):
    return ME.MinkowskiConvolution(in_channels, out_channels, kernel_size=kernel_size, stride=stride, dimension=3)


def conv_tr(in_channels, out_channels):
    return ME.MinkowskiConvolutionTranspose(in_channels, out_channels, kernel_size=3, stride=2, dimension=3)


class ResidualBlock(nn.Module):
    def __init__(self, channels, bn_momentum):
        super().__init__()
        self.conv1 = conv(channels, channels)
        self.norm1 = ME.MinkowskiBatchNorm(channels, momentum=bn_momentum)
        self.conv2 = conv(channels, channels)
        self.norm2 = ME.MinkowskiBatchNorm(channels, momentum=bn_momentum)

    def forward(self, x):
        out = MEF.relu(self.norm1(self.conv1(x)))
        out = self.norm2(self.conv2(out))
        out += x
        return MEF.relu(out)


class FCGF(ME.MinkowskiNetwork):
    CHANNELS = [None, 32, 64, 128, 256]
    TR_CHANNELS = [None, 64, 64, 64, 128]

    def __init__(self, in_channels=1, out_channels=32, bn_momentum=0.05, conv1_kernel_size=7):
        super().__init__(3)
        c, t = self.CHANNELS, self.TR_CHANNELS

        def norm(channels):
            return ME.MinkowskiBatchNorm(channels, momentum=bn_momentum)

        self.conv1 = conv(in_channels, c[1], kernel_size=conv1_kernel_size)
        self.norm1 = norm(c[1])
        self.block1 = ResidualBlock(c[1], bn_momentum)
        self.conv2 = conv(c[1], c[2], stride=2)
        self.norm2 = norm(c[2])
        self.block2 = ResidualBlock(c[2], bn_momentum)
        self.conv3 = conv(c[2], c[3], stride=2)
        self.norm3 = norm(c[3])
        self.block3 = ResidualBlock(c[3], bn_momentum)
        self.conv4 = conv(c[3], c[4], stride=2)
        self.norm4 = norm(c[4])
        self.block4 = ResidualBlock(c[4], bn_momentum)

        self.conv4_tr = conv_tr(c[4], t[4])
        self.norm4_tr = norm(t[4])
        self.block4_tr = ResidualBlock(t[4], bn_momentum)
        self.conv3_tr = conv_tr(c[3] + t[4], t[3])
        self.norm3_tr = norm(t[3])
        self.block3_tr = ResidualBlock(t[3], bn_momentum)
        self.conv2_tr = conv_tr(c[2] + t[3], t[2])
        self.norm2_tr = norm(t[2])
        self.block2_tr = ResidualBlock(t[2], bn_momentum)
        self.conv1_tr = conv(c[1] + t[2], t[1], kernel_size=1)
        self.final = ME.MinkowskiConvolution(t[1], out_channels, kernel_size=1, bias=True, dimension=3)

    def forward(self, x):
        s1 = self.block1(self.norm1(self.conv1(x)))
        s2 = self.block2(self.norm2(self.conv2(MEF.relu(s1))))
        s4 = self.block3(self.norm3(self.conv3(MEF.relu(s2))))
        s8 = self.block4(self.norm4(self.conv4(MEF.relu(s4))))
        out = MEF.relu(self.block4_tr(self.norm4_tr(self.conv4_tr(MEF.relu(s8)))))
        out = MEF.relu(self.block3_tr(self.norm3_tr(self.conv3_tr(ME.cat(out, s4)))))
        out = MEF.relu(self.block2_tr(self.norm2_tr(self.conv2_tr(ME.cat(out, s2)))))
        out = self.final(MEF.relu(self.conv1_tr(ME.cat(out, s1)))).F
        return out / (torch.norm(out, p=2, dim=1, keepdim=True) + 1e-8)


@torch.no_grad()
def extract_features(model, points, voxel_size):
    """Downsample `points` (N, 3) on a voxel grid; return keypoints (M, 3) and descriptors (M, 32)."""
    coords = np.floor(points / voxel_size)
    coords, indices = ME.utils.sparse_quantize(coords, return_index=True)
    tensor = ME.SparseTensor(
        torch.ones((len(indices), 1), dtype=torch.float32),
        coordinates=ME.utils.batched_coordinates([coords]).int(),
        device=next(model.parameters()).device)
    return points[indices].astype(np.float32), model(tensor).cpu().numpy()
