"""Graph WaveNet (Wu et al., IJCAI 2019).

Faithful port of the authors' reference implementation (github.com/nnzhan/Graph-WaveNet, model.py):
8 layers = 4 blocks x 2 layers, dilations 1,2,1,2,..., kernel size 2, diffusion order 2,
forward + backward transition supports plus a self-adaptive adjacency (node embeddings of size 10).

The original is Copyright (c) 2019 Zonghan Wu, MIT licence. The full notice is in THIRD_PARTY_NOTICES.md.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class NConv(nn.Module):
    def forward(self, x, A):
        # x: (B, C, N, T); A: (N, N)
        return torch.einsum("ncvl,vw->ncwl", x, A).contiguous()


class GCN(nn.Module):
    def __init__(self, c_in, c_out, dropout, support_len=3, order=2):
        super().__init__()
        self.nconv = NConv()
        self.mlp = nn.Conv2d((order * support_len + 1) * c_in, c_out, kernel_size=(1, 1))
        self.dropout = dropout
        self.order = order

    def forward(self, x, supports):
        out = [x]
        for a in supports:
            x1 = self.nconv(x, a)
            out.append(x1)
            for _ in range(2, self.order + 1):
                x2 = self.nconv(x1, a)
                out.append(x2)
                x1 = x2
        h = self.mlp(torch.cat(out, dim=1))
        return F.dropout(h, self.dropout, training=self.training)


class GraphWaveNet(nn.Module):
    def __init__(self, num_nodes, supports, dropout=0.3, in_dim=2, out_dim=12,
                 residual_channels=32, dilation_channels=32, skip_channels=256,
                 end_channels=512, kernel_size=2, blocks=4, layers=2, embed_dim=10):
        super().__init__()
        self.blocks, self.layers = blocks, layers
        self.supports = supports
        self.nodevec1 = nn.Parameter(torch.randn(num_nodes, embed_dim))
        self.nodevec2 = nn.Parameter(torch.randn(embed_dim, num_nodes))
        support_len = len(supports) + 1

        self.start_conv = nn.Conv2d(in_dim, residual_channels, kernel_size=(1, 1))
        self.filter_convs = nn.ModuleList()
        self.gate_convs = nn.ModuleList()
        self.skip_convs = nn.ModuleList()
        self.bn = nn.ModuleList()
        self.gconv = nn.ModuleList()

        receptive_field = 1
        for _ in range(blocks):
            additional_scope = kernel_size - 1
            dilation = 1
            for _ in range(layers):
                self.filter_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=dilation))
                self.gate_convs.append(nn.Conv2d(residual_channels, dilation_channels, (1, kernel_size), dilation=dilation))
                self.skip_convs.append(nn.Conv2d(dilation_channels, skip_channels, (1, 1)))
                self.bn.append(nn.BatchNorm2d(residual_channels))
                self.gconv.append(GCN(dilation_channels, residual_channels, dropout, support_len))
                dilation *= 2
                receptive_field += additional_scope
                additional_scope *= 2
        self.receptive_field = receptive_field

        self.end_conv_1 = nn.Conv2d(skip_channels, end_channels, (1, 1))
        self.end_conv_2 = nn.Conv2d(end_channels, out_dim, (1, 1))

    def forward(self, x):
        # x: (B, C, N, T_in) -> returns (B, N, out_dim)
        if x.size(3) < self.receptive_field:
            x = F.pad(x, (self.receptive_field - x.size(3), 0, 0, 0))
        x = self.start_conv(x)
        adp = F.softmax(F.relu(self.nodevec1 @ self.nodevec2), dim=1)
        supports = list(self.supports) + [adp]

        skip = 0
        for i in range(self.blocks * self.layers):
            residual = x
            x = torch.tanh(self.filter_convs[i](residual)) * torch.sigmoid(self.gate_convs[i](residual))
            s = self.skip_convs[i](x)
            skip = s + (skip[:, :, :, -s.size(3):] if torch.is_tensor(skip) else 0)
            x = self.gconv[i](x, supports)
            x = x + residual[:, :, :, -x.size(3):]
            x = self.bn[i](x)

        x = F.relu(skip)
        x = F.relu(self.end_conv_1(x))
        x = self.end_conv_2(x)          # (B, out_dim, N, 1)
        return x[..., -1].transpose(1, 2)
