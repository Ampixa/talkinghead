"""18M HuBERT student: wav (16 kHz) -> 1024-d features at 25 fps, matching the HuBERT features the motion model expects."""
import torch
import torch.nn as nn
import torch.nn.functional as F

HOP25 = 640  # samples per 25 fps frame at 16 kHz


class ConvFrontEnd(nn.Module):
    """Same layout as HuBERT-Large's feature extractor (layer-norm variant)."""
    SPEC = [(512, 10, 5)] + [(512, 3, 2)] * 4 + [(512, 2, 2)] * 2

    def __init__(self):
        super().__init__()
        layers, cin = [], 1
        for cout, k, s in self.SPEC:
            layers.append(nn.ModuleDict({"conv": nn.Conv1d(cin, cout, k, s, bias=True), "layer_norm": nn.LayerNorm(cout)}))
            cin = cout
        self.conv_layers = nn.ModuleList(layers)

    def forward(self, x):  # x [B, T]
        x = x[:, None]
        for l in self.conv_layers:
            x = l["conv"](x)
            x = l["layer_norm"](x.transpose(1, 2)).transpose(1, 2)
            if self.training:
                x = F.gelu(x)
            else:
                torch.ops.aten.gelu_.default(x)  # reuse the full-size frontend activation during inference
        return x.transpose(1, 2)  # [B, T50, 512]


class Student(nn.Module):
    def __init__(self, d=512, layers=4, heads=8, ff=2048, past=20, future=4, out_dim=1024):
        super().__init__()
        self.fe = ConvFrontEnd()
        self.proj_in = nn.Sequential(nn.LayerNorm(512), nn.Linear(512, d))
        self.pos = nn.Conv1d(d, d, 31, padding=15, groups=16)  # convolutional relative position, like HuBERT
        enc = nn.TransformerEncoderLayer(d, heads, ff, dropout=0.0, activation="gelu", batch_first=True, norm_first=True)
        self.tf = nn.TransformerEncoder(enc, layers)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, out_dim))
        self.past, self.future = past, future

    def local_mask(self, n, device):
        i = torch.arange(n, device=device)
        rel = i[None, :] - i[:, None]  # key - query
        return (rel < -self.past) | (rel > self.future)  # True = masked

    def forward(self, wav, n25):
        h = self.proj_in(self.fe(wav))                        # [B, T50, d]
        h = h + self.pos(h.transpose(1, 2)).transpose(1, 2)
        h = self.tf(h, mask=self.local_mask(h.shape[1], h.device))
        t50 = 2 * n25
        if h.shape[1] < t50:
            h = F.pad(h, (0, 0, 0, t50 - h.shape[1]), mode="replicate")
        h = h[:, :t50].reshape(h.shape[0], n25, 2, -1).mean(2)  # 50 -> 25 fps, as Ditto's wav2feat
        return self.out(h)                                     # [B, n25, 1024]
