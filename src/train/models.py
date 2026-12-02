"""Các model so sánh. Đầu vào x (B, N, F); đầu ra LOGITS (B, C) — không có softmax ở cuối
(nn.CrossEntropyLoss tự làm log-softmax bên trong)."""
import torch
from torch import nn


class MLP(nn.Module):
    """Mốc: làm phẳng N frame thành 1 vector, bỏ qua thứ tự thời gian."""
    def __init__(self, n_frames, n_feat, n_class, hidden=512, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),                                   # (B, N*F)
            nn.Linear(n_frames * n_feat, hidden), nn.BatchNorm1d(hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.BatchNorm1d(hidden // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden // 2, n_class))

    def forward(self, x):
        return self.net(x)


class GRU(nn.Module):
    """Chiếu đặc trưng -> GRU theo thời gian -> trung bình các bước + bước cuối -> phân lớp."""
    def __init__(self, n_frames, n_feat, n_class, hidden=128, layers=2, dropout=0.3, bidirectional=False):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_feat, hidden), nn.LayerNorm(hidden), nn.ReLU(), nn.Dropout(dropout))
        self.gru = nn.GRU(hidden, hidden, layers, batch_first=True, dropout=dropout, bidirectional=bidirectional)
        d = hidden * (2 if bidirectional else 1)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * d, n_class))

    def forward(self, x):
        h, _ = self.gru(self.proj(x))                      # (B, N, d)
        return self.head(torch.cat([h.mean(1), h[:, -1]], 1))


class Conv1D(nn.Module):
    """Tích chập theo thời gian (kernel 5), gộp max theo thời gian."""
    def __init__(self, n_frames, n_feat, n_class, hidden=128, dropout=0.3):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv1d(i, o, 5, padding=2), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(dropout))
        self.net = nn.Sequential(block(n_feat, hidden), block(hidden, hidden), block(hidden, hidden))
        self.head = nn.Linear(hidden, n_class)

    def forward(self, x):
        h = self.net(x.transpose(1, 2))                     # (B, hidden, N)
        return self.head(h.amax(2))


def build(name, n_frames, n_feat, n_class):
    if name == "mlp":
        return MLP(n_frames, n_feat, n_class)
    if name == "gru":
        return GRU(n_frames, n_feat, n_class)
    if name == "bigru":
        return GRU(n_frames, n_feat, n_class, bidirectional=True)
    if name == "conv1d":
        return Conv1D(n_frames, n_feat, n_class)
    raise ValueError(name)
