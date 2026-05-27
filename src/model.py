import jittor as jt
from jittor import nn


class SA_Layer(nn.Module):
    """Self-Attention layer for PCT."""

    def __init__(self, channels):
        super().__init__()
        self.q_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.k_conv = nn.Conv1d(channels, channels // 4, 1, bias=False)
        self.q_conv.weight = self.k_conv.weight
        self.v_conv = nn.Conv1d(channels, channels, 1)
        self.trans_conv = nn.Conv1d(channels, channels, 1)
        self.after_norm = nn.BatchNorm1d(channels)
        self.act = nn.ReLU()
        self.softmax = nn.Softmax(dim=-1)

    def execute(self, x):
        x_q = self.q_conv(x).permute(0, 2, 1)  # (B, N, C//4)
        x_k = self.k_conv(x)                     # (B, C//4, N)
        x_v = self.v_conv(x)                     # (B, C, N)
        energy = jt.nn.bmm(x_q, x_k)            # (B, N, N)
        attention = self.softmax(energy)
        attention = attention / (1e-9 + attention.sum(dim=1, keepdims=True))
        x_r = jt.nn.bmm(x_v, attention)          # (B, C, N)
        x_r = self.act(self.after_norm(self.trans_conv(x - x_r)))
        x = x + x_r
        return x


class PCT(nn.Module):
    """Point Cloud Transformer for classification.

    Input:  (B, 3, N) point cloud
    Output: (B, num_classes) logits
    """

    def __init__(self, num_classes=40):
        super().__init__()
        self.conv1 = nn.Conv1d(3, 128, 1, bias=False)
        self.conv2 = nn.Conv1d(128, 128, 1, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.bn2 = nn.BatchNorm1d(128)

        self.sa1 = SA_Layer(128)
        self.sa2 = SA_Layer(128)
        self.sa3 = SA_Layer(128)
        self.sa4 = SA_Layer(128)

        self.conv_fuse = nn.Sequential(
            nn.Conv1d(512, 1024, 1, bias=False),
            nn.BatchNorm1d(1024),
            nn.LeakyReLU(scale=0.2))

        self.fc1 = nn.Linear(1024, 512, bias=False)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

        self.bn_fc1 = nn.BatchNorm1d(512)
        self.bn_fc2 = nn.BatchNorm1d(256)
        self.dp1 = nn.Dropout(p=0.5)
        self.dp2 = nn.Dropout(p=0.5)

    def execute(self, x):
        B, _, N = x.shape
        x = nn.relu(self.bn1(self.conv1(x)))
        x = nn.relu(self.bn2(self.conv2(x)))

        x1 = self.sa1(x)
        x2 = self.sa2(x1)
        x3 = self.sa3(x2)
        x4 = self.sa4(x3)

        x = jt.concat([x1, x2, x3, x4], dim=1)  # (B, 512, N)
        x = self.conv_fuse(x)                      # (B, 1024, N)
        x = jt.max(x, dim=2)                       # (B, 1024)

        x = nn.relu(self.bn_fc1(self.fc1(x)))
        x = self.dp1(x)
        x = nn.relu(self.bn_fc2(self.fc2(x)))
        x = self.dp2(x)
        x = self.fc3(x)
        return x
