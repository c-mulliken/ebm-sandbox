import torch
import torch.nn as nn

class EBM(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 64, 3, stride=1, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(64, 128, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 256, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
            nn.Conv2d(256, 512, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2),
        )
        self.fc = nn.Linear(512 * 4 * 4, 1)

    def forward(self, x):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        return self.fc(h)

class ResBlock(nn.Module):
    def __init__(self, channels):
        super(ResBlock, self).__init__()
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(channels, channels, kernel_size=3, padding=1))
        self.bn1 = nn.GroupNorm(num_groups=32, num_channels=channels)
        self.bn2 = nn.GroupNorm(num_groups=32, num_channels=channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out += x
        out = self.relu(out)
        return out
    
class DownResBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(DownResBlock, self).__init__()
        self.conv1 = nn.utils.spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1))
        self.conv2 = nn.utils.spectral_norm(nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1))
        self.bn1 = nn.GroupNorm(num_groups=32, num_channels=out_channels)
        self.bn2 = nn.GroupNorm(num_groups=32, num_channels=out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.shortcut = nn.utils.spectral_norm(nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=2))

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        shortcut = self.shortcut(x)
        out += shortcut
        out = self.relu(out)
        return out

class ResNet(nn.Module):
    def __init__(self, n_labels=10):
        super(ResNet, self).__init__()
        self.label_emb = nn.Embedding(n_labels, 256)
        self.initial_conv = nn.utils.spectral_norm(nn.Conv2d(3, 128, kernel_size=3, padding=1))
        self.resblocks = nn.Sequential(
            DownResBlock(128, 128),
            ResBlock(128),
            DownResBlock(128, 256),
            ResBlock(256),
            DownResBlock(256, 256),
            ResBlock(256)
        )
        self.fc = nn.utils.spectral_norm(nn.Linear(256, 1))
        
    def forward(self, x, y=None):
        out = self.initial_conv(x)
        out = self.resblocks(out)
        out = torch.mean(out, dim=[2, 3])  # global average pooling
        if y is not None:
            out += self.label_emb(y)
        out = self.fc(out)
        return out
