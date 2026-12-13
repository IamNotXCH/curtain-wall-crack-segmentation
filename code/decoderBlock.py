import torch
from torch import nn
from segmentation_models_pytorch.base import modules as md

if __package__:
    from .attentionModules import MultiScaleAttention
else:
    from attentionModules import MultiScaleAttention


class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            skip_channels,
            out_channels,
            use_batchnorm=True,
            attention_type=None,
    ):
        super().__init__()
        mid_channels=(in_channels+out_channels)//2
        self.convT = nn.ConvTranspose2d(in_channels=in_channels, out_channels=in_channels, kernel_size=4, stride=2, padding=1)
        self.attention1 = md.Attention(attention_type, in_channels=in_channels + skip_channels)
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, mid_channels, kernel_size=3, padding=1, bias=not (use_batchnorm)),
            nn.BatchNorm2d(mid_channels) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True))        

        self.conv2 = nn.Sequential(
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=2, dilation=2, bias=not (use_batchnorm)),
            nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True))             
        self.attention2 = md.Attention(attention_type, in_channels=out_channels)

        self.conv3 = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=3, dilation=3, bias=not (use_batchnorm)),
            nn.BatchNorm2d(out_channels) if use_batchnorm else nn.Identity(),
            nn.ReLU(inplace=True))             
        self.attention3 = md.Attention(attention_type, in_channels=out_channels)
        if skip_channels > 0:
            self.multiAttention = MultiScaleAttention(skip_channels)
        else:
            self.multiAttention = nn.Identity()

    def forward(self, x, skip=None, i=None):
        # x = F.interpolate(x, scale_factor=2, mode="nearest")
        x = self.convT(x)
        if skip is not None:
            if i is not None and i == 2:
                skip = self.multiAttention(skip)
            x = torch.cat([x, skip], dim=1)
            x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        x = self.conv3(x)
        x = self.attention3(x)
        return x
