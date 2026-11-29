import torch
import torch.nn as nn
import torch.nn.functional as F

#create the residual block with a skip link
class ResBlock(nn.Module):
    def __init__(self, ch):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1)
    def forward(self, x):
        return x + self.conv2(F.relu(self.conv1(x)))

#build the model from the res blocks
class SuperResolutionModel(nn.Module):
    def __init__(self, num_channels=64, num_blocks=12):
        super().__init__()
        ch = num_channels
        #first layer that out the number of ch
        self.head = nn.Conv2d(3, ch, 3, padding=1)
        #we create num_blocks layers
        self.blocks = nn.Sequential(*[ResBlock(ch) for _ in range(num_blocks)])
        self.tail = nn.Conv2d(ch, ch, 3, padding=1)
        # kernel 8 with stride 4: neighbouring 4x4 output blocks overlap and blend
        # output size = (32-1)*4 - 2*2 + 8 = 128
        self.up = nn.ConvTranspose2d(ch, 3, kernel_size=8, stride=4, padding=2)
        nn.init.zeros_(self.up.weight)     # starts as exactly bicubic
        nn.init.zeros_(self.up.bias)

    def forward(self, x):
        #we create the model with the interpolate skip link from the beginning to the end
        base = F.interpolate(x, scale_factor=4, mode='bicubic', align_corners=False)
        f = self.head(x)
        f = f + self.tail(self.blocks(f))          # long skip over the blocks
        out = base + self.up(f)
        return out if self.training else out.clamp(0, 1)   # no clamp while training