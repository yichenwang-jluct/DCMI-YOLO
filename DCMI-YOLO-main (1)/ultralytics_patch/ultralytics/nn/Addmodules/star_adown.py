# ============================================================================
# Star-ADown: ADown with star-operation fusion (DCMI-YOLO, Section III-B)
# ============================================================================
# Location in the patched package:  ultralytics/nn/Addmodules/star_adown.py
#
# Refs:
#   ADown          - Wang et al., YOLOv9 (CVPR 2024)
#   Star Operation - Ma et al., "Rewrite the Stars", CVPR 2024
#
# Note: this version imports Conv from Ultralytics instead of redefining it,
#       so BN/SiLU and autopad stay consistent with the rest of the network.
# ============================================================================

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.nn.modules.conv import Conv  # standard Conv2d + BN + SiLU

__all__ = ("StarADown",)


class StarADown(nn.Module):
    """
    Star-ADown: lightweight downsampling with star-operation fusion.

    Pipeline (same dual-path skeleton as ADown, different fusion):
        x  -> AvgPool(2,1)         # smoothing (no spatial shrink)
        [x1, x2] = split(x, dim=1) # channel split
        y1 = Conv3x3, stride=2 (x1)             # spatial branch
        y2 = Conv1x1 ( MaxPool3x3, stride=2 (x2) )  # texture branch
        out = Conv1x1 ( ReLU6(y1) * y2 )         # ★ star fusion + projection

    Args:
        c1 (int): input channels (auto-passed by Ultralytics parse_model).
        c2 (int): output channels.

    Parameter cost vs ADown: one extra (c/2 -> c) 1x1 projection (~+20%).
    """

    def __init__(self, c1, c2):
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)   # stride-2 spatial branch
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)   # 1x1 texture branch (after maxpool)
        self.proj = Conv(self.c, c2, 1, 1, 0)       # restore channel count to c2
        self.act = nn.ReLU6()

    def forward(self, x):
        # Pre-downsampling smoothing (same as ADown)
        x = F.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)

        # Spatial branch: stride-2 3x3 conv
        y1 = self.cv1(x1)

        # Texture branch: max-pool then 1x1 conv
        y2 = F.max_pool2d(x2, 3, 2, 1)
        y2 = self.cv2(y2)

        # Star operation replaces concatenation
        fused = self.act(y1) * y2          # [B, c/2, H', W']
        return self.proj(fused)            # [B, c2, H', W']
