import torch
import torch.nn as nn

__all__ = ["SCIGamma"]


class EnhanceNetwork(nn.Module):
    def __init__(self, c=3, channels=3, layers=1):
        super().__init__()
        self.layers = layers
        self.in_conv = nn.Sequential(nn.Conv2d(c, channels, 3, 1, 1), nn.ReLU())
        self.conv = nn.Sequential(nn.Conv2d(channels, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.out_conv = nn.Sequential(nn.Conv2d(channels, c, 3, 1, 1), nn.Sigmoid())

    def forward(self, v):
        fea = self.in_conv(v)
        for _ in range(self.layers):
            fea = fea + self.conv(fea)
        u = self.out_conv(fea)
        return (v + u).clamp(1e-4, 1.0)


class CalibrateNetwork(nn.Module):
    def __init__(self, c=3, channels=16, layers=3):
        super().__init__()
        self.layers = layers
        self.in_conv = nn.Sequential(nn.Conv2d(c, channels, 3, 1, 1), nn.BatchNorm2d(channels), nn.ReLU())
        self.convs = nn.Sequential(
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, 1, 1),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
        )
        self.out_conv = nn.Sequential(nn.Conv2d(channels, c, 3, 1, 1), nn.Sigmoid())

    def forward(self, z):
        fea = self.in_conv(z)
        for _ in range(self.layers):
            fea = fea + self.convs(fea)
        return z - self.out_conv(fea)


class SCIGamma(nn.Module):
    def __init__(
        self,
        c1=3,
        c2=3,
        alpha=2.0,
        stages=3,
        infer_stages=1,
        enh_channels=3,
        enh_layers=1,
        cal_channels=16,
        cal_layers=3,
        lum_from="enhanced",
        eps=1e-4,
    ):
        super().__init__()
        if not isinstance(c1, int) or not isinstance(c2, int):
            raise TypeError(f"SCIGamma(c1, c2, ...): c1 and c2 must be channel counts (int), got {c1!r}, {c2!r}")
        if c2 != c1:
            raise ValueError(f"SCIGamma outputs an image, so c2 must equal c1 ({c1}), got {c2}")
        if alpha <= 0 or stages < 1 or infer_stages < 1 or lum_from not in ("enhanced", "input"):
            raise ValueError("SCIGamma: need alpha > 0, stages >= 1, infer_stages >= 1, lum_from in {'enhanced', 'input'}")
        self.alpha = float(alpha)
        self.stages = int(stages)
        self.infer_stages = int(infer_stages)
        self.lum_from = lum_from
        self.eps = eps
        self.enhance = EnhanceNetwork(c1, enh_channels, enh_layers)
        self.calibrate = CalibrateNetwork(c1, cal_channels, cal_layers)

    @staticmethod
    def luminance(img):
        if img.shape[1] == 3:
            y = 0.299 * img[:, 0] + 0.587 * img[:, 1] + 0.114 * img[:, 2]
        else:
            y = img.mean(1)
        return y.mean(dim=(1, 2)).clamp(0.0, 1.0)

    def gamma(self, ref):
        L = self.luminance(ref.detach())
        return (1.0 / (1.0 + self.alpha * (1.0 - L))).view(-1, 1, 1, 1)

    def forward(self, y):
        T = self.stages if self.training else self.infer_stages
        v = y
        for t in range(T):
            x = self.enhance(v)
            if t < T - 1:
                z = (y / x).clamp(0.0, 1.0)
                v = y + self.calibrate(z)
        r = (y / x).clamp(0.0, 1.0)
        g = self.gamma(r if self.lum_from == "enhanced" else y)
        return torch.where(r > 0, r.clamp(min=self.eps).pow(g), torch.zeros_like(r))


if __name__ == "__main__":
    m = SCIGamma(3, 3)
    print(f"params: {sum(p.numel() for p in m.parameters())}")

    img = torch.rand(2, 3, 128, 128) * 0.2
    m.train()
    out = m(img)
    out.mean().backward()
    print("train:", tuple(out.shape), "finite:", bool(torch.isfinite(out).all()),
          "K_theta grad:", m.calibrate.in_conv[0].weight.grad is not None)

    m.eval()
    with torch.no_grad():
        out = m(img)
    print("eval :", tuple(out.shape), "range:", round(out.min().item(), 4), round(out.max().item(), 4))

    for L in (0.1, 0.5):
        print(f"gamma(L={L}) = {m.gamma(torch.full((1, 3, 4, 4), L)).item():.3f}")
