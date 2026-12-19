"""CIELAB (D65) in torch, and CIEDE2000 for judging results."""
import math

import torch

import look

_M = torch.tensor([[0.4124564, 0.3575761, 0.1804375],
                   [0.2126729, 0.7151522, 0.0721750],
                   [0.0193339, 0.1191920, 0.9503041]], dtype=torch.float64)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883], dtype=torch.float64)


def lab(srgb):
    """Display sRGB 0..1 [..., 3] → L*a*b* [..., 3]."""
    lin = look.srgb_decode(srgb.clamp(0, 1))
    xyz = lin @ _M.to(srgb).T / _WHITE.to(srgb)
    d = 6 / 29
    f = torch.where(xyz > d ** 3, xyz.clamp(min=d ** 3) ** (1 / 3), xyz / (3 * d * d) + 4 / 29)
    return torch.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def de2000(lab1, lab2):
    """CIEDE2000 per pixel (Sharma, Wu, Dalal 2005)."""
    L1, a1, b1 = lab1.unbind(-1)
    L2, a2, b2 = lab2.unbind(-1)
    C1 = torch.hypot(a1, b1)
    C2 = torch.hypot(a2, b2)
    Cm = (C1 + C2) / 2
    G = 0.5 * (1 - torch.sqrt(Cm ** 7 / (Cm ** 7 + 25.0 ** 7)))
    a1p, a2p = a1 * (1 + G), a2 * (1 + G)
    C1p, C2p = torch.hypot(a1p, b1), torch.hypot(a2p, b2)
    h1p = torch.remainder(torch.atan2(b1, a1p), 2 * math.pi)
    h2p = torch.remainder(torch.atan2(b2, a2p), 2 * math.pi)
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = torch.where(dh > math.pi, dh - 2 * math.pi, torch.where(dh < -math.pi, dh + 2 * math.pi, dh))
    dh = torch.where(C1p * C2p == 0, torch.zeros_like(dh), dh)
    dHp = 2 * torch.sqrt(C1p * C2p) * torch.sin(dh / 2)
    Lm = (L1 + L2) / 2
    Cmp = (C1p + C2p) / 2
    hs = h1p + h2p
    hm = torch.where(C1p * C2p == 0, hs,
                     torch.where((h1p - h2p).abs() <= math.pi, hs / 2,
                                 torch.where(hs < 2 * math.pi, (hs + 2 * math.pi) / 2, (hs - 2 * math.pi) / 2)))
    T = 1 - 0.17 * torch.cos(hm - math.radians(30)) + 0.24 * torch.cos(2 * hm) \
        + 0.32 * torch.cos(3 * hm + math.radians(6)) - 0.20 * torch.cos(4 * hm - math.radians(63))
    dtheta = math.radians(30) * torch.exp(-(((torch.rad2deg(hm) - 275) / 25) ** 2))
    Rc = 2 * torch.sqrt(Cmp ** 7 / (Cmp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lm - 50) ** 2 / torch.sqrt(20 + (Lm - 50) ** 2)
    Sc = 1 + 0.045 * Cmp
    Sh = 1 + 0.015 * Cmp * T
    Rt = -torch.sin(2 * dtheta) * Rc
    return torch.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh))


if __name__ == "__main__":
    # Sharma's test pairs 1, 7, 17, 25: 2.0425, 0.0, 27.1492, 1.2644
    a = torch.tensor([[50, 2.6772, -79.7751], [50, 0, 0], [50, 2.5, 0], [60.2574, -34.0099, 36.2677]], dtype=torch.float64)
    b = torch.tensor([[50, 0, -82.7485], [50, -1, 2], [73, 25, -18], [60.4626, -34.1751, 39.4387]], dtype=torch.float64)
    print(de2000(a, b))
