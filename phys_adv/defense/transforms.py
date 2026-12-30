import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LogAttenuationTransform(nn.Module):
    """
    Miền hấp thụ tuyến tính theo định luật Beer-Lambert: A = -log(x + eps).
    Biến suy giảm dạng nhân của vật cản X-quang thành dạng cộng tuyến tính.
    Đầu vào/đầu ra: tensor (B, 3, H, W) trong [0, 1], khả vi hoàn toàn.
    """
    def __init__(self, eps: float = 1e-3):
        super().__init__()
        self.eps = eps
        self.norm_factor = -math.log(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_safe = x.clamp(min=self.eps, max=1.0)
        att = -torch.log(x_safe) / self.norm_factor
        return att.clamp(0.0, 1.0)


class HaarWaveletTransform(nn.Module):
    """
    Biến đổi Wavelet Haar 2D khả vi, giữ nguyên kích thước (H, W) và tọa độ hộp khung.
    - mode="ll": chỉ giữ băng tần thấp LL rồi nội suy về (H, W) (triệt tiêu dây mảnh/nhiễu biên)
    - mode="denoise": ngưỡng mềm (soft-threshold) trên 3 băng tần cao LH, HL, HH rồi tái tạo IDWT
    """
    def __init__(self, mode: str = "denoise", threshold: float = 0.05):
        super().__init__()
        assert mode in ("ll", "denoise")
        self.mode = mode
        self.threshold = threshold

    @staticmethod
    def _soft_thresh(t: torch.Tensor, thr: float) -> torch.Tensor:
        return torch.sign(t) * F.relu(torch.abs(t) - thr)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        pad_h, pad_w = H % 2, W % 2
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

        x00 = x[:, :, 0::2, 0::2]
        x01 = x[:, :, 0::2, 1::2]
        x10 = x[:, :, 1::2, 0::2]
        x11 = x[:, :, 1::2, 1::2]

        ll = 0.25 * (x00 + x01 + x10 + x11)
        if self.mode == "ll":
            out = F.interpolate(ll, size=(H, W), mode="bilinear", align_corners=False)
            return out.clamp(0.0, 1.0)

        lh = self._soft_thresh(0.25 * (x00 + x01 - x10 - x11), self.threshold)
        hl = self._soft_thresh(0.25 * (x00 - x01 + x10 - x11), self.threshold)
        hh = self._soft_thresh(0.25 * (x00 - x01 - x10 + x11), self.threshold)

        # Nghịch đảo Haar 2D (IDWT)
        y00 = ll + lh + hl + hh
        y01 = ll + lh - hl - hh
        y10 = ll - lh + hl - hh
        y11 = ll - lh - hl + hh

        out = torch.zeros_like(x)
        out[:, :, 0::2, 0::2] = y00
        out[:, :, 0::2, 1::2] = y01
        out[:, :, 1::2, 0::2] = y10
        out[:, :, 1::2, 1::2] = y11
        return out[:, :, :H, :W].clamp(0.0, 1.0)


class FFTPhasePreservingTransform(nn.Module):
    """
    Miền Fourier bảo toàn pha + nén biên độ + lọc thông thấp mượt, sau đó IFFT về miền không gian.
    Giảm ảnh hưởng cường độ sáng cực đoan của kim loại nặng trong khi giữ cấu trúc hình học vũ khí.
    """
    def __init__(self, amp_gamma: float = 0.75, cutoff_ratio: float = 0.65):
        super().__init__()
        self.amp_gamma = amp_gamma
        self.cutoff_ratio = cutoff_ratio

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        spec = torch.fft.rfft2(x, dim=(-2, -1))
        amp = torch.abs(spec).clamp(min=1e-6)
        phase = spec / amp

        # Mặt nạ Gaussian thông thấp trên lưới tần số chuẩn hóa
        fy = torch.fft.fftfreq(H, device=x.device).view(H, 1)
        fx = torch.fft.rfftfreq(W, device=x.device).view(1, W // 2 + 1)
        radius = torch.sqrt(fx ** 2 + fy ** 2) / 0.5  # chuẩn hóa về [0, ~1.41]
        lowpass = torch.exp(-0.5 * (radius / max(self.cutoff_ratio, 1e-3)) ** 2)

        new_spec = (amp ** self.amp_gamma) * phase * lowpass
        rec = torch.fft.irfft2(new_spec, s=(H, W), dim=(-2, -1))

        # Chuẩn hóa ổn định từng ảnh về [0, 1]
        rec_min = rec.amin(dim=(-2, -1), keepdim=True)
        rec_max = rec.amax(dim=(-2, -1), keepdim=True)
        rec = (rec - rec_min) / (rec_max - rec_min).clamp(min=1e-6)
        return rec.clamp(0.0, 1.0)
