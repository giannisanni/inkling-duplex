"""100% pure-PyTorch Vocos-24kHz wrapper (loads exact charactr/vocos-mel-24khz weights & mel filterbank with zero torchaudio/vocos dependency)."""

from __future__ import annotations

import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download


class _ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int = 512, intermediate_dim: int = 1536):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, intermediate_dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(intermediate_dim, dim)
        self.gamma = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x)
        x = x.transpose(1, 2)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        x = self.gamma * x
        x = x.transpose(1, 2)
        return residual + x


class _VocosBackbone(nn.Module):
    def __init__(self, input_channels: int = 100, dim: int = 512, intermediate_dim: int = 1536, num_layers: int = 8):
        super().__init__()
        self.embed = nn.Conv1d(input_channels, dim, kernel_size=7, padding=3)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.convnext = nn.ModuleList([_ConvNeXtBlock(dim=dim, intermediate_dim=intermediate_dim) for _ in range(num_layers)])
        self.final_layer_norm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embed(x)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for blk in self.convnext:
            x = blk(x)
        return self.final_layer_norm(x.transpose(1, 2))


class _ISTFT(nn.Module):
    def __init__(self, n_fft: int = 1024, hop_length: int = 256):
        super().__init__()
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.register_buffer("window", torch.hann_window(n_fft))

    def forward(self, spec: torch.Tensor) -> torch.Tensor:
        return torch.istft(spec, self.n_fft, self.hop_length, self.n_fft, window=self.window, center=True)


class _ISTFTHead(nn.Module):
    def __init__(self, dim: int = 512, n_fft: int = 1024, hop_length: int = 256):
        super().__init__()
        self.out = nn.Linear(dim, n_fft + 2)
        self.istft = _ISTFT(n_fft=n_fft, hop_length=hop_length)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.out(x).transpose(1, 2)
        mag, p = x.chunk(2, dim=1)
        mag = torch.exp(mag).clip(max=1e2)
        S = mag * (torch.cos(p) + 1j * torch.sin(p))
        return self.istft(S)


class Vocos24k(nn.Module):
    """Exact bit-for-bit charactr/vocos-mel-24khz Mel extractor + 24 kHz GAN vocoder (pure PyTorch)."""

    def __init__(self):
        super().__init__()
        self.backbone = _VocosBackbone(input_channels=100, dim=512, intermediate_dim=1536, num_layers=8)
        self.head = _ISTFTHead(dim=512, n_fft=1024, hop_length=256)
        self.register_buffer("mel_fb", torch.zeros(513, 100))
        self.register_buffer("stft_win", torch.hann_window(1024))

    @classmethod
    def from_pretrained(cls, repo_id: str = "charactr/vocos-mel-24khz") -> "Vocos24k":
        wt_path = hf_hub_download(repo_id, "pytorch_model.bin")
        sd = torch.load(wt_path, map_location="cpu", weights_only=True)
        model = cls()
        mapped = {}
        for k, v in sd.items():
            if k == "feature_extractor.mel_spec.mel_scale.fb":
                mapped["mel_fb"] = v
            elif k == "feature_extractor.mel_spec.spectrogram.window":
                mapped["stft_win"] = v
            elif k.startswith("backbone.") or k.startswith("head."):
                mapped[k] = v
        missing, unexpected = model.load_state_dict(mapped, strict=True)
        assert not missing and not unexpected, f"Vocos24k mismatch: missing={missing} unexpected={unexpected}"
        return model.eval()

    @torch.inference_mode()
    def encode_mel(self, wav24: torch.Tensor) -> torch.Tensor:
        """Encode 24 kHz waveform `(B, S)` -> 100-bin Log-Mel `(B, 100, T)` matching Vocos MelSpectrogramFeatures."""
        spec = torch.stft(
            wav24.float(),
            n_fft=1024,
            hop_length=256,
            win_length=1024,
            window=self.stft_win,
            center=True,
            pad_mode="reflect",
            return_complex=True,
        ).abs()  # (B, 513, T), power=1
        mel = torch.matmul(spec.transpose(1, 2), self.mel_fb).transpose(1, 2)  # (B, 100, T)
        return torch.log(torch.clamp(mel, min=1e-7))

    @torch.inference_mode()
    def decode_mel(self, mel: torch.Tensor) -> torch.Tensor:
        """Decode 100-bin Log-Mel `(B, 100, T)` -> 24 kHz waveform `(B, S)`."""
        return self.head(self.backbone(mel.float()))
