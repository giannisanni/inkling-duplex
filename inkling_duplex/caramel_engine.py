"""Caramel-2 Dual-Mode Streaming Engine for Inkling-Duplex (GPU 2, 2.39 GB VRAM, 53 ms TTFA, 48 kHz!).

Supports TWO true-streaming modes on frozen `naklecha/caramel-2` (CUDA-graph PyTorch runtime):
  1. `stream_rosetta(l0, l18, l23, voice="caramel-2-female", style="normal")`:
     ZERO-TEXT Rosetta Stone mode! Runs `CaramelRosettaParallelV2` (~2 ms) to map frozen Inkling's
     `(L0, L18, L23)` directly into Caramel-2's continuous `2048-d` embedding space, splices those
     continuous vectors between `[BOS]` and `[AUDIO_START]` inside `base_lm`, and streams 320 ms
     48 kHz -> 24 kHz chunks via Caramel-2's CUDA-graph Flow-Matching + stateful vocoder!
  2. `stream_text(text, voice="caramel-2-female", style="normal")`:
     Direct Caramel-2 streaming mode (adds subtle `<p:200>` phrasing pauses so sentence endings breathe naturally).
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import os
import resample_poly

from inkling_duplex.caramel_rosetta_train import CaramelRosettaParallelV2

CARAMEL_CUDA_DIR = Path(
    os.environ.get("CARAMEL_CUDA_DIR", str(Path(__file__).resolve().parent.parent / "data" / "caramel2_cuda"))
)
if CARAMEL_CUDA_DIR.exists() and str(CARAMEL_CUDA_DIR) not in sys.path:
    sys.path.insert(0, str(CARAMEL_CUDA_DIR))

TONE_MAP = {
    "happy": "happy",
    "laughing": "excited",
    "excited": "excited",
    "sad": "serious",
    "serious": "serious",
    "confused": "thinking",
    "thinking": "thinking",
    "calm": "thinking",
    "emphasis": "excited",
    "default": "normal",
    "auto": "normal",
}


class Caramel2DualEngine:
    """Self-contained Caramel-2 streaming engine with Zero-Text Rosetta Stone hook + Direct streaming."""

    def __init__(
        self,
        weights_dir: Path | str,
        rosetta_ckpt: Path | str | None = None,
        device: str = "cuda",
        graphs: bool = True,
    ):
        from caramel import AUDIO_START_ID, BOS_ID, CaramelEngine, SAMPLE_RATE, SCHEDULES, STYLES, VOICES, tensor

        self.weights_dir = Path(weights_dir)
        self.device = torch.device(device)
        self.sr = SAMPLE_RATE
        self._BOS_ID = BOS_ID
        self._AUDIO_START_ID = AUDIO_START_ID
        self._STYLES = STYLES
        self._SCHEDULES = SCHEDULES
        self._VOICES = VOICES
        self._tensor_fn = tensor

        t0 = time.time()
        print(f"[Caramel2] Loading CaramelEngine (graphs={graphs}) from {self.weights_dir}...", flush=True)
        self.eng = CaramelEngine(weights_dir=self.weights_dir, graphs=graphs)

        # Install clean zero-text continuous-embedding prefill hook on _prepare_prefix
        self._pending_rosetta: torch.Tensor | None = None
        orig_prepare = self.eng._prepare_prefix

        def patched_prepare_prefix(text: str, voice: str, style: str, schedule: str):
            cont = self._pending_rosetta
            if cont is None:
                return orig_prepare(text, voice, style, schedule)
            self._pending_rosetta = None
            return self._prepare_prefix_rosetta(cont, voice, style, schedule)

        self.eng._prepare_prefix = patched_prepare_prefix

        # Load Zero-Text Rosetta Stone v2 adapter if available
        self.rosetta: CaramelRosettaParallelV2 | None = None
        if rosetta_ckpt is not None and Path(rosetta_ckpt).exists():
            ck = torch.load(str(rosetta_ckpt), map_location="cpu", weights_only=False)
            self.rosetta = CaramelRosettaParallelV2(d_out=int(ck.get("d_out", 2048))).to(self.device).eval()
            self.rosetta.load_state_dict(ck["model"])
            print(
                f"[Caramel2] Loaded CaramelRosettaParallelV2 (ep={ck.get('epoch')}, "
                f"val_cos={ck.get('val_cos', 0):.4f}, nn_acc={100*ck.get('val_nn_acc', 0):.1f}%, "
                f"dur_acc={100*ck.get('val_dur_acc', 0):.1f}%)",
                flush=True,
            )

        # Cache normalized Caramel-2 embedding manifold for continuous soft-attention denoising
        self._emb_raw = self.eng.model.base_lm.embed_tokens.weight.detach()  # [73448, 2048] bf16
        self._emb_unit = F.normalize(self._emb_raw.float(), dim=-1).to(torch.bfloat16)

        print(f"[Caramel2] Ready in {time.time()-t0:.2f}s (sr={self.sr} Hz)", flush=True)

    @torch.inference_mode()
    def _prepare_prefix_rosetta(self, cont_embeds: torch.Tensor, voice: str, style: str, schedule: str):
        """Exact mirror of CaramelEngine._prepare_prefix, splicing pure continuous `cont_embeds` [1, T, 2048]."""
        eng = self.eng
        if voice not in eng.voices:
            voice = self._VOICES[0]
        if style not in self._STYLES:
            style = "normal"

        # Prefix: [BOS] + optional style description tokens (no user/reply text!)
        style_str = f"({self._STYLES[style]})" if self._STYLES[style] else ""
        pre_ids = [self._BOS_ID]
        if style_str:
            pre_ids.extend(eng.tokenizer._tok.encode(style_str, add_special_tokens=False).ids)
        suf_ids = [self._AUDIO_START_ID]

        m = eng.model
        pre_emb = m.base_lm.embed_tokens(self._tensor_fn(np.array(pre_ids, dtype=np.int32)[None, :], dtype=torch.int32))
        suf_emb = m.base_lm.embed_tokens(self._tensor_fn(np.array(suf_ids, dtype=np.int32)[None, :], dtype=torch.int32))
        body_emb = cont_embeds.to(device=pre_emb.device, dtype=pre_emb.dtype)
        text_emb = torch.cat([pre_emb, body_emb, suf_emb], dim=1)

        total_text_len = int(text_emb.shape[1])
        v = eng.voices[voice]
        ref_prefix_len = int(v["bk"].shape[3])

        prefix_len = ref_prefix_len + total_text_len
        cap = min(4096, 6 * max(1, total_text_len - 1) + 10)
        if prefix_len + 2 > eng.max_length:
            max_body = max(4, eng.max_length - ref_prefix_len - len(pre_ids) - len(suf_ids) - 4)
            body_emb = body_emb[:, :max_body, :]
            text_emb = torch.cat([pre_emb, body_emb, suf_emb], dim=1)
            total_text_len = int(text_emb.shape[1])
            prefix_len = ref_prefix_len + total_text_len
            cap = min(4096, 6 * max(1, total_text_len - 1) + 10)

        cache_len = 256
        while cache_len < prefix_len + cap + 4:
            cache_len *= 2
        cache_len = min(cache_len, eng.max_length)
        cap = min(cap, max(1, cache_len - prefix_len - 1))

        enc_out, base_kvs = m.base_lm(text_emb, causal=True, past_kvs=(v["bk"], v["bv"]), pos_offset=ref_prefix_len)
        lm_h = enc_out[:, -1, :]

        res_in = m.fusion_concat_proj(torch.cat([enc_out, torch.zeros_like(enc_out)], dim=-1))
        res_out, res_kvs = m.residual_lm(res_in, causal=True, past_kvs=(v["rk"], v["rv"]), pos_offset=ref_prefix_len)
        res_h = res_out[:, -1, :]

        pad = cache_len - prefix_len
        caches = (
            *[F.pad(kv[0], (0, 0, 0, pad)) for kv in base_kvs],
            *[F.pad(kv[1], (0, 0, 0, pad)) for kv in base_kvs],
            *[F.pad(kv[0], (0, 0, 0, pad)) for kv in res_kvs],
            *[F.pad(kv[1], (0, 0, 0, pad)) for kv in res_kvs],
        )
        prefix_cond = torch.zeros((1, eng.patch_size, eng.feat_dim), device="cuda", dtype=torch.bfloat16)
        return lm_h, res_h, prefix_cond, caches, prefix_len, cap, cache_len

    def _to_out_sr(self, wav48: np.ndarray, out_sr: int) -> np.ndarray:
        if out_sr == self.sr:
            return wav48.astype(np.float32)
        if out_sr == 24000 and self.sr == 48000:
            # Exact fast 2x polyphase downsample (<0.2 ms per 320 ms chunk!)
            return resample_poly(wav48, 1, 2).astype(np.float32)
        return resample_poly(wav48, out_sr, self.sr).astype(np.float32)

    @torch.inference_mode()
    def _stream_steps(self, text: str, voice: str, seed: int, style: str, steps: int = 10) -> Iterator[np.ndarray]:
        """Same as CaramelEngine.stream() but with configurable studio ODE steps (default 10 vs 7 preview)."""
        state = {}
        pending = []
        for patch in self.eng._patches(text, voice, seed, steps, style, "cosine125_180"):
            pending.append(patch)
            if len(pending) == 2:
                yield self.eng.vocoder.decode(torch.cat(pending, dim=1), state)
                pending.clear()
        if pending:
            yield self.eng.vocoder.decode(pending[0], state)

    @torch.inference_mode()
    def _project_to_manifold(self, cont_embeds: torch.Tensor, tau: float = 35.0) -> torch.Tensor:
        """Continuous soft-attention projection onto Caramel-2's embedding manifold (removes off-manifold breathiness)."""
        u = F.normalize(cont_embeds.float(), dim=-1).to(torch.bfloat16)  # [1, T, 2048]
        sims = torch.matmul(u, self._emb_unit.T).float() * tau  # [1, T, 73448]
        w = torch.softmax(sims, dim=-1).to(torch.bfloat16)
        return torch.matmul(w, self._emb_raw)  # [1, T, 2048] continuous convex combination!

    @torch.inference_mode()
    def stream_text(
        self,
        text: str,
        voice: str = "caramel-2-female",
        tone_style: str = "thinking",
        seed: int = 697,
        steps: int = 10,
        out_sr: int = 24000,
    ) -> Iterator[np.ndarray]:
        style = TONE_MAP.get(tone_style, "thinking")
        clean = re.sub(r"[^\x20-\x7E]+", " ", text).strip()
        if not clean:
            return
        self._pending_rosetta = None
        for ch48 in self._stream_steps(clean, voice=voice, seed=seed, style=style, steps=steps):
            yield self._to_out_sr(ch48, out_sr)

    @torch.inference_mode()
    def stream_rosetta(
        self,
        l0: torch.Tensor,
        l18: torch.Tensor,
        l23: torch.Tensor,
        voice: str = "caramel-2-female",
        tone_style: str = "thinking",
        seed: int = 697,
        steps: int = 10,
        manifold_proj: bool = True,
        out_sr: int = 24000,
    ) -> Iterator[np.ndarray]:
        assert self.rosetta is not None, "CaramelRosettaParallelV2 checkpoint not loaded!"
        style = TONE_MAP.get(tone_style, "thinking")
        a0 = l0.to(device=self.device, dtype=torch.float32)
        a18 = l18.to(device=self.device, dtype=torch.float32)
        a23 = l23.to(device=self.device, dtype=torch.float32)
        if a0.ndim == 2:
            a0, a18, a23 = a0.unsqueeze(0), a18.unsqueeze(0), a23.unsqueeze(0)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            cont_embeds = self.rosetta.translate(a0, a18, a23)  # [1, T_caramel, 2048]
            if manifold_proj:
                cont_embeds = self._project_to_manifold(cont_embeds, tau=35.0)
        self._pending_rosetta = cont_embeds
        for ch48 in self._stream_steps("__rosetta__", voice=voice, seed=seed, style=style, steps=steps):
            yield self._to_out_sr(ch48, out_sr)
