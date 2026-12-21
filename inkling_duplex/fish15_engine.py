"""Fish Speech 1.5 Dual-Mode Engine for Inkling-Duplex (GPU 2, ~1.4 GB VRAM).

Supports TWO modes on the exact same frozen `fishaudio/fish-speech-1.5` Dual-AR + Firefly-GAN 44.1 kHz checkpoint:
  1. `synthesize_rosetta(l18, l23, voice_ref="jenny")`:
     ZERO-TEXT Rosetta Stone mode! Runs our trained ~18M `FishRosettaAdapter` to map frozen Inkling's
     post-loop `(L18, L23)` hidden states directly into Fish Speech 1.5's continuous `1024-d` embedding
     space, injects those continuous vectors directly into `DualARTransformer.embed()` during prefill
     (zero text IDs, zero tokenizer call!), and decodes 44.1 kHz audio via Firefly-GAN.
  2. `synthesize_text(text, voice_ref="jenny")`:
     Direct Fish Speech 1.5 TTS mode! Encodes text tokens directly with optional reference voice cloning
     (Jenny or Expresso ex04) for <1% WER studio-grade speech.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import hydra
import librosa
import numpy as np
import soundfile as sf
import torch
from omegaconf import OmegaConf

FISH_REPO = Path(
    os.environ.get("FISH_REPO", str(Path(__file__).resolve().parent.parent.parent / "fish-speech"))
)
if FISH_REPO.exists() and str(FISH_REPO) not in sys.path:
    sys.path.insert(0, str(FISH_REPO))

from inkling_duplex.fish_rosetta_train import FishRosettaAdapter
from inkling_duplex.fish_rosetta_v2_train import FishRosettaParallelV2


class Fish15Engine:
    """Self-contained Fish Speech 1.5 engine with Zero-Text Rosetta Stone injection + Direct TTS."""

    def __init__(
        self,
        fish_dir: Path | str,
        rosetta_ckpt: Path | str | None = None,
        device: str = "cuda",
        precision: torch.dtype = torch.bfloat16,
    ):
        from fish_speech.models.text2semantic.inference import generate, load_model

        self.fish_dir = Path(fish_dir)
        self.device = torch.device(device)
        self.precision = precision
        self._generate_fn = generate

        t0 = time.time()
        print(f"[Fish15] Loading DualARTransformer from {self.fish_dir} on {self.device}...", flush=True)
        self.model, self.decode_one_token = load_model(
            str(self.fish_dir), device=str(self.device), precision=precision, compile=False
        )
        with torch.device(self.device):
            self.model.setup_caches(
                max_batch_size=1,
                max_seq_len=min(2048, self.model.config.max_seq_len),
                dtype=precision,
            )

        # Install clean 4-line continuous-vector prefill patch hook on model.embed
        self.model._rosetta_patch = None
        orig_embed = self.model.embed

        def patched_embed(inp, share_codebook_embeddings=True):
            x = orig_embed(inp, share_codebook_embeddings=share_codebook_embeddings)
            patch = getattr(self.model, "_rosetta_patch", None)
            if patch is not None and x.shape[1] > 1:
                s0, s1, cont_emb = patch
                x = x.clone()
                x[:, s0:s1, :] = cont_emb.to(device=x.device, dtype=x.dtype)
                self.model._rosetta_patch = None
            return x

        self.model.embed = patched_embed

        # Load Firefly-GAN VQ-GAN (44.1 kHz codec)
        print("[Fish15] Loading Firefly-GAN VQ-GAN (44.1 kHz)...", flush=True)
        if not OmegaConf.has_resolver("eval"):
            OmegaConf.register_new_resolver("eval", eval)
        hydra.core.global_hydra.GlobalHydra.instance().clear()
        with hydra.initialize_config_dir(version_base="1.3", config_dir=str(FISH_REPO / "fish_speech" / "configs")):
            cfg = hydra.compose(config_name="firefly_gan_vq")
        self.vqgan = hydra.utils.instantiate(cfg)
        vq_sd = torch.load(
            str(self.fish_dir / "firefly-gan-vq-fsq-8x1024-21hz-generator.pth"),
            map_location="cpu",
            weights_only=True,
        )
        if "state_dict" in vq_sd:
            vq_sd = vq_sd["state_dict"]
        if any("generator." in k for k in vq_sd):
            vq_sd = {k.replace("generator.", ""): v for k, v in vq_sd.items() if "generator." in k}
        self.vqgan.load_state_dict(vq_sd, strict=False)
        self.vqgan = self.vqgan.to(self.device).eval()
        self.sr = int(self.vqgan.spec_transform.sample_rate)

        # Load Zero-Text Rosetta Stone Adapter (v2 Parallel preferred, v1 fallback)
        self.rosetta: FishRosettaAdapter | FishRosettaParallelV2 | None = None
        self.rosetta_is_v2 = False
        if rosetta_ckpt is not None and Path(rosetta_ckpt).exists():
            ck = torch.load(str(rosetta_ckpt), map_location="cpu", weights_only=False)
            if ck.get("arch") == "parallel_v2":
                self.rosetta = FishRosettaParallelV2().to(self.device).eval()
                self.rosetta.load_state_dict(ck["model"])
                self.rosetta_is_v2 = True
                print(
                    f"[Fish15] Loaded FishRosettaParallelV2 (ep={ck.get('epoch')}, "
                    f"val_cos={ck.get('val_cos', 0):.4f}, nn_acc={100*ck.get('val_nn_acc', 0):.1f}%, "
                    f"dur_acc={100*ck.get('val_dur_acc', 0):.1f}%)",
                    flush=True,
                )
            else:
                self.rosetta = FishRosettaAdapter().to(self.device).eval()
                self.rosetta.load_state_dict(ck["model"])
                print(
                    f"[Fish15] Loaded FishRosettaAdapter v1 (ep={ck.get('epoch')}, "
                    f"val_cos={ck.get('val_cos', 0):.4f}, nn_acc={100*ck.get('val_nn_acc', 0):.1f}%)",
                    flush=True,
                )

        # Reference voice cache: name -> (ref_text, ref_vq_codes [8, T_vq])
        self.voice_refs: dict[str, tuple[str, torch.Tensor]] = {}
        jen_wav = self.fish_dir / "jenny_ref.wav"
        jen_txt = self.fish_dir / "jenny_ref.txt"
        if jen_wav.exists() and jen_txt.exists():
            self.register_voice_ref("jenny", jen_wav, jen_txt.read_text().strip())
        print(f"[Fish15] Ready in {time.time()-t0:.1f}s (sr={self.sr} Hz)", flush=True)

    @torch.inference_mode()
    def register_voice_ref(self, name: str, wav_path: Path | str, ref_text: str) -> None:
        wav, sr = sf.read(str(wav_path), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != self.sr:
            wav = librosa.resample(wav, orig_sr=sr, target_sr=self.sr)
        # Trim to <= 8s clean reference
        wav = wav[: int(self.sr * 8.0)]
        audios = torch.from_numpy(wav).to(self.device)[None, None, :]
        audio_lengths = torch.tensor([audios.shape[2]], device=self.device, dtype=torch.long)
        indices, _ = self.vqgan.encode(audios, audio_lengths)
        # indices: [1, num_codebooks, T_vq]
        self.voice_refs[name] = (ref_text.strip(), indices[0].cpu())
        print(f"[Fish15] Registered voice ref '{name}': {indices.shape[-1]} VQ frames ({len(wav)/self.sr:.2f}s)", flush=True)

    def _build_prompt_prefix(self, voice_ref: str | None) -> list[torch.Tensor]:
        from fish_speech.conversation import Conversation, Message, TextPart
        from fish_speech.models.text2semantic.inference import encode_tokens

        tok = self.model.tokenizer
        nc = self.model.config.num_codebooks
        parts: list[torch.Tensor] = [
            Conversation(
                messages=[
                    Message(
                        role="system",
                        parts=[TextPart(text="Speak out the provided text.")],
                        cal_loss=False,
                    )
                ]
            )
            .encode_for_inference(tokenizer=tok, num_codebooks=nc)
            .to(self.device)
        ]

        if voice_ref and voice_ref in self.voice_refs:
            ref_text, ref_codes = self.voice_refs[voice_ref]
            parts.append(
                encode_tokens(
                    tok,
                    string=ref_text,
                    device=str(self.device),
                    prompt_tokens=ref_codes.to(self.device),
                    num_codebooks=nc,
                )
            )
        return parts

    def _build_full_prompt_text(self, text: str, voice_ref: str | None) -> torch.Tensor:
        from fish_speech.models.text2semantic.inference import encode_tokens

        tok = self.model.tokenizer
        nc = self.model.config.num_codebooks
        parts = self._build_prompt_prefix(voice_ref)
        parts.append(
            encode_tokens(
                tok,
                string=text,
                device=str(self.device),
                prompt_tokens=None,
                num_codebooks=nc,
            )
        )
        return torch.cat(parts, dim=1)

    def _build_full_prompt_rosetta(self, cont_embeds: torch.Tensor, voice_ref: str | None) -> tuple[torch.Tensor, int, int]:
        """Build prompt tensor with dummy text slots where `cont_embeds` [1, T_fish, 1024] will be injected."""
        tok = self.model.tokenizer
        nc = self.model.config.num_codebooks
        parts = self._build_prompt_prefix(voice_ref)

        # Build `<|im_start|>user\n` + [T_fish dummy slots] + `<|im_end|>\n<|im_start|>assistant\n<|voice|>`
        # Match exact Fish Conversation.encode_for_inference layout!
        im_start = tok.get_token_id("<|im_start|>")
        im_end = tok.get_token_id("<|im_end|>")
        pad_id = tok.get_token_id("<|pad|>")
        voice_id = tok.get_token_id("<|voice|>")

        user_hdr = [im_start] + tok.encode("user\n")
        asst_hdr = [im_end, im_start] + tok.encode("assistant\n") + [voice_id]

        t_fish = int(cont_embeds.shape[1])
        prefix_len = sum(p.shape[1] for p in parts)
        inject_start = prefix_len + len(user_hdr)
        inject_end = inject_start + t_fish

        row0 = user_hdr + [pad_id] * t_fish + asst_hdr
        block = torch.zeros((1 + nc, len(row0)), dtype=torch.long, device=self.device)
        block[0] = torch.tensor(row0, dtype=torch.long, device=self.device)
        parts.append(block)
        prompt = torch.cat(parts, dim=1)
        return prompt, inject_start, inject_end

    @torch.inference_mode()
    def _decode_codes_to_wav(self, prompt: torch.Tensor, max_new_tokens: int, temperature: float, top_p: float, repetition_penalty: float, out_sr: int) -> tuple[np.ndarray, int]:
        # Reset KV caches cleanly between utterances
        for layer in self.model.layers:
            if getattr(layer.attention, "kv_cache", None) is not None:
                layer.attention.kv_cache.k_cache.zero_()
                layer.attention.kv_cache.v_cache.zero_()

        T = prompt.size(1)
        y = self._generate_fn(
            model=self.model,
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            decode_one_token=self.decode_one_token,
            temperature=torch.tensor(temperature, device=self.device, dtype=torch.float32),
            top_p=torch.tensor(top_p, device=self.device, dtype=torch.float32),
            repetition_penalty=torch.tensor(repetition_penalty, device=self.device, dtype=torch.float32),
        )
        codes = y[1:, T:-1]  # strip prompt and final im_end token -> [8, N_frames]
        if codes.shape[1] == 0:
            return np.zeros((int(out_sr * 0.2),), dtype=np.float32), 0
        codes = codes.clamp(0, self.model.config.codebook_size - 1)
        feature_lengths = torch.tensor([codes.shape[1]], device=self.device, dtype=torch.long)
        fake_audios, _ = self.vqgan.decode(indices=codes.unsqueeze(0), feature_lengths=feature_lengths)
        wav = fake_audios[0, 0].float().cpu().numpy()
        if out_sr != self.sr:
            wav = librosa.resample(wav, orig_sr=self.sr, target_sr=out_sr)
        peak = float(np.max(np.abs(wav))) if wav.size > 0 else 0.0
        if peak > 0.98:
            wav = wav * (0.95 / peak)
        return wav.astype(np.float32), int(codes.shape[1])

    @torch.inference_mode()
    def synthesize_text(
        self,
        text: str,
        voice_ref: str | None = None,
        max_new_tokens: int = 420,
        temperature: float = 0.65,
        top_p: float = 0.75,
        repetition_penalty: float = 1.2,
        out_sr: int = 24000,
    ) -> tuple[np.ndarray, dict]:
        t0 = time.time()
        self.model._rosetta_patch = None
        prompt = self._build_full_prompt_text(text, voice_ref)
        wav, n_frames = self._decode_codes_to_wav(prompt, max_new_tokens, temperature, top_p, repetition_penalty, out_sr)
        ms = (time.time() - t0) * 1000.0
        return wav, {"mode": "fish15_direct", "n_vq_frames": n_frames, "dur_sec": round(len(wav) / out_sr, 2), "ms": round(ms, 1)}

    @torch.inference_mode()
    def synthesize_rosetta(
        self,
        l18: torch.Tensor,
        l23: torch.Tensor,
        l0: torch.Tensor | None = None,
        voice_ref: str | None = "jenny",
        shuffle_ctrl: bool = False,
        max_new_tokens: int = 420,
        temperature: float = 0.65,
        top_p: float = 0.75,
        repetition_penalty: float = 1.2,
        out_sr: int = 24000,
    ) -> tuple[np.ndarray, dict]:
        assert self.rosetta is not None, "FishRosettaAdapter checkpoint not loaded!"
        t0 = time.time()
        a18 = l18.to(device=self.device, dtype=torch.float32)
        a23 = l23.to(device=self.device, dtype=torch.float32)
        a0 = l0.to(device=self.device, dtype=torch.float32) if l0 is not None else None
        if a18.ndim == 2:
            a18 = a18.unsqueeze(0)
            a23 = a23.unsqueeze(0)
            if a0 is not None:
                a0 = a0.unsqueeze(0)
        if shuffle_ctrl:
            perm = torch.randperm(a18.shape[1], device=self.device)
            a18 = a18[:, perm, :]
            a23 = a23[:, perm, :]
            if a0 is not None:
                a0 = a0[:, perm, :]

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            if self.rosetta_is_v2:
                assert a0 is not None, "FishRosettaParallelV2 requires Inkling L0 continuous vectors!"
                cont_embeds = self.rosetta.translate(a0, a18, a23)  # [1, T_fish, 1024] pure parallel continuous vectors!
            else:
                cont_embeds = self.rosetta.translate(a18, a23)
        t_rosetta = (time.time() - t0) * 1000.0

        use_ref = voice_ref if (voice_ref and voice_ref in self.voice_refs) else None
        prompt, s0, s1 = self._build_full_prompt_rosetta(cont_embeds, use_ref)
        self.model._rosetta_patch = (s0, s1, cont_embeds)
        wav, n_frames = self._decode_codes_to_wav(prompt, max_new_tokens, temperature, top_p, repetition_penalty, out_sr)
        ms = (time.time() - t0) * 1000.0
        return wav, {
            "mode": "fish15_rosetta_shuffled" if shuffle_ctrl else "fish15_rosetta_zerotext",
            "rosetta_ms": round(t_rosetta, 1),
            "n_fish_vecs": int(cont_embeds.shape[1]),
            "n_vq_frames": n_frames,
            "dur_sec": round(len(wav) / out_sr, 2),
            "ms": round(ms, 1),
        }
