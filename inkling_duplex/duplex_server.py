"""GPU 2 Sensory Hub + True 64 ms WebSocket Streaming Full-Duplex Server (FastAPI on port 8780).

Holds modular sensory ports hot in ~4.1 GB VRAM on GPU 2:
  - Input Ears (L0+L5 Bus): Frozen Whisper-large-v3-turbo + WavLM-large + Phase 3b Tone-Aware LocalCausalL5Transducer125Hz
  - Default Voice Port (Phase 4): CausalARMelPatchTalker (`best_ex04_voice.pt`, 155M, Expresso ex04 single expressive
    conversational voice, 18 styles, phase-free 64 ms Log-Mel patches + Vocos-24kHz, KV-cached 32 ms TTFA streaming!)
  - Secondary Voice Port: 3a-AR VibeVoice (`best_ar_vibevoice_talker.pt`) for live A/B comparison
Supports true WebSocket streaming (`/ws/duplex`) with overlapping 256 ms PCM16 chunks and <20 ms barge-in abort (`YIELD`).
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import aiohttp
import librosa
import numpy as np
import soundfile as sf
import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from transformers import (
    AutoFeatureExtractor,
    AutoModel,
    AutoModelForSpeechSeq2Seq,
    AutoProcessor,
    VibeVoiceAcousticTokenizerModel,
)

from .caramel_engine import Caramel2DualEngine
from .fish15_engine import Fish15Engine
from .phase1_extract_audio import SR, WAVLM_ID, WHISPER_ID
from .phase2c_prep_vibevoice import VV_ID
from .phase3a_ar_train import CausalARVibeVoiceTalker
from .phase3b_extract_audio import downsample_4x
from .phase3b_train_ears import LocalCausalL5Transducer125Hz
from .phase4_prep_data import MEL_HOP, PATCH_FRAMES
from .phase4_train_ar_mel import CausalARMelPatchTalker, PATCH_DIM, REF_PATCHES
from .phase4b_train_ar_mel import CausalARMelPatchTalkerV2
from .vocos_24k import Vocos24k

BRAIN_URL = os.environ.get("BRAIN_URL", "http://127.0.0.1:8781")
ROOT = Path(__file__).resolve().parent.parent
UI_HTML = Path(__file__).resolve().parent / "duplex_ui.html"
LIVE_LOG_DIR = ROOT / "data" / "live_logs"
LIVE_MIC_DIR = LIVE_LOG_DIR / "mic_wavs"
LIVE_LOG_FILE = LIVE_LOG_DIR / "turns.jsonl"
MAX_SAVED_MIC_WAVS = 40
SAMPLES_PER_PATCH = PATCH_FRAMES * MEL_HOP  # 6 * 256 = 1536 samples @ 24 kHz = 64 ms
_log_lock = threading.Lock()


def append_live_log(record: dict) -> None:
    LIVE_LOG_DIR.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, ensure_ascii=False)
    with _log_lock:
        with LIVE_LOG_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


def save_diag_mic_wav(turn_id: str, raw_wav: bytes) -> str:
    LIVE_MIC_DIR.mkdir(parents=True, exist_ok=True)
    out_p = LIVE_MIC_DIR / f"{turn_id}.wav"
    out_p.write_bytes(raw_wav)
    wavs = sorted(LIVE_MIC_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime)
    if len(wavs) > MAX_SAVED_MIC_WAVS:
        for old in wavs[: len(wavs) - MAX_SAVED_MIC_WAVS]:
            try:
                old.unlink()
            except Exception:
                pass
    return f"mic_wavs/{turn_id}.wav"


def read_live_logs(limit: int = 50) -> list[dict]:
    if not LIVE_LOG_FILE.exists():
        return []
    with _log_lock:
        lines = LIVE_LOG_FILE.read_text(encoding="utf-8").splitlines()
    out: list[dict] = []
    for ln in lines[-max(1, min(500, limit)) :]:
        try:
            out.append(json.loads(ln))
        except Exception:
            continue
    return out


def wav_bytes_to_16k(raw: bytes) -> tuple[np.ndarray, float]:
    buf = io.BytesIO(raw)
    audio, sr = sf.read(buf, dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != SR:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SR)
    raw_peak = float(np.max(np.abs(audio))) if audio.size > 0 else 0.0
    if raw_peak > 1e-4:
        audio = audio * min(1.0, 0.90 / raw_peak)
    return audio.astype(np.float32), raw_peak


def speech_gate_metrics(wav16: np.ndarray, raw_peak: float) -> tuple[bool, dict]:
    """Fast 1ms speech-band + sustained-energy gate to reject clicks, AC hum, and room noise."""
    dur = round(len(wav16) / float(SR), 2)
    if raw_peak < 0.018 or len(wav16) < int(0.25 * SR):
        return False, {"raw_peak": round(raw_peak, 4), "audio_sec": dur, "speech_frames": 0, "snr_ratio": 0.0}
    win = 480  # 30ms @ 16kHz
    hop = 240  # 15ms
    n_frames = 1 + (len(wav16) - win) // hop
    if n_frames < 8:
        return False, {"raw_peak": round(raw_peak, 4), "audio_sec": dur, "speech_frames": 0, "snr_ratio": 0.0}
    freqs = np.fft.rfftfreq(win, d=1.0 / SR)
    speech_band = (freqs >= 220.0) & (freqs <= 3800.0)
    rms_list = []
    speech_frames = 0
    for i in range(n_frames):
        seg = wav16[i * hop : i * hop + win]
        r = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        rms_list.append(r)
        if r >= 0.035:
            spec = np.abs(np.fft.rfft(seg * np.hanning(win))) ** 2
            tot = float(np.sum(spec) + 1e-12)
            ratio = float(np.sum(spec[speech_band]) / tot)
            if ratio >= 0.42:
                speech_frames += 1
    # Require >= 165ms (11 frames) of speech-band energy AND clear contrast over quiet floor
    floor = float(np.percentile(rms_list, 15)) + 1e-5
    top = float(np.percentile(rms_list, 90))
    snr = top / floor
    ok = speech_frames >= 11 and snr >= 1.8
    return ok, {"raw_peak": round(raw_peak, 4), "audio_sec": dur, "speech_frames": speech_frames, "snr_ratio": round(snr, 2)}


def b64_to_f16(b64_str: str, shape: list[int]) -> torch.Tensor:
    arr = np.frombuffer(base64.b64decode(b64_str), dtype=np.float16).reshape(tuple(shape)).copy()
    return torch.from_numpy(arr)


def f16_to_b64(t: torch.Tensor) -> tuple[str, list[int]]:
    arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
    return base64.b64encode(arr.tobytes()).decode("ascii"), list(arr.shape)


def float_to_pcm16_bytes(wav: np.ndarray) -> bytes:
    x = wav.astype(np.float32)
    # Soft-limit hot Vocos transients so int16 never hard-clips into audible pops
    soft = 0.88 * np.tanh(x / 0.88)
    return (np.clip(soft, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


class SensoryHub:
    def __init__(self) -> None:
        t0 = time.time()
        self.device = torch.device("cuda")
        self.gpu_lock = threading.Lock()
        print(f"Loading Phase 4 Modular Sensory Ports on {self.device}...", flush=True)

        # 1. Input Ears: Whisper-turbo encoder (shared with async diagnostic-only shadow decoder) + WavLM-large + Phase 3b Ears
        self.w_proc = AutoProcessor.from_pretrained(WHISPER_ID)
        self.w_fe = self.w_proc.feature_extractor
        self.w_diag_model = AutoModelForSpeechSeq2Seq.from_pretrained(WHISPER_ID, dtype=torch.bfloat16).to(self.device).eval()
        self.w_enc = self.w_diag_model.model.encoder
        self.wl_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
        self.wl_mod = AutoModel.from_pretrained(WAVLM_ID, dtype=torch.bfloat16).to(self.device).eval()

        p3cp_ears_p = ROOT / "data" / "phase3c_plus" / "ckpts" / "best_ears_3c_plus.pt"
        p3c_ears_p = ROOT / "data" / "phase3c" / "ckpts" / "best_ears_3c.pt"
        p3b_ears_p = ROOT / "data" / "phase3b" / "ckpts" / "best_ears_3b.pt"
        if p3cp_ears_p.exists():
            ears_path, ears_ver = p3cp_ears_p, "phase3c_plus"
        elif p3c_ears_p.exists():
            ears_path, ears_ver = p3c_ears_p, "phase3c"
        else:
            ears_path, ears_ver = p3b_ears_p, "phase3b"
        ears_ckpt = torch.load(str(ears_path), map_location="cpu", weights_only=False)
        self.ears = LocalCausalL5Transducer125Hz(
            mu_l0=ears_ckpt["mu_l0"],
            mu_l5=ears_ckpt["mu_l5"],
            std_l0=ears_ckpt["std_l0"],
            std_l5=ears_ckpt["std_l5"],
            **ears_ckpt["cfg"],
        ).to(self.device).eval()
        self.ears.load_state_dict(ears_ckpt["model"])
        self.ears_sil_l0 = ears_ckpt["sil_l0"].to(torch.float16).cpu()
        self.ears_sil_l5 = ears_ckpt["sil_l5"].to(torch.float16).cpu()
        self.ears_meta = {
            "version": ears_ver,
            "epoch": ears_ckpt["epoch"],
            "val_l5_ccos": round(float(ears_ckpt["val_l5_ccos"]), 4),
            "val_lex_acc": round(100.0 * float(ears_ckpt["val_lex_acc"]), 1),
        }
        print(f"Loaded Ears ({self.ears_meta['version']}): {self.ears_meta}", flush=True)

        # 2. Inkling frozen L0 embedding table
        self.emb_table = torch.load(str(ROOT / "data" / "phase2b" / "inkling_embed_tokens.pt"), map_location="cpu", weights_only=False)

        # 3. Primary Voice Ports (Phase 4b Speaker-Locked 174h Wide-Vocab + Vocos-24kHz) — all gracefully optional!
        p4b_ex04_p = ROOT / "data" / "phase4b" / "ckpts" / "best_p4b_ex04.pt"
        p4b_jen_p = ROOT / "data" / "phase4b" / "ckpts" / "best_p4b_jenny.pt"
        p4_fb_p = ROOT / "data" / "phase4" / "ckpts" / "best_ex04_voice.pt"
        has_any_p4 = p4b_ex04_p.exists() or p4b_jen_p.exists() or p4_fb_p.exists()
        self.vocos = Vocos24k.from_pretrained().to(self.device).eval() if has_any_p4 else None

        self.mu_mel4: torch.Tensor | None = None
        self.std_mel4: torch.Tensor | None = None
        self.ex04_style_refs: dict[str, torch.Tensor] = {}
        self.p4_talker: CausalARMelPatchTalkerV2 | CausalARMelPatchTalker | None = None
        self.p4_is_v2 = False
        self.ex04_locked_ref: torch.Tensor | None = None

        if p4b_ex04_p.exists():
            ck = torch.load(str(p4b_ex04_p), map_location="cpu", weights_only=False)
            self.mu_mel4 = ck["mu_mel"].to(self.device)
            self.std_mel4 = ck["std_mel"].to(self.device)
            self.ex04_style_refs = ck["ex04_style_refs"]
            self.p4_talker = CausalARMelPatchTalkerV2().to(self.device).eval()
            self.p4_talker.load_state_dict(ck["state_dict"])
            self.p4_is_v2 = True
        elif p4_fb_p.exists():
            ck = torch.load(str(p4_fb_p), map_location="cpu", weights_only=False)
            self.mu_mel4 = ck["mu_mel"].to(self.device)
            self.std_mel4 = ck["std_mel"].to(self.device)
            self.ex04_style_refs = ck["ex04_style_refs"]
            self.p4_talker = CausalARMelPatchTalker().to(self.device).eval()
            self.p4_talker.load_state_dict(ck["state_dict"])
            self.p4_is_v2 = False

        self.jenny_talker: CausalARMelPatchTalkerV2 | None = None
        self.jenny_ref: torch.Tensor | None = None
        if p4b_jen_p.exists():
            ck_j = torch.load(str(p4b_jen_p), map_location="cpu", weights_only=False)
            if self.mu_mel4 is None and "mu_mel" in ck_j:
                self.mu_mel4 = ck_j["mu_mel"].to(self.device)
                self.std_mel4 = ck_j["std_mel"].to(self.device)
            self.jenny_talker = CausalARMelPatchTalkerV2().to(self.device).eval()
            self.jenny_talker.load_state_dict(ck_j["state_dict"])
            raw_j = ck_j["spk_refs"]["jenny"].float().to(self.device)
            self.jenny_ref = ((raw_j - self.mu_mel4) / self.std_mel4).view(REF_PATCHES, PATCH_DIM)

        # Stage 1 174h Multi-Speaker Model -> Real Spontaneous Emilia-Yodas Podcast Hosts (Optional)
        self.stage1_talker: CausalARMelPatchTalkerV2 | None = None
        self.podcast_refs: dict[str, torch.Tensor] = {}
        p4b_s1_p = ROOT / "data" / "phase4b" / "ckpts" / "best_p4b_stage1.pt"
        if p4b_s1_p.exists() and self.mu_mel4 is not None:
            ck_s1 = torch.load(str(p4b_s1_p), map_location="cpu", weights_only=False)
            self.stage1_talker = CausalARMelPatchTalkerV2().to(self.device).eval()
            self.stage1_talker.load_state_dict(ck_s1["state_dict"])
            s1_refs = ck_s1.get("spk_refs", {})
            pod_map = {
                "p4b_dailytalk_f": "dailytalk_s1",
                "p4b_expresso_m": "expresso_ex03",
                "p4b_pod_female": "em_EN_yF6zkq0NPvE_SPEAKER_00",
                "p4b_pod_male": "em_EN_uFdl7Y5bF4I_SPEAKER_00",
                "p4b_pod_banter": "em_EN_AhsY0IwHCu0_SPEAKER_07",
            }
            for pid, spk_key in pod_map.items():
                if spk_key in s1_refs:
                    raw_p = s1_refs[spk_key].float().to(self.device)
                    self.podcast_refs[pid] = ((raw_p - self.mu_mel4) / self.std_mel4).view(REF_PATCHES, PATCH_DIM)

        if self.ex04_style_refs and self.mu_mel4 is not None:
            raw_ex04 = self.ex04_style_refs.get("default")
            if raw_ex04 is None:
                raw_ex04 = next(iter(self.ex04_style_refs.values()))
            self.ex04_locked_ref = ((raw_ex04.float().to(self.device) - self.mu_mel4) / self.std_mel4).view(REF_PATCHES, PATCH_DIM)

        # 4. Secondary Voice Port: Phase 3a-AR VibeVoice (Optional A/B comparison)
        self.ar_vv_talker: CausalARVibeVoiceTalker | None = None
        self.vv_dec = None
        self.mu_vv = None
        self.std_vv = None
        self.spk_refs_vv: dict[str, torch.Tensor] = {}
        vv_ckpt_p = ROOT / "data" / "phase3a" / "ckpts" / "best_ar_vibevoice_talker.pt"
        if vv_ckpt_p.exists():
            ar_ckpt = torch.load(str(vv_ckpt_p), map_location="cpu", weights_only=False)
            self.mu_vv = ar_ckpt["mu_vv"].to(self.device)
            self.std_vv = ar_ckpt["std_vv"].to(self.device)
            self.spk_refs_vv = ar_ckpt["spk_ref_clips"]
            self.ar_vv_talker = CausalARVibeVoiceTalker().to(self.device).eval()
            self.ar_vv_talker.load_state_dict(ar_ckpt["state_dict"])
            self.vv_dec = VibeVoiceAcousticTokenizerModel.from_pretrained(VV_ID).to(self.device).eval()

        # 5. Fish Speech 1.5 Dual-Mode Port (Direct 5.5% WER TTS + Zero-Text Rosetta Stone Adapter!)
        self.fish15: Fish15Engine | None = None
        fish_dir = ROOT / "data" / "fish15"
        if (fish_dir / "model.pth").exists():
            try:
                rosetta_v2 = fish_dir / "rosetta_ckpts" / "best_fish_rosetta_v2.pt"
                rosetta_v1 = fish_dir / "rosetta_ckpts" / "best_fish_rosetta.pt"
                rosetta_p = rosetta_v2 if rosetta_v2.exists() else (rosetta_v1 if rosetta_v1.exists() else None)
                self.fish15 = Fish15Engine(fish_dir, rosetta_ckpt=rosetta_p, device=str(self.device))
            except Exception as e:
                print(f"[WARN] Could not load Fish15Engine: {e}", flush=True)

        # 6. Caramel-2 Dual-Mode Streaming Port (53 ms TTFA, 48 kHz -> 24 kHz, Direct + Zero-Text Rosetta v2!)
        self.caramel2: Caramel2DualEngine | None = None
        c_dir = ROOT / "data" / "caramel2"
        if (c_dir / "model.safetensors").exists():
            try:
                c_ros_v4 = c_dir / "rosetta_ckpts" / "best_caramel_rosetta_v4.pt"
                c_ros_v2 = c_dir / "rosetta_ckpts" / "best_caramel_rosetta_v2.pt"
                c_ros = c_ros_v4 if c_ros_v4.exists() else (c_ros_v2 if c_ros_v2.exists() else None)
                self.caramel2 = Caramel2DualEngine(
                    c_dir, rosetta_ckpt=c_ros, device=str(self.device), graphs=True
                )
            except Exception as e:
                print(f"[WARN] Could not load Caramel2DualEngine: {e}", flush=True)

        self.sample_clips = self._discover_samples()
        vram_gb = torch.cuda.memory_allocated(self.device) / (1024**3)
        print(
            f"SensoryHub v2 READY in {time.time()-t0:.1f}s | GPU 2 VRAM: {vram_gb:.2f} GB | "
            f"ex04 styles={len(self.ex04_style_refs)} | presets={len(self.sample_clips)}",
            flush=True,
        )

    def _discover_samples(self) -> list[dict]:
        items: list[dict] = []
        qa_man = ROOT / "data" / "phase0_mac" / "qa_manifest.json"
        if qa_man.exists():
            rows = json.loads(qa_man.read_text())
            for idx in (0, 1, 2, 11, 22, 30, 40):
                if idx < len(rows):
                    r = rows[idx]
                    wp = ROOT / "data" / "phase0_mac" / r["wav"]
                    if wp.exists():
                        items.append({"id": f"qa_{r['id']}", "group": "Spoken QA (Unseen)", "label": r["text"], "path": str(wp), "style": "auto"})
        p3b_man = ROOT / "data" / "phase3b" / "manifest_3b.json"
        tone_dir = ROOT / "data" / "phase3b" / "tone_eval_wavs"
        if p3b_man.exists() and tone_dir.exists():
            seen: set[str] = set()
            for r in json.loads(p3b_man.read_text()):
                if r.get("split") != "tone_eval":
                    continue
                st = r.get("style", "")
                if st in seen or st == "default":
                    continue
                wp = tone_dir / f"{r['id']}.wav"
                if wp.exists():
                    seen.add(st)
                    items.append({"id": r["id"], "group": f"Expresso ({st})", "label": f"[{st}] {r['raw_text']}", "path": str(wp), "style": st})
        return items

    def _get_ex04_ref(self, style: str) -> torch.Tensor:
        raw = self.ex04_style_refs.get(style)
        if raw is None:
            raw = self.ex04_style_refs.get("default")
        if raw is None:
            raw = next(iter(self.ex04_style_refs.values()))
        mn = (raw.float().to(self.device) - self.mu_mel4) / self.std_mel4
        return mn.view(REF_PATCHES, PATCH_DIM)

    @torch.inference_mode()
    def encode_ears(self, wav16: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, float, dict]:
        with self.gpu_lock:
            t0 = time.perf_counter()
            dur = max(0.25, len(wav16) / float(SR))
            if dur > 14.0:
                wav16 = wav16[-int(14.0 * SR) :]
                dur = 14.0
            n50 = max(4, int(round(dur * 50.0)))

            w_inp = self.w_fe(wav16, sampling_rate=SR, return_tensors="pt").input_features.to(device=self.device, dtype=torch.bfloat16)
            wh_50 = self.w_enc(w_inp).last_hidden_state[0, :n50]
            wh_125 = downsample_4x(wh_50)

            wl_inp = self.wl_fe(wav16, sampling_rate=SR, return_tensors="pt").input_values.to(device=self.device, dtype=torch.bfloat16)
            wl_hs = self.wl_mod(wl_inp, output_hidden_states=True).hidden_states
            wl_50 = torch.stack(wl_hs[11:19], dim=0).mean(dim=0)[0]
            wl_125 = downsample_4x(wl_50)

            t125 = min(wh_125.shape[0], wl_125.shape[0])
            if t125 % 2 == 1 and t125 > 1:
                t125 -= 1
            w125 = wh_125[:t125].unsqueeze(0)
            v125 = wl_125[:t125].unsqueeze(0)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5, _, _ = self.ears(w125, v125)
            l0 = h0[0].to(torch.float16).cpu()
            l5 = h5[0].to(torch.float16).cpu()
            ms = (time.perf_counter() - t0) * 1000.0
            stats = {
                "audio_sec": round(dur, 2),
                "n_l5_slots": int(l5.shape[0]),
                "l5_norm": round(float(l5.float().norm(dim=-1).mean().item()), 1),
            }
            return l0, l5, ms, stats

    @torch.inference_mode()
    def diag_transcribe(self, wav16: np.ndarray) -> str:
        """DIAGNOSTIC-ONLY shadow ASR: runs async post-turn for logging. NEVER enters Inkling's latent bus."""
        with self.gpu_lock:
            inp = self.w_fe(wav16, sampling_rate=SR, return_tensors="pt").input_features.to(device=self.device, dtype=torch.bfloat16)
            try:
                gen = self.w_diag_model.generate(
                    inp,
                    max_new_tokens=96,
                    do_sample=False,
                    language="en",
                    task="transcribe",
                )
            except Exception:
                gen = self.w_diag_model.generate(inp, max_new_tokens=96, do_sample=False)
            return self.w_proc.batch_decode(gen, skip_special_tokens=True)[0].strip()

    @torch.inference_mode()
    def stream_voice_chunks(
        self,
        token_ids: list[int],
        l18: torch.Tensor,
        l23: torch.Tensor,
        voice_port: str,
        tone_style: str,
        cfg_scale: float,
        steps: int,
        abort_evt: threading.Event,
        loop: asyncio.AbstractEventLoop,
        out_q: asyncio.Queue,
        reply_text: str = "",
        manifold_proj: bool = True,
    ) -> None:
        """Runs in worker thread: yields click-free 24 kHz PCM16 chunks onto out_q and aborts in <15ms on barge-in!"""
        t0 = time.perf_counter()
        ttfa_ms = 0.0
        total_samples = 0
        aborted = False
        try:
            with self.gpu_lock:
                tids = torch.tensor(token_ids, dtype=torch.long)
                l0 = self.emb_table[tids].to(device=self.device, dtype=torch.float32)
                l18_g = l18.to(device=self.device, dtype=torch.float32)
                l23_g = l23.to(device=self.device, dtype=torch.float32)

                if voice_port.startswith("caramel2_") and self.caramel2 is not None:
                    c_voice = "caramel-2-male" if "_male_" in voice_port else "caramel-2-female"
                    is_ros = voice_port.endswith("_rosetta") and self.caramel2.rosetta is not None
                    c_steps = max(7, min(16, steps))
                    gen = (
                        self.caramel2.stream_rosetta(
                            l0, l18_g, l23_g, voice=c_voice, tone_style=tone_style, steps=c_steps, manifold_proj=manifold_proj, out_sr=24000
                        )
                        if is_ros
                        else self.caramel2.stream_text(reply_text, voice=c_voice, tone_style=tone_style, steps=c_steps, out_sr=24000)
                    )
                    for ch24 in gen:
                        if abort_evt.is_set():
                            aborted = True
                            break
                        if ttfa_ms == 0.0:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        total_samples += len(ch24)
                        loop.call_soon_threadsafe(out_q.put_nowait, ("audio", float_to_pcm16_bytes(ch24)))
                elif voice_port in ("fish15_direct", "fish15_rosetta") and self.fish15 is not None:
                    use_ref = "jenny" if "jenny" in self.fish15.voice_refs else None
                    if voice_port == "fish15_rosetta" and self.fish15.rosetta is not None:
                        wav24, _ = self.fish15.synthesize_rosetta(l18_g, l23_g, l0=l0, voice_ref=use_ref, out_sr=24000)
                    else:
                        wav24, _ = self.fish15.synthesize_text(reply_text, voice_ref=use_ref, out_sr=24000)
                    if not abort_evt.is_set():
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        total_samples = len(wav24)
                        # Stream in 256 ms chunks so barge-in can still abort playback cleanly
                        step_n = 6144
                        for off in range(0, len(wav24), step_n):
                            if abort_evt.is_set():
                                aborted = True
                                break
                            loop.call_soon_threadsafe(out_q.put_nowait, ("audio", float_to_pcm16_bytes(wav24[off : off + step_n])))
                    else:
                        aborted = True
                elif voice_port == "ar_vibevoice":
                    pref = self.spk_refs_vv["expresso_ex04"] if "expresso_ex04" in self.spk_refs_vv else next(iter(self.spk_refs_vv.values()))
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        x_hat, _ = self.ar_vv_talker.synthesize(
                            l0, l18_g, l23_g, pref.to(device=self.device, dtype=torch.float32),
                            steps=max(6, min(24, steps)), cfg_scale=cfg_scale, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
                        )
                    if not abort_evt.is_set():
                        z_vv = (x_hat * self.std_vv + self.mu_vv).to(device=self.device, dtype=torch.bfloat16).unsqueeze(0)
                        wav24 = self.vv_dec.decode(z_vv).audio[0, 0].float().cpu().numpy()
                        ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        total_samples = len(wav24)
                        loop.call_soon_threadsafe(out_q.put_nowait, ("audio", float_to_pcm16_bytes(wav24)))
                    else:
                        aborted = True
                else:
                    # Phase 4b Speaker-Locked 64ms Mel-Patch streaming (Expresso ex04 OR Jenny) with
                    # true interior Vocos-24kHz decode (256ms left ctx + 128ms right lookahead)
                    # and time-aligned 21.3ms Hann Overlap-Add (zero right-edge artifacts or seams!).
                    if voice_port == "p4b_jenny" and self.jenny_talker is not None and self.jenny_ref is not None:
                        active_talker = self.jenny_talker
                        pref = self.jenny_ref
                    elif voice_port in self.podcast_refs and self.stage1_talker is not None:
                        active_talker = self.stage1_talker
                        pref = self.podcast_refs[voice_port]
                    else:
                        active_talker = self.p4_talker
                        pref = self.ex04_locked_ref
                    FIRST_CHUNK_PATCHES = 3  # 192 ms first chunk -> ~165ms TTFA!
                    CHUNK_PATCHES = 6        # 6 * 64 ms = 384 ms emitted per steady chunk
                    LEFT_CTX = 4             # 256 ms left context for Vocos ConvNeXt
                    RIGHT_LA = 2             # 128 ms right lookahead so Vocos decodes clean interior
                    OLA_N = 512              # 21.3 ms true time-aligned Hann crossfade
                    hann_up = (0.5 * (1.0 - np.cos(np.pi * np.linspace(0.0, 1.0, OLA_N, dtype=np.float32)))).astype(np.float32)

                    all_patches: list[torch.Tensor] = []
                    emitted_upto = 0
                    prev_ola_tail: np.ndarray | None = None

                    def emit_span(emit_start: int, emit_end: int, is_final: bool) -> None:
                        nonlocal ttfa_ms, total_samples, prev_ola_tail
                        if emit_end <= emit_start:
                            return
                        win_start = max(0, emit_start - LEFT_CTX)
                        win_end = len(all_patches) if is_final else min(len(all_patches), emit_end + RIGHT_LA)
                        mel_n = torch.cat(all_patches[win_start:win_end], dim=0)
                        mel = (mel_n * self.std_mel4 + self.mu_mel4).transpose(0, 1).unsqueeze(0)
                        wav_full = self.vocos.decode_mel(mel)[0].float().cpu().numpy()

                        n_left = emit_start - win_start
                        n_emit = emit_end - emit_start
                        s0 = n_left * SAMPLES_PER_PATCH
                        s1 = min(len(wav_full), s0 + n_emit * SAMPLES_PER_PATCH)
                        wav_new = wav_full[s0:s1].copy()

                        if prev_ola_tail is not None and len(wav_new) >= OLA_N:
                            wav_new[:OLA_N] = (1.0 - hann_up) * prev_ola_tail + hann_up * wav_new[:OLA_N]

                        if not is_final and s1 + OLA_N <= len(wav_full):
                            prev_ola_tail = wav_full[s1 : s1 + OLA_N].copy()
                        else:
                            prev_ola_tail = None

                        if ttfa_ms == 0.0:
                            ttfa_ms = (time.perf_counter() - t0) * 1000.0
                        total_samples += len(wav_new)
                        loop.call_soon_threadsafe(out_q.put_nowait, ("audio", float_to_pcm16_bytes(wav_new)))

                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        for p in active_talker.synthesize_stream(
                            l0, l18_g, l23_g, pref,
                            steps=max(8, min(28, steps)), cfg_scale=cfg_scale, cfg_rescale_phi=0.7, sway=-0.5, seed=0,
                        ):
                            if abort_evt.is_set():
                                aborted = True
                                break
                            all_patches.append(p)
                            need_c = FIRST_CHUNK_PATCHES if emitted_upto == 0 else CHUNK_PATCHES
                            if len(all_patches) - emitted_upto >= need_c + RIGHT_LA:
                                emit_end = emitted_upto + need_c
                                emit_span(emitted_upto, emit_end, is_final=False)
                                emitted_upto = emit_end

                    if not aborted and emitted_upto < len(all_patches):
                        emit_span(emitted_upto, len(all_patches), is_final=True)

        except Exception as e:
            loop.call_soon_threadsafe(out_q.put_nowait, ("error", str(e)))
            return
        voice_ms = (time.perf_counter() - t0) * 1000.0
        loop.call_soon_threadsafe(
            out_q.put_nowait,
            ("done", {"aborted": aborted, "ttfa_ms": round(ttfa_ms, 1), "voice_ms": round(voice_ms, 1), "out_audio_sec": round(total_samples / 24000.0, 2)}),
        )


app = FastAPI(title="Inkling-Duplex v2 Streaming Call")
hub: SensoryHub | None = None
chat_history: list[str] = []


@app.on_event("startup")
async def _startup() -> None:
    global hub
    hub = SensoryHub()


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    return HTMLResponse(UI_HTML.read_text(encoding="utf-8"))


@app.get("/api/status")
async def api_status() -> JSONResponse:
    brain_ok = False
    brain_model = "unreachable"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2)) as sess:
            async with sess.get(f"{BRAIN_URL}/health") as r:
                if r.status == 200:
                    d = await r.json()
                    brain_ok = bool(d.get("ok"))
                    brain_model = str(d.get("model", ""))
    except Exception:
        pass
    assert hub is not None
    return JSONResponse(
        {
            "ok": brain_ok,
            "brain_model": brain_model,
            "ears_meta": hub.ears_meta,
            "voice_ports": (
                ([{"id": "caramel2_female_rosetta", "label": "Caramel-2 Female Rosetta Stone (ZERO-TEXT 53ms TTFA, 48kHz!)", "default_cfg": 2.4, "default_steps": 12}] if (hub.caramel2 is not None and hub.caramel2.rosetta is not None) else [])
                + ([{"id": "caramel2_male_rosetta", "label": "Caramel-2 Male Rosetta Stone (ZERO-TEXT 53ms TTFA, 48kHz!)", "default_cfg": 2.4, "default_steps": 12}] if (hub.caramel2 is not None and hub.caramel2.rosetta is not None) else [])
                + ([{"id": "caramel2_female_direct", "label": "Caramel-2 Female Direct (53ms TTFA Streaming, 48kHz)", "default_cfg": 2.4, "default_steps": 12}] if hub.caramel2 is not None else [])
                + ([{"id": "caramel2_male_direct", "label": "Caramel-2 Male Direct (53ms TTFA Streaming, 48kHz)", "default_cfg": 2.4, "default_steps": 12}] if hub.caramel2 is not None else [])
                + ([{"id": "p4b_jenny", "label": "Phase 4b Jenny (Zero-Text Default - 3.9% norm WER, 177ms TTFA)", "default_cfg": 2.4, "default_steps": 12}] if hub.jenny_talker is not None else [])
                + ([{"id": "fish15_direct", "label": "Fish Speech 1.5 Direct (5.5% WER, 720k-hr Pretrained Voice)", "default_cfg": 2.4, "default_steps": 12}] if hub.fish15 is not None else [])
                + ([{"id": "fish15_rosetta", "label": "Fish Speech 1.5 Rosetta Stone (ZERO-TEXT L18/L23 -> Fish 1.5!)", "default_cfg": 2.4, "default_steps": 12}] if (hub.fish15 is not None and hub.fish15.rosetta is not None) else [])
                + ([{"id": "p4b_dailytalk_f", "label": "Phase 4b DailyTalk Female (HD 24kHz Casual Conversational)", "default_cfg": 2.3, "default_steps": 12}] if "p4b_dailytalk_f" in hub.podcast_refs else [])
                + ([{"id": "p4b_expresso_m", "label": "Phase 4b Expresso Male (HD 48kHz Studio Conversational)", "default_cfg": 2.3, "default_steps": 12}] if "p4b_expresso_m" in hub.podcast_refs else [])
                + [{"id": "p4b_ex04", "label": "Phase 4b Expresso ex04 (HD 48kHz Expressive Female)", "default_cfg": 2.4, "default_steps": 12}]
                + ([{"id": "p4b_pod_female", "label": "Phase 4b Podcast Female (Emilia-Yodas 7kHz Lo-Fi)", "default_cfg": 2.3, "default_steps": 12}] if "p4b_pod_female" in hub.podcast_refs else [])
                + ([{"id": "p4b_pod_male", "label": "Phase 4b Podcast Male - Chill (Emilia-Yodas 7kHz Lo-Fi)", "default_cfg": 2.3, "default_steps": 12}] if "p4b_pod_male" in hub.podcast_refs else [])
                + ([{"id": "p4b_pod_banter", "label": "Phase 4b Podcast Male - Banter (Spitballers 7kHz Lo-Fi)", "default_cfg": 2.3, "default_steps": 12}] if "p4b_pod_banter" in hub.podcast_refs else [])
                + [{"id": "ar_vibevoice", "label": "Phase 3a-AR VibeVoice (Compare)", "default_cfg": 2.0, "default_steps": 12}]
            ),
            "styles": ["auto", "normal", "happy", "excited", "thinking", "serious", "shout", "default", "sad", "laughing", "whisper", "confused", "calm", "emphasis"],
            "samples": [{k: s[k] for k in ("id", "group", "label", "style")} for s in hub.sample_clips],
            "history_len": len(chat_history),
        }
    )


@app.get("/api/transcripts")
async def api_transcripts(limit: int = 50) -> JSONResponse:
    rows = read_live_logs(limit=limit)
    return JSONResponse({"ok": True, "count": len(rows), "turns": rows})


@app.get("/api/transcripts/text", response_class=PlainTextResponse)
async def api_transcripts_text(limit: int = 50) -> PlainTextResponse:
    rows = read_live_logs(limit=limit)
    lines: list[str] = []
    for r in rows:
        ts = r.get("ts", "")
        if r.get("kind") == "noise_ignored":
            lines.append(f"[{ts}] NOISE_IGNORED ({r.get('reason')}) peak={r.get('raw_peak')} dur={r.get('audio_sec')}s frames={r.get('speech_frames')}")
            continue
        t = r.get("timings_ms", {})
        status = "YIELDED" if r.get("aborted") else f"{r.get('out_audio_sec', 0)}s"
        lines.append(f"[{ts}] ({r.get('voice_port')} | {r.get('audio_sec', 0)}s -> {r.get('n_l5_slots', 0)} L5 | E2E {t.get('first_audio_total', 0)}ms | {status})")
        if r.get("user_heard_diag"):
            lines.append(f"  YOU (diag): {r['user_heard_diag']}")
        lines.append(f"  INKLING:    {r.get('inkling_reply', '')}")
    return PlainTextResponse("\n".join(lines) + ("\n" if lines else ""))


@app.post("/api/clear")
async def api_clear() -> JSONResponse:
    chat_history.clear()
    return JSONResponse({"ok": True, "history_len": 0})


@app.websocket("/ws/duplex")
async def ws_duplex(ws: WebSocket) -> None:
    assert hub is not None
    await ws.accept()
    loop = asyncio.get_running_loop()
    cur_abort: threading.Event | None = None
    cur_task: asyncio.Task | None = None
    pending_voice_cfg: dict | None = None

    async def cancel_current() -> None:
        nonlocal cur_abort, cur_task
        if cur_abort is not None:
            cur_abort.set()
        if cur_task is not None and not cur_task.done():
            try:
                await asyncio.wait_for(cur_task, timeout=1.5)
            except Exception:
                cur_task.cancel()
        cur_task = None

    async def finalize_diag_log(
        turn_id: str,
        kind: str,
        label: str,
        voice_port: str,
        tone_used: str,
        input_mode: str,
        use_history: bool,
        wav16: np.ndarray | None,
        raw_wav: bytes | None,
        gate_meta: dict,
        ear_stats: dict,
        reply_text: str,
        timings: dict,
        done_val: dict,
        sample_gt: str | None = None,
    ) -> None:
        """Async post-turn diagnostic shadow logger (0ms impact on live zero-text bus)."""
        user_diag = sample_gt or ""
        mic_rel = ""
        try:
            if kind == "voice_turn" and wav16 is not None:
                user_diag = await asyncio.to_thread(hub.diag_transcribe, wav16)
                if raw_wav is not None:
                    mic_rel = await asyncio.to_thread(save_diag_mic_wav, turn_id, raw_wav)
        except Exception as e:
            user_diag = f"[diag err: {e}]"
        rec = {
            "ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "turn_id": turn_id,
            "kind": kind,
            "label": label,
            "voice_port": voice_port,
            "tone_used": tone_used,
            "input_mode": input_mode,
            "use_history": use_history,
            "raw_peak": gate_meta.get("raw_peak", 0.0),
            "speech_frames": gate_meta.get("speech_frames", 0),
            "snr_ratio": gate_meta.get("snr_ratio", 0.0),
            "audio_sec": ear_stats.get("audio_sec", 0.0),
            "n_l5_slots": ear_stats.get("n_l5_slots", 0),
            "user_heard_diag": user_diag,
            "inkling_reply": reply_text,
            "aborted": bool(done_val.get("aborted", False)),
            "out_audio_sec": done_val.get("out_audio_sec", 0.0),
            "timings_ms": timings,
            "mic_wav": mic_rel,
        }
        try:
            await asyncio.to_thread(append_live_log, rec)
        except Exception:
            pass
        if kind in ("voice_turn", "sample_turn"):
            try:
                await ws.send_json({"type": "turn_diag", "turn_id": turn_id, "user_heard_diag": user_diag})
            except Exception:
                pass

    async def execute_turn(kind: str, cfg: dict, raw_wav: bytes | None = None) -> None:
        nonlocal cur_abort
        abort_evt = threading.Event()
        cur_abort = abort_evt
        t_tot0 = time.perf_counter()
        turn_id = f"t_{int(time.time() * 1000)}"
        default_port = "p4b_jenny" if hub.jenny_talker is not None else "p4b_ex04"
        voice_port = str(cfg.get("voice_port", default_port))
        tone_style = str(cfg.get("tone_style", "auto"))
        input_mode = str(cfg.get("input_mode", "chat"))
        cfg_scale = float(cfg.get("cfg_scale", 2.4))
        steps = int(cfg.get("steps", 12))
        use_history = bool(cfg.get("use_history", False))
        manifold_proj = bool(cfg.get("manifold_proj", True))

        reader_task: asyncio.Task | None = None
        try:
            t_ears_ms = 0.0
            ear_stats = {"audio_sec": 0.0, "n_l5_slots": 0}
            gate_meta: dict = {}
            wav16_for_diag: np.ndarray | None = None
            sample_gt: str | None = None
            brain_q: asyncio.Queue = asyncio.Queue()

            if kind in ("voice_turn", "sample_turn"):
                if kind == "sample_turn":
                    item = next((s for s in hub.sample_clips if s["id"] == cfg.get("sample_id")), None)
                    if item is None:
                        await ws.send_json({"type": "error", "error": "Sample not found"})
                        return
                    raw_wav = Path(item["path"]).read_bytes()
                    label = "Preset Audio: " + item["label"]
                    sample_gt = item["label"]
                else:
                    label = str(cfg.get("label", "Live Mic"))
                assert raw_wav is not None
                wav16, raw_peak = wav_bytes_to_16k(raw_wav)
                if len(wav16) < int(0.2 * SR):
                    append_live_log({"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "noise_ignored", "reason": "too_short", "raw_peak": round(raw_peak, 4), "audio_sec": round(len(wav16) / float(SR), 2), "speech_frames": 0})
                    await ws.send_json({"type": "noise_ignored", "reason": "too_short"})
                    return
                ok_speech, gate_meta = speech_gate_metrics(wav16, raw_peak)
                if kind == "voice_turn" and not ok_speech:
                    append_live_log({"ts": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "kind": "noise_ignored", "reason": "background_noise", **gate_meta})
                    await ws.send_json({"type": "noise_ignored", "reason": "background_noise"})
                    return
                wav16_for_diag = wav16
                l0_cur, l5_cur, t_ears_ms, ear_stats = await asyncio.to_thread(hub.encode_ears, wav16)
                if abort_evt.is_set():
                    return
                if use_history and chat_history and input_mode == "chat":
                    # Full-context zero-text latent multi-turn replay: concatenate past (L0, L5) turns + 2 silence sep slots + current turn!
                    sil0 = hub.ears_sil_l0.unsqueeze(0).repeat(2, 1)
                    sil5 = hub.ears_sil_l5.unsqueeze(0).repeat(2, 1)
                    parts_l0: list[torch.Tensor] = []
                    parts_l5: list[torch.Tensor] = []
                    hist_replies: list[str] = []
                    for h in chat_history:
                        parts_l0.extend([h["l0"], sil0])
                        parts_l5.extend([h["l5"], sil5])
                        hist_replies.append(h["reply"])
                    parts_l0.append(l0_cur)
                    parts_l5.append(l5_cur)
                    l0_send = torch.cat(parts_l0, dim=0)
                    l5_send = torch.cat(parts_l5, dim=0)
                else:
                    l0_send, l5_send = l0_cur, l5_cur
                    hist_replies = []
                l0_b64, l0_shape = f16_to_b64(l0_send)
                l5_b64, l5_shape = f16_to_b64(l5_send)
                payload = {
                    "l0_b64": l0_b64,
                    "l0_shape": l0_shape,
                    "l5_b64": l5_b64,
                    "l5_shape": l5_shape,
                    "tone_style": tone_style,
                    "input_mode": input_mode,
                    "max_tokens": 220,
                    "temperature": 0.72,
                    "history": hist_replies,
                }

                async def read_brain_stream() -> None:
                    try:
                        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=45)) as sess:
                            async with sess.post(f"{BRAIN_URL}/turn_stream", json=payload) as resp:
                                if resp.status != 200:
                                    await brain_q.put(("err", f"Brain worker {resp.status}: {await resp.text()}"))
                                    return
                                buf = bytearray()
                                async for chunk in resp.content.iter_any():
                                    if abort_evt.is_set():
                                        break
                                    buf.extend(chunk)
                                    while True:
                                        nl = buf.find(b"\n")
                                        if nl < 0:
                                            break
                                        raw_ln = bytes(buf[:nl]).strip()
                                        del buf[: nl + 1]
                                        if raw_ln:
                                            await brain_q.put(("chunk", json.loads(raw_ln.decode("utf-8"))))
                                rem = bytes(buf).strip()
                                if rem and not abort_evt.is_set():
                                    await brain_q.put(("chunk", json.loads(rem.decode("utf-8"))))
                    except asyncio.CancelledError:
                        pass
                    except Exception as e:
                        await brain_q.put(("err", str(e)))
                    finally:
                        await brain_q.put(("eof", None))

                reader_task = asyncio.create_task(read_brain_stream())
            else:
                label = f"Voice Sandbox ({voice_port} / {tone_style})"
                async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=30)) as sess:
                    async with sess.post(f"{BRAIN_URL}/coda_only", json={"text": cfg.get("text", ""), "tone_style": tone_style}) as resp:
                        if resp.status != 200:
                            raise RuntimeError(f"Brain worker {resp.status}: {await resp.text()}")
                        bres0 = await resp.json()
                await brain_q.put(("chunk", {**bres0, "chunk_idx": 0, "is_final": True}))
                await brain_q.put(("eof", None))

            sent_meta = False
            sent_first_audio = False
            first_audio_total_ms = 0.0
            first_chunk_ttfa_ms = 0.0
            first_think_ms = 0.0
            first_coda_ms = 0.0
            total_voice_ms = 0.0
            total_out_sec = 0.0
            any_aborted = False
            tone_used = tone_style
            full_reply_parts: list[str] = []

            while True:
                btype, bval = await brain_q.get()
                if btype == "err":
                    raise RuntimeError(str(bval))
                if btype == "eof":
                    break
                if abort_evt.is_set():
                    any_aborted = True
                    break
                bres = bval
                if bres.get("empty"):
                    continue

                part_text = str(bres["reply_text"])
                full_reply_parts.append(part_text)
                tone_used = bres.get("tone_used", tone_style)

                if not sent_meta:
                    sent_meta = True
                    first_think_ms = float(bres["t_think_ms"])
                    first_coda_ms = float(bres["t_coda_ms"])
                    await ws.send_json(
                        {
                            "type": "turn_meta",
                            "turn_id": turn_id,
                            "kind": kind,
                            "label": label,
                            "reply_text": part_text,
                            "voice_port": voice_port,
                            "tone_used": tone_used,
                            "bus": {**ear_stats, "n_coda_tokens": bres["n_out_tokens"]},
                            "timings_ms": {"ears": round(t_ears_ms, 1), "think": first_think_ms, "coda": first_coda_ms},
                        }
                    )
                else:
                    await ws.send_json(
                        {
                            "type": "turn_text_append",
                            "turn_id": turn_id,
                            "append_text": part_text,
                        }
                    )

                l18 = b64_to_f16(bres["l18_b64"], bres["l18_shape"])
                l23 = b64_to_f16(bres["l23_b64"], bres["l23_shape"])
                out_q: asyncio.Queue = asyncio.Queue()
                synth_fut = asyncio.to_thread(
                    hub.stream_voice_chunks,
                    bres["reply_token_ids"],
                    l18,
                    l23,
                    voice_port,
                    tone_used,
                    cfg_scale,
                    steps,
                    abort_evt,
                    loop,
                    out_q,
                    part_text,
                    manifold_proj,
                )
                synth_task = asyncio.create_task(synth_fut)
                while True:
                    ev_type, ev_val = await out_q.get()
                    if ev_type == "audio":
                        if not sent_first_audio:
                            sent_first_audio = True
                            first_audio_total_ms = round((time.perf_counter() - t_tot0) * 1000.0, 1)
                        if not abort_evt.is_set():
                            await ws.send_bytes(ev_val)
                    elif ev_type == "error":
                        await ws.send_json({"type": "error", "error": ev_val})
                        any_aborted = True
                        break
                    elif ev_type == "done":
                        if first_chunk_ttfa_ms == 0.0:
                            first_chunk_ttfa_ms = float(ev_val.get("ttfa_ms", 0.0))
                        total_voice_ms += float(ev_val.get("voice_ms", 0.0))
                        total_out_sec += float(ev_val.get("out_audio_sec", 0.0))
                        if ev_val.get("aborted"):
                            any_aborted = True
                        break
                await synth_task
                if any_aborted or abort_evt.is_set():
                    break

            if reader_task is not None and not reader_task.done():
                reader_task.cancel()
                try:
                    await reader_task
                except Exception:
                    pass

            if sent_meta:
                full_reply = " ".join(p.strip() for p in full_reply_parts if p.strip())
                if use_history and kind != "speak_text" and full_reply and "l0_cur" in locals():
                    chat_history.append({"l0": l0_cur, "l5": l5_cur, "reply": full_reply})
                    if len(chat_history) > 40:
                        del chat_history[:-40]
                total_ms = round((time.perf_counter() - t_tot0) * 1000.0, 1)
                done_val = {
                    "aborted": any_aborted,
                    "ttfa_ms": round(first_chunk_ttfa_ms, 1),
                    "voice_ms": round(total_voice_ms, 1),
                    "out_audio_sec": round(total_out_sec, 2),
                }
                await ws.send_json(
                    {
                        "type": "turn_done",
                        "turn_id": turn_id,
                        **done_val,
                        "first_audio_total_ms": first_audio_total_ms,
                        "total_ms": total_ms,
                    }
                )
                timings_full = {
                    "ears": round(t_ears_ms, 1),
                    "think": first_think_ms,
                    "coda": first_coda_ms,
                    "ttfa": done_val["ttfa_ms"],
                    "first_audio_total": first_audio_total_ms,
                    "total": total_ms,
                }
                asyncio.create_task(
                    finalize_diag_log(
                        turn_id=turn_id,
                        kind=kind,
                        label=label,
                        voice_port=voice_port,
                        tone_used=tone_used,
                        input_mode=input_mode,
                        use_history=use_history,
                        wav16=wav16_for_diag,
                        raw_wav=raw_wav,
                        gate_meta=gate_meta,
                        ear_stats=ear_stats,
                        reply_text=full_reply,
                        timings=timings_full,
                        done_val=done_val,
                        sample_gt=sample_gt,
                    )
                )
        except asyncio.CancelledError:
            abort_evt.set()
            if reader_task is not None and not reader_task.done():
                reader_task.cancel()
        except Exception as e:
            if reader_task is not None and not reader_task.done():
                reader_task.cancel()
            try:
                await ws.send_json({"type": "error", "error": str(e)})
            except Exception:
                pass

    try:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                break
            if "text" in msg and msg["text"] is not None:
                data = json.loads(msg["text"])
                mtype = data.get("type")
                if mtype == "barge_in":
                    if cur_abort is not None:
                        cur_abort.set()
                    await ws.send_json({"type": "yield_ack"})
                elif mtype == "voice_turn":
                    pending_voice_cfg = data
                elif mtype in ("sample_turn", "speak_text"):
                    await cancel_current()
                    cur_task = asyncio.create_task(execute_turn(mtype, data, None))
            elif "bytes" in msg and msg["bytes"] is not None:
                if pending_voice_cfg is not None:
                    cfg = pending_voice_cfg
                    pending_voice_cfg = None
                    await cancel_current()
                    cur_task = asyncio.create_task(execute_turn("voice_turn", cfg, msg["bytes"]))
    except WebSocketDisconnect:
        pass
    finally:
        if cur_abort is not None:
            cur_abort.set()


def main() -> None:
    port = int(os.environ.get("DASH_PORT", "8780"))
    uvicorn.run(app, host="0.0.0.0", port=port, log_level="info")


if __name__ == "__main__":
    main()
