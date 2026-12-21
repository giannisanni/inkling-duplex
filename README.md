# inkling-duplex

**I Have No Mouth (or Ears), and I Must Speak:** Full-duplex conversational speech on a **100% frozen, NVFP4-quantized LLM** (`Inkling-2-Mini-Unbound-v3.1`, `d=2304`) via dual mid-layer latent buses (`L0+L5` input ears, `L0+L18+L23` output voice) with **zero backbone weight updates** and **zero text crossing either inference sensory boundary**, running live on three 16 GB consumer GPUs.

- **Paper (PDF):** https://giannisan.com/papers/inkling-duplex.pdf ([LaTeX source](paper/inkling-duplex.tex))
- **Open-Source Weights (Apache 2.0):** https://huggingface.co/giannisan/inkling-duplex (`python download_weights.py`)
- **Interactive Demos & Overview:** https://giannisan.com/papers/inkling-duplex/
- **Step-by-Step Replication Cookbook:** **[RECIPE.md](RECIPE.md)** (how to recreate the full stack or plug *any* frozen TTS onto *any* frozen LLM)

![Inkling-Duplex Dual Mid-Layer Latent Bus Architecture](paper/figures/architecture.png)

---

## How It Works

Instead of cascading ASR -> LLM -> TTS (which destroys vocal prosody, laughter, pitch, and room acoustics at the text boundary) or fine-tuning the LLM itself (which is expensive and impossible on heavily quantized NVFP4 checkpoints), `inkling-duplex` treats a frozen LLM's residual stream as a pair of modular, hot-swappable sensory sockets:

```text
  [Live Mic 16 kHz]
         |
         v  (Whisper-v3-turbo + WavLM L11..18 @ 12.5 Hz)
  LocalCausalL5Transducer125Hz  (44.9M, 6.25 Hz / 160 ms slots, GPU 2)
         |
         |  Continuous (L0, L5) vectors  [ZERO ASR TEXT]
         v
  100% Frozen NVFP4 Inkling-2-Mini (26.4B Looped MoE, TP=2 on GPU 0+1)
         |
         |  Continuous post-loop (L0, L18, L23) vectors  [ZERO REPLY TEXT]
         v
  +-----------------------------------+------------------------------------------+
  | Option A: Parallel Rosetta v2     | Option B: Phase 4b 64 ms Mel Talker      |
  | (52M, ~2 ms parallel bridge into  | (157.7M AR + MAR Flow + CFG-invariant    |
  |  ANY frozen TTS embed space!)     |  PrefixTimbrePooler + Vocos-24kHz)       |
  |  - Fish Speech 1.5 (3.99% WER)    |  - Jenny (3.89% norm WER, 54.5 ms TTFA)  |
  |  - Caramel-2 (7.98% WER, 74 ms!)  |  - Expresso ex04 (4.95% norm WER)        |
  +-----------------------------------+------------------------------------------+
         |
         v  (WebSocket PCM16 streaming, <20 ms GPU/browser barge-in YIELD)
  [Speaker Output]
```

### Three Core Ideas
1. **Invariant Pre-Loop Input Bus (`L0+L5`):** During prefill, a fixed system prefix sits before $S$ placeholder slots (160 ms each), keeping rotary positional geometry strictly invariant across turns. A lightweight prefill hook replaces layers 0 and 5 at those slots with continuous vectors from `LocalCausalL5Transducer125Hz`. Multi-turn conversation history is appended only *after* the audio slice.
2. **Trailing-Slot Causal Prosody:** Placing `[tone: {style}]` and acoustic targets on the **trailing** slots after speech offset (instead of leading silence) lets the causal transducer observe full-utterance prosody inside its 1.28 s lookback window, jumping zero-shot 7-way emotion recognition from `33.3%` to `54.8%` (`whisper` `6.7% -> 60.0%`).
3. **Zero-Text Cross-Model "Rosetta Stone" Bridge (Phase 5):** While linear Procrustes rotation between frozen models collapses (`92.1%` WER), a `52M` non-autoregressive FastSpeech2-style parallel length regulator maps Inkling's `(L0, L18, L23)` directly into **any frozen TTS model's continuous text embedding space** in `~2 ms` with explicit direction + L2 norm matching and zero autoregressive drift.

---

## Headline Results (100% Frozen NVFP4 Inkling, Zero Text)

### 1. Input Bus (`LocalCausalL5Transducer125Hz`, 44.9M, 6.25 Hz / 160 ms slots)

| Held-Out Zero-Text Suite | Phase 0 (Linear) | Phase 3b (35.4h) | Phase 3c (95.8h) | **Phase 3c+ (Anchored Boost)** | Controls |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **60 Unseen Spoken QA (`L0+L5`)** | `8.3%` (5/60) | `70.0%` (42/60) | `73.3%` (44/60) | **`78.3%` (47/60)** | Shuf `3.3%`, Zero `0.0%` |
| **60 Unseen Spoken QA (`L5`-only)** | `3.3%` (2/60) | `60.0%` (36/60) | `63.3%` (38/60) | **`66.7%` (40/60)** | -- |
| **40 Zero-Shot Temporal Order (trial / pair)** | `70.0%` / `40.0%` | `77.5%` / `55.0%` | **`85.0%` / `70.0%`** | `82.5%` / `65.0%` | -- |
| **210 Zero-Shot Expresso 7-Way Tone** | -- | `33.3%` (70/210) | **`54.8%` (115/210)** | -- | Shuf `12.4%` (chance `14.3%`) |
| **Tone: `whisper` / `sad` / `confused` / `laughing`** | -- | `6.7%` / `10.0%` / `80.0%` / `40.0%` | **`60.0%` / `46.7%` / `80.0%` / `73.3%`** | -- | `7%` / `3%` / `40%` / `13%` |
| **Acoustic Minimal Pairs (Pitch / Reverb / Burst)** | -- | **`100%` / `94%`** / `90%` | `64%` / `86%` / `94%` | `58%` / `62%` / **`98%`** | -- |

### 2. Output Bus A: Cross-Model Zero-Text Rosetta Stone v2 (20 Strictly Unseen Utterances, 326 Words)

| Cross-Model Voice Port | Frozen Target Backbone | Corpus WER | Mean WER | Med. TTFA |
| :--- | :--- | :---: | :---: | :---: |
| Track 2a: Linear Procrustes | CSM-1B (`d=2048`) | `92.10%` | -- | ~1,500 ms |
| Rosetta Stone v1 (AR Cross-Attn, 18M) | Fish 1.5 (Dual-AR, `d=1024`) | `54.29%` | `59.09%` | non-stream |
| **Rosetta Stone v2 (Parallel, 52.0M, 2 ms)** | **Fish 1.5 (44.1 kHz, 720k-hr)** | **`3.99%`** | **`3.97%`** | non-stream |
| Direct-Text Oracle (`fish15_direct`) | Fish 1.5 (ground-truth text) | `3.99%` | `4.12%` | non-stream |
| Cross-Clip Causal Control (Fish v2) | Fish 1.5 (swapped clip `i+1`) | `109.20%` | `112.33%` | -- |
| **Rosetta Stone v2 (Parallel, 52.8M, 2 ms)** | **Caramel-2 (Flow, 48 kHz)** | **`7.98%`** | **`8.04%`** | **`74 ms`** |
| **Rosetta Stone v4 (LM-Distill + Manifold, 12-step)** | **Caramel-2 (Flow, 48 kHz, breath-free)** | **`9.51%`** | **`8.93%`** | **`81 ms`** |
| Rosetta Stone v4 (Raw, no manifold denoise, 7-step) | Caramel-2 (Flow, 48 kHz) | `18.71%` | `17.73%` | `58 ms` |
| Direct-Text Oracle (`caramel2_direct`, 12-step) | Caramel-2 (ground-truth text) | `5.52%` | `5.38%` | `75 ms` |
| Cross-Clip Causal Control (Caramel v4) | Caramel-2 (swapped clip `i+1`) | `111.96%` | `115.22%` | `82 ms` |

### 3. Output Bus B: From-Scratch 64 ms Mel-Patch Talker (`CausalARMelPatchTalkerV2`, 157.7M, 174h, 30 Unseen OOD Replies)

| Phase 4b Checkpoint | Raw Mean WER | Digit-Norm Mean WER | Digit-Norm Corpus WER | Exact 0.00 | Patch TTFA |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `best_p4b_ex04.pt` (Expresso `ex04`) | `10.13%` | `5.07%` | `4.95%` (14/283) | `21 / 30` | `54.6 ms` |
| **`best_p4b_jenny.pt` (Studio Jenny)** | **`9.43%`** | **`4.07%`** | **`3.89%` (11/283)** | **`22 / 30`** | **`54.5 ms`** |

*(Shuffled-coda controls sit at `98.8%` to `119.6%` WER across all tracks.)*

---

## Quickstart (Live Dashboard)

```bash
# 1. Clone and install sensory-port dependencies
git clone https://github.com/giannisanni/inkling-duplex.git
cd inkling-duplex
pip install -r requirements.txt

# 2. Download open-source Apache-2.0 checkpoints (~1.4 GB) from Hugging Face
python download_weights.py

# 3. Launch the brain worker (GPU 0+1) + live dashboard (GPU 2, http://localhost:8780)
INK_MODEL=/path/to/inkling2-mini-unbound-v3.1 ./launch_dashboard.sh
```

*(Optional: for Caramel-2 Rosetta v4 streaming, clone `faheemis/caramel-2-rtx4060` into `data/caramel2_cuda` and download `naklecha/caramel-2` into `data/caramel2`. For the vLLM `L0+L5` / `L18+L23` prefill hook snippet, see [RECIPE.md](RECIPE.md).)*

---

## Live Streaming Full-Duplex Hardware Footprint

- **GPU 0+1 (`2x RTX 5060 Ti 16 GB`):** `inkling_duplex/duplex_brain_worker.py` (Frozen NVFP4 Inkling TP=2, `Thinking effort level: 0`, Sentence-1 overlapped NDJSON streaming)
- **GPU 2 (`1x RTX 4060 Ti 16 GB`):** `inkling_duplex/duplex_server.py` (Phase 3c Ears + Caramel-2 Rosetta & Direct + Fish 1.5 Rosetta & Direct + Phase 4b Jenny/ex04/DailyTalk + async post-turn diagnostic shadow logger, `~9.9 GB` total VRAM)
- **Live latency:** **`993 ms` end-to-end** on `Caramel-2 Rosetta` (`74 ms` voice TTFA) and **`1,260 ms` end-to-end** on 45-word turns with `Phase 4b Jenny` (`177 ms` voice TTFA, `<20 ms` barge-in `YIELD`).

---

## Quick Start & Repository Layout

See **[RECIPE.md](RECIPE.md)** for the complete copy-pasteable training, evaluation, and deployment commands.

| Path | Contents |
| :--- | :--- |
| `RECIPE.md` | Full replication cookbook (Phase 3c Ears, Parallel Rosetta v2 for any TTS, Phase 4b Vocos, live server) |
| `inkling_duplex/phase3c_*.py` | Phase 3c 95.8h wide-vocab + trailing-tone `L0+L5` Ears extraction & 3-GPU streaming DDP training |
| `inkling_duplex/fish_rosetta_v2_train.py`, `fish15_engine.py` | Zero-text Parallel Rosetta Stone v2 into frozen `fish-speech-1.5` (`3.99%` WER) |
| `inkling_duplex/caramel_rosetta_train.py`, `caramel_engine.py` | Zero-text Parallel Rosetta Stone v2 into frozen `naklecha/caramel-2` (`7.98%` WER, `74 ms` TTFA, 48 kHz) |
| `inkling_duplex/phase4b_*.py` | Phase 4b 174h speaker-locked 64 ms Log-Mel AR+Flow talker (`Vocos-24kHz`) |
| `inkling_duplex/duplex_brain_worker.py`, `duplex_server.py`, `duplex_ui.html` | Live full-duplex WebSocket server, hot-swappable voice ports, and browser UI |
| `data/` | Held-out evaluation JSON reports across every phase (`phase0` through `phase5` Rosetta Stone) |
| `paper/` | Publication LaTeX source (`inkling-duplex.tex`), vector figures, and compiled PDF |
| `samples/` | Held-out OOD synthesis WAVs (`phase4b_jenny`, `phase4b_ex04`, `caramel2_samples`) |
