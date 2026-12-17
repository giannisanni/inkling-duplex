# Inkling-Duplex Recipe Book: Zero-Text Full-Duplex Speech on Any Frozen LLM + Any Frozen TTS

This cookbook shows how to reproduce the full **Inkling-Duplex** stack from scratch on consumer GPUs (tested on 2x RTX 5060 Ti 16 GB + 1x RTX 4060 Ti 16 GB, 32 GB host RAM) and how to plug **any frozen TTS foundation model** onto a frozen LLM's residual stream via our **Parallel Rosetta Stone v2** bridge with zero text crossing either sensory boundary.

---

## 0. Hardware & Environments

Two lightweight Python virtualenvs keep vLLM and audio training cleanly isolated:
- **Brain env (`/mnt/models/vllm-nightly/bin/python`):** vLLM + frozen NVFP4 `Inkling-2-Mini-Unbound-v3.1` (`d=2304`, TP=2 on GPU 0+1).
- **Audio/Training env (`~/audioin-venv/bin/python`):** PyTorch 2.11+cu128, `transformers`, `librosa`, `soundfile`, `pyarrow`, `huggingface_hub`, `faster-whisper`, `fastapi`, `uvicorn`, `tiktoken`, `pyloudnorm`.

Always set `CUDA_DEVICE_ORDER=PCI_BUS_ID` on mixed-GPU rigs.

---

## 1. Input Bus: Train Zero-Text `L0+L5` Streaming Ears (Phase 3c, ~96h)

Attaches a `44.9M` causal local-window transducer (`6.25 Hz`, 160 ms/slot) to frozen Inkling's pre-loop `L0` and `L5` residual stream.

```bash
# Step 1: Extract 12.5 Hz Whisper-turbo + WavLM L11..18 + CTC 6.25 Hz slot_map (3 GPUs in parallel, ~25 min)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 python -m inkling_duplex.phase3c_extract_audio --rank 0 --world-size 3 &
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -m inkling_duplex.phase3c_extract_audio --rank 1 --world-size 3 &
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m inkling_duplex.phase3c_extract_audio --rank 2 --world-size 3 &
wait
python -m inkling_duplex.phase3c_extract_audio --merge-only --world-size 3

# Step 2: Extract teacher-forced (L0, L5) targets from frozen NVFP4 Inkling TP=2 (~20 min)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 /mnt/models/vllm-nightly/bin/python -m inkling_duplex.phase3c_extract_l5

# Step 3: Train 44.9M LocalCausalL5Transducer125Hz with streaming super-chunk 3-GPU DDP (~25 min, <8 GB host RAM)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2 torchrun --standalone --nproc_per_node=3 \
  -m inkling_duplex.phase3c_train_ears --epochs 16 --batch-size 24 --lr 2.5e-4 --n-chunks 4

# Step 4: Evaluate all 4 zero-text suites + shuffled/zero controls on frozen Inkling TP=2 (~5 min)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 /mnt/models/vllm-nightly/bin/python \
  -m inkling_duplex.phase3b_eval_ears \
  --ckpt data/phase3c/ckpts/best_ears_3c.pt \
  --out data/phase3c/phase3c_eval_report.json
```

Expected held-out results on frozen NVFP4 Inkling:
- Spoken QA (60 unseen): **73.3%** (`1.7%` shuffled, `0.0%` zero)
- Temporal Order (40 trials): **85.0% trial / 70.0% strict pair**
- Zero-Shot Expresso 7-Way Tone (210 unseen, trailing-slot tags): **54.8%** (`60%` whisper, `47%` sad, `80%` confused; `12.4%` shuffled)

---

## 2. Output Bus Option A: Plug ANY Frozen TTS onto Inkling (Parallel Rosetta Stone v2, ~18 min on 1 GPU!)

You do **not** need to train a speech synthesizer from scratch. Any frozen TTS model with a text embedding table `E: [V_tts, d_tts]` and a Transformer prefill layer can be plugged directly onto frozen Inkling's post-loop `(L0, L18, L23)` residual stream in ~18 minutes on a single 16 GB GPU.

### How to adapt to ANY new TTS model (only 2 things change!)
1. **Point to the target TTS tokenizer & frozen `embed_tokens.weight` (`[V_tts, d_tts]`):**
   - For **`fishaudio/fish-speech-1.5`** (`d=1024`, Dual-AR): see `inkling_duplex/fish_rosetta_v2_train.py` -> **3.99% corpus WER** (exact parity with `3.99%` direct-text oracle).
   - For **`naklecha/caramel-2`** (`d=2048`, Flow-Matching, 48 kHz): see `inkling_duplex/caramel_rosetta_train.py` -> **7.98% corpus WER**, **74 ms median TTFA**.
2. **Splice the continuous predicted `[1, T_tts, d_tts]` vectors into the TTS prefill embedding stream** (bypassing its tokenizer and `embed_tokens` lookup for the reply body):
   - In Fish Speech 1.5: 4-line hook on `model.embed` (`inkling_duplex/fish15_engine.py`).
   - In Caramel-2: 4-line hook on `eng._prepare_prefix` (`inkling_duplex/caramel_engine.py`).

### Train & Evaluate Rosetta Stone v2 (Example: Caramel-2 or Fish Speech 1.5)
Prerequisite: Extract frozen Inkling post-loop `(L18, L23)` coda shards once (`data/phase4b/coda_shards/` via `phase4b_extract_codas.py`) + frozen Inkling `L0` table (`data/phase2b/inkling_embed_tokens.pt`).

```bash
# Train Parallel Rosetta Stone v2 on 1x RTX 4060 Ti (~17-18 min, ~37k utterances)
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m inkling_duplex.fish_rosetta_v2_train --max-shards 16 --epochs 16
# OR for Caramel-2 (48 kHz, 53-74 ms streaming TTFA):
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m inkling_duplex.caramel_rosetta_train --max-shards 16 --epochs 14

# Evaluate Zero-Text Rosetta v2 vs. Cross-Clip Causal Control vs. Direct-Text Oracle
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m inkling_duplex.fish15_eval_rosetta
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 python -m inkling_duplex.caramel_eval_rosetta
```

---

## 3. Output Bus Option B: Train From-Scratch Zero-Text 64 ms Vocos Voice Port (Phase 4b)

If you want a self-contained `157.7M` phase-free 64 ms Log-Mel AR+Flow talker with `Vocos-24kHz` (`3.89%` digit-normalized corpus WER, `54.5 ms` patch TTFA):

```bash
# 1. Prep 174h Log-Mel + CTC alignment shards (3 GPUs)
python -m inkling_duplex.phase4b_prep_data --rank 0 --world-size 3  # (ranks 0,1,2)
# 2. Extract frozen Inkling (L18, L23) codas (GPU 0+1 TP=2)
/mnt/models/vllm-nightly/bin/python -m inkling_duplex.phase4b_extract_codas
# 3. Stage 1 multi-speaker pretraining (3-GPU DDP, ~3.7h)
torchrun --standalone --nproc_per_node=3 -m inkling_duplex.phase4b_train_ar_mel --stage 1
# 4. Stage 2 single-speaker lock (Jenny or Expresso ex04, 3-GPU DDP, ~9 min)
torchrun --standalone --nproc_per_node=3 -m inkling_duplex.phase4b_train_ar_mel --stage 2 --speaker jenny
```

---

## 4. Launch the Live Full-Duplex WebSocket Server

```bash
# Terminal 1 (GPU 0+1): Persistent frozen NVFP4 Inkling Brain Worker (port 8781)
PYTHONNOUSERSITE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 \
  /mnt/models/vllm-nightly/bin/python -m inkling_duplex.duplex_brain_worker

# Terminal 2 (GPU 2): Sensory Hub + WebSocket UI (port 8780)
# Loads Phase 3c Ears + Caramel-2 (Rosetta & Direct) + Fish 1.5 (Rosetta & Direct) + Phase 4b Vocos in ~9.7 GB VRAM
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2 \
  ~/audioin-venv/bin/python -m inkling_duplex.duplex_server
```

Forward port `8780` to your laptop (`ssh -L 8780:127.0.0.1:8780 <host>`) and open `http://localhost:8780`. All voice ports hot-swap live between turns with `<20 ms` barge-in (`YIELD`).
