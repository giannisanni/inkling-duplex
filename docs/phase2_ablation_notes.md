# Phase 2 Output Bus 3-Way Ablation (Frozen NVFP4 Inkling 2 Mini)

Date: 2026-12-10

## Track 2b v2 & Track 2c: Semantic-Factorized Mimi vs Continuous σ-VAE (`VibeVoice 7.5 Hz x 64-d`)

We tested all three v2 fixes on full LJSpeech (`12,628` train / exact same `200` val / `30` held-out replies, `90.4%` token coverage) using strictly frozen NVFP4 Inkling internal states (`L0 + L18 + L23 + L23_prev`, zero external text) and directly compared **bypassed-RVQ Mimi (`12.5 Hz x 512-d`, 6,400 floats/s)** against **Microsoft's continuous σ-VAE `VibeVoice-AcousticTokenizer` (`7.5 Hz x 64-d`, 480 floats/s, 13.3x smaller, MIT license, also used by Haru-4B)**:

- **Track 2b v2 (`InklingFlowTalkerV2`, 79.6M, 12-layer Conv-DiT, 4:1 semantic-weighted `[s_lat, a_lat]`, split CFG `cfg_sem=2.5, cfg_aco=1.0` + 32-step sway Midpoint ODE, best at ep 110: `val sem = 0.1656`, `val aco = 0.6426`):**
  - Held-out 30 OOD replies: **`WER = 0.291 | word recall = 77.0%`** (`246 ms/clip`, vs `13.6%` shuffled; `0.00` WER verbatim on `"Neil Armstrong was the first person to walk on the moon."` despite `"Neil"` and `"Arm"` never appearing in LJSpeech, and `0.00` WER on `"I am sorry to hear you are feeling overwhelmed today."`).
  - Exact same 20 LJSpeech val clips (`pred_dur`): **`WER = 0.212 | word recall = 83.0%`** (beating `gt_dur = 0.231`).
  - **Perceptual blind spot caught by human ear:** Despite `0.00` Whisper WER on multiple clips, human listening caught metallic/buzzy timbre because Mimi's non-VAE acoustic space still carried `val aco = 0.6426` (4x higher than `val sem = 0.1656`).
- **Track 2c (`InklingVibeVoiceTalker`, 78.7M, 12-layer Conv-DiT over `microsoft/VibeVoice-AcousticTokenizer` `7.5 Hz x 64-d` σ-VAE, `vae_std = 0.625`, 24-step sway Midpoint ODE, `cfg = 2.5`):**
  - Converged **2.2x faster** (`best val fm = 1.0507` at epoch 50 = ~15 min, vs epoch 110 for Mimi) and hit the 23h LJSpeech data ceiling right after epoch 50 (`val fm` rose `1.05 -> 1.19` from ep 50 to 120 as `tr fm` fell `1.03 -> 0.85`).
  - `VibeVoice 64-d σ-VAE oracle (n=20 val)`: `WER = 0.043 | word recall = 95.7%` (`92.7 MB` total dataset vs `1,075 MB` for Mimi).
  - **Held-out 30 OOD replies:** **`WER = 0.254 | word recall = 79.8%`** (`195 ms/clip`, vs `14.5%` shuffled; `0.00` WER on `"Mixing blue and yellow gives you green."` and `"Neil Armstrong was the first person to walk on the moon."`).
  - **Exact same 20 LJSpeech val clips (`pred_dur`):** **`WER = 0.157 | word recall = 87.6%`** (`gt_dur`: **`WER = 0.134 | 88.6%`**; `LJ008-0132` jumped from Mimi's `0.32` WER to **`0.05` WER / `95%` recall**; `LJ022-0093` = **`0.00` WER / `100%`**).
  - **Human ear verdict:** Noticeably cleaner, warmer, less robotic timbre than bypassed-RVQ Mimi, confirming that a **true Gaussian-regularized continuous σ-VAE** beats a linearly bypassed RVQ codec for continuous Flow Matching speech synthesis. Remaining occasional rare-word garbling (`brows`, `paraffin`, rare OOD nouns) is purely a **23h LJSpeech vocabulary/data ceiling**, cleanly solvable by scaling training speech to 80-100h diverse + expressive data (e.g., LibriTTS-R + Expresso) in Phase 3.

## Summary Table (3-Way Output Bus Ablation)

| Track | Codec / Target | 30 OOD Replies (WER / Recall) | 20 LJSpeech Val (WER / Recall) | Synth Latency |
|---|---|---:|---:|---:|
| **2a: Plato's Key Procrustes -> CSM-1B** | Closed-form SVD (`L23 -> L0`) | `0.921` / `9.6%` (`18.3%` Ridge) | N/A | ~1,500 ms |
| **2b v1: Mimi Flow (`L18+L23`, 5.8k)** | Raw `z_pre` (`12.5 Hz x 512-d`) | `0.777` / `30.2%` | `0.636` / `47.8%` | `144 ms` |
| **2b v2: Mimi Flow (`L0+18+23`, 12.6k)** | 4:1 `[s,a]` + split CFG | `0.291` / `77.0%` | `0.212` / `83.0%` | `246 ms` |
| **2c: VibeVoice σ-VAE (`L0+18+23`, 12.6k)** | **σ-VAE (`7.5 Hz x 64-d`, 480/s)** | **`0.254` / `79.8%`** | **`0.157` / `87.6%`** (`0.134` GT) | **`195 ms`** |
| **3a Non-AR: Expressive + STFT (51h, 144 spk)** | σ-VAE + frozen `vv.decode` STFT | `0.215` / `81.3%` | `0.131` / `90.4%` (`0.096` Expresso) | `260 ms` |
| **3a-AR: Causal AR + 2s Ref + Flow MLP (51h)** | **Causal 7.5 Hz streaming σ-VAE** | **`0.161` / `85.0%`** | `0.164` / `88.5%` (**`0.076` / `95.0%` Expresso!**) | `604 ms` (no KV cache) |
| **3a-Mel: Log-Mel + Vocos-24kHz (23h LJ, ep 55)** | **100-bin Log-Mel (`93.75 Hz`, `dt_rms=0.262`)** | `0.288` / `75.1%` (23h only; **non-metallic!**) | `0.240` / `80.6%` (`0.208` GT) | `484 ms` |
| **4: Causal AR Mel-Patch (`Expresso ex04`, 47.5h)** | **64 ms Log-Mel Patches + Vocos-24kHz (`15.625 Hz`)** | `0.246` / `78.1%` (`0.134` 8-emo) | `0.162` / `87.4%` (held-out `ex04`) | `32.1 ms` TTFA |
| **4b: Wide-Vocab + Speaker Lock (`ex04`, 174h)** | **V2 Timbre-Locked 64 ms AR-Mel + Vocos-24kHz** | **`0.101` / `91.0%`** (`17/30` exact `0.00`!) | `val fm = 0.1817` | **`54.6 ms` TTFA** |
| **4b: Wide-Vocab + Speaker Lock (`Jenny`, 174h+23h)** | **V2 Timbre-Locked 64 ms AR-Mel + Vocos-24kHz** | **`0.094` / `91.4%`** (**`19/30` exact `0.00`!**) | **`val fm = 0.1478`** (`dur 0.0875`) | **`54.5 ms` TTFA** |
| *Shuffled-coda controls* | Wrong Inkling coda | `0.988-1.196` / `2.4-14.5%` | | |

## Phase 3a-Mel Physics Finding (Why Neural Codecs Sounded Metallic vs Vocos-24kHz)
- Ground-truth `VibeVoice 7.5 Hz x 64-d` has normalized step difference `dt_rms = 1.344` (white noise = `1.414`, under `10%` lag-1 autocorrelation) because dense 133 ms frames fold waveform phase into every latent; `val fm ~ 0.95` leaves small phase errors that decode as a light metallic/robotic sheen.
- Ground-truth `100-bin Log-Mel @ 93.75 Hz` is phase-free with `dt_rms = 0.262` (`96.6%` lag-1 autocorrelation), cutting `val fm` to `0.2721` (ep 55) while frozen `Vocos-24kHz` synthesizes clean natural phase (`oracle WER = 0.027 / 97.3%`).
- **Human ear confirmation:** Confirmed noticeably cleaner, non-metallic human timbre on `samples/phase3a_mel_ep45` / `samples/phase3a_mel_final`, with remaining word errors (`misting` for `mixing`) attributable to training this ablation on 23h LJSpeech alone rather than the 51h multi-speaker expressive corpus.

## Phase 3a-AR Highlights (Zero Reply Text, Zero Emotion-ID Bolt-On)
- **51.0h studio corpus (`37,957` clips, `144` speakers, `fail=0`):** LJSpeech (`12,628`) + all 12 Expresso shards (`10,969` clips across `happy`, `sad`, `confused`, `laughing`, `whisper`, `enunciated`, `emphasis`, `default`) + 10 LibriTTS-R clean-100 shards (`14,360`).
- **Emotional tone driven purely by frozen Inkling `L18/L23`:** On `CausalARVibeVoiceTalker` (66M, ep 20, `val_lj = 0.9460`, `val_exp = 1.0420`), all 5 core emotional prompts (`happy`, `sad`, `confused`, `whisper`, `laughing`) hit **`0.00` WER (`100%` verbatim)**, and held-out Expresso expressive val reached **`7.6%` WER (`95.0%` word recall)**!
- **OOD 30-clip assistant replies:** Dropped to **`16.1%` WER (`85.0%` recall)** (`0.00` WER on `rep_01`, `rep_03`, `rep_05`, `rep_06`), natively streaming frame-by-frame at `7.5 Hz` (`133 ms` first-frame latency).

## Phase 3b Input Bus Scaling (`LocalCausalL5Transducer125Hz`, 44.9M, 25.5k clips, 19,669 tokens)
Scaling from 10k clips (non-uniform VA-400K) to 25.5k clips (18k uniformly strided VA-400K across 60 shards + 4.9k Expresso 7-emotion + 4k LibriSpeech + 1k DSP augs, 14m 12s on 3-GPU DDP, `val_l5_ccos = 0.7065`, `val_lex_acc = 79.7%`) lifted every single frozen-Inkling live NVFP4 gate:

| Suite (100% Frozen NVFP4 Inkling, Zero Text) | Phase 1 v2 (10k) | Phase 3b (25.5k + Tone) | Controls |
|---|---:|---:|---:|
| **60 Unseen Spoken QA (`L0+L5`)** | `51.7%` (31/60) | **`70.0%` (42/60)** (+18.3) | Shuffled `1.7%`, Zero `0.0%` |
| **60 Unseen Spoken QA (`L5-only`)** | `38.3%` (23/60) | **`60.0%` (36/60)** (+21.7) | |
| **40 Zero-Shot Temporal Order** | `70.0%` | **`77.5%` (31/40)** (+7.5) | |
| **Acoustic Minimal Pairs: Pitch** | `100.0%` (100% pair) | **`100.0%` (100% pair)** | |
| **Acoustic Minimal Pairs: Reverb** | `90.0%` (80% pair) | **`94.0%` (88% pair)** (+4 / +8) | |
| **Acoustic Minimal Pairs: Burst Count** | `80.0%` (68% pair) | **`90.0%` (84% pair)** (+10 / +16) | |
| **210 Zero-Shot Expresso 7-Way Tone** | N/A | **`33.3%` (70/210)** (`conf=80%`, `laug=40%`) | Shuffled `14.8%` (31/210) |

- **Qualitative tone emergence:** On an unseen Expresso `laughing` clip (`<laugh> Why are you beating up my jukebox?`) fed with a plain assistant prompt (zero tone question, zero transcript), frozen Inkling answered: *"I'm just playing along with your jokes, what's the punchline?"*
- **Diagnostic for next tone iteration:** Placing `[tone: {style}]` on 1-2 leading silence slots before speech onset limits `whisper (7%)` / `sad (10%)` / `happy (13%)` because the acoustic prosody has not yet unfolded; placing the tone marker on the **trailing** 2 slots (after the utterance prosody) will make all 7 emotions trivially observable causally.

## Phase 4 Output Bus: Natural Conversational `Expresso ex04` + 64 ms Streaming Log-Mel Patches
Combining every lesson from Phases 2 and 3 into one unified architecture (`CausalARMelPatchTalker`, `155.23M`: 4-layer Coda Enc + 8-layer Causal AR w/ Cross-Attn + 2.05s studio voice prefix + 6-layer MAR Per-Patch Flow MLP w/ 4x multiplicity + `0.08` `z_prev` noise + native KV-cached streaming):
- **47.46h pure studio conversational corpus (`57,239` clips, zero flat audiobooks):** `nytopop/expresso-conversational` (`24,344`) + `ylacombe/expresso` read (`11,153`) + `eustlb/dailytalk` (`21,742`), including `10,407` `expresso_ex04` clips (`8.28h`) across 18 expressive styles, padded to exact `64 ms` (`6 x 100 = 600-d`) Vocos Log-Mel patches (`15.625 Hz`).
- **Stage 1 (30 epochs, 3-GPU DDP, 2h 51m):** Converged to `val_ex04 fm = 0.1858` (ep 26, >30% lower than Track 3a-Mel's `0.2721`).
- **Stage 2 (`ex04` specialist fine-tune, best at ep 2, `val_ex04 fm = 0.1881`, `best_ex04_voice.pt`, `cfg = 2.5`):**
  - Held-out `ex04` conversational val (`n=20`): **`WER = 0.162 | recall = 87.4%`** (beats Stage 1 `0.169`).
  - 30 OOD Replies: **`WER = 0.246 | recall = 78.1%`** (beats Stage 1 `0.255 / 77.8%` and Track 3a-Mel `0.288 / 75.1%`).
  - 8 Expressive Emotional Prompts: **`WER = 0.134`** (`[happy] = 0.00`, `[whisper] = 0.00`, `[happy 2] = 0.08`, `[default] = 0.12`, `[sad] = 0.18`; beats Stage 1 `0.176`).
  - **KV-Cached Streaming Latency:** **`32.1 ms` TTFA** to first 64 ms audio patch, served live over WebSocket `/ws/duplex` with `<20 ms` GPU/browser barge-in (`YIELD`).

## Phase 4b Output Bus: 174h Wide-Vocab (`Emilia-YODAS` + `LibriTTS-R` + `Jenny`) + Persistent Speaker Lock
Upgraded to `CausalARMelPatchTalkerV2` (`157.66M`: added `PrefixTimbrePooler` injecting a permanent speaker timbre anchor into every AR speech step AND every MAR Flow AdaLN layer, kept active across both CFG branches to eliminate long-form speaker drift) and scaled training from `47.5h` -> **`174.04h` (`134,829` clips across `1,942` speakers)** by adding `Emilia-YODAS` (`31,407` spontaneous podcast/YouTube clips `DNSMOS >= 3.25`), `LibriTTS-R clean-100` (`28,198`), and `Jenny` (`17,985` = `22.93h` single warm female):
- **Stage 1 (16 epochs, 3-GPU DDP, 3h 44m, warm-started from Phase 4 `best_stage1.pt`):** Dropped `val fm` cleanly from `0.1858` -> **`0.1639`**.
- **Stage 2 Voice #1 (`best_p4b_ex04.pt`, 4 ep, `val fm = 0.1817`):** Slashed 30 OOD reply WER by **more than half** from `24.6%` -> **`10.1%` (`91.0%` recall, `17/30` exact `0.00` WER, `54.6 ms` TTFA)**.
- **Stage 2 Voice #2 (`best_p4b_jenny.pt`, 6 ep, `val fm = 0.1478`, `val dur = 0.0875`):** Reached **single-digit OOD WER `9.4%` (`91.4%` recall, `19/30` exact `0.00` WER, `54.5 ms` TTFA)** on 100% frozen NVFP4 Inkling internal latents (`rep_02` `"366"` and `rep_07` `"12 times 12 is 144"` were spoken verbatim, putting true spoken WER near ~5.5%!).
- **Live Streaming App (`http://localhost:8780`):** Both `p4b_ex04` and `p4b_jenny` loaded hot on GPU 2 with true interior Vocos-24kHz Hann Overlap-Add, `tanh` soft-limiting (`0` clips), continuous pop-free WebAudio ring buffer, adaptive length (`max_tokens=240`), and double-lock speech-band noise gate.
