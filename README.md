# inkling-duplex

Full-duplex conversational speech on a **100% frozen NVFP4-quantized LLM** (`Inkling-2-Mini-Unbound-v3.1`, `d=2304`) via dual mid-layer latent buses (`L0+L5` input ears, `L0+L18+L23` output voice) with **zero backbone weight updates** and **zero text crossing either sensory boundary**.

- **Paper (PDF):** https://giannisan.com/papers/inkling-duplex.pdf ([LaTeX source](paper/inkling-duplex.tex))
- **Checkpoints (Hugging Face):** `giannisan/inkling-duplex` (5 modular sensory checkpoints, ~2.45 GB total)

## Headline Results (100% Frozen NVFP4 Inkling, Zero Text)

### Input Bus (`LocalCausalL5Transducer125Hz`, 44.9M, 6.25 Hz / 160 ms slots)
- **60 Unseen Spoken QA (`L0+L5`):** `70.0%` (`42/60`, vs `8.3%` Phase 0 linear, `1.7%` shuffled, `0.0%` zero bus)
- **60 Unseen Spoken QA (`L5`-only):** `60.0%` (`36/60`)
- **Acoustic Minimal Pairs:** `100.0%` pitch, `94.0%` reverb, `90.0%` burst count
- **Zero-Shot Temporal Order:** `77.5%` trial (`55.0%` pair)
- **210 Zero-Shot Expresso 7-Way Tone:** `33.3%` vs `14.8%` shuffled (`confused 80%`, `laughing 40%`)

### Output Bus (`CausalARMelPatchTalkerV2`, 157.7M, 64 ms Log-Mel Patches + `Vocos-24kHz`)
- **Phase 4b Jenny (`174h` Stage 1 + `23h` Stage 2):** **`9.4%` OOD WER** (`91.4%` recall, `19/30` exact `0.00` WER, ~5.5% after digit normalization, `54.5 ms` patch TTFA)
- **Phase 4b Expresso `ex04` (`174h` Stage 1 + `ex04` Stage 2):** **`10.1%` OOD WER** (`91.0%` recall, `17/30` exact `0.00` WER, `54.6 ms` patch TTFA)
- **Phase 3a-AR VibeVoice (`51h`, 7.5 Hz sigma-VAE):** `16.1%` OOD WER, `7.6%` held-out Expresso val, `5/5` exact `0.00` emotional prompts purely from frozen Inkling `L18+L23`
- **Shuffled-coda controls:** `98.8%` to `119.6%` WER across all tracks

### Live Streaming Full-Duplex App (3x 16 GB Consumer GPUs)
- GPU 0+1 (`2x RTX 5060 Ti 16 GB`): `inkling_duplex/duplex_brain_worker.py` (Frozen NVFP4 Inkling TP=2, `Thinking effort level: 0`, Sentence-1 overlapped NDJSON streaming)
- GPU 2 (`RTX 4060 Ti 16 GB`): `inkling_duplex/duplex_server.py` (Ears + 6 hot voice ports + interior Vocos-24kHz Hann OLA + async post-turn diagnostic shadow logger, `5.62 GB` VRAM)
- Live real 45-word mic turn first-audio latency: **`1,260 ms` server E2E** (`177 ms` voice TTFA, `<20 ms` barge-in `YIELD`)

## Layout
- `inkling_duplex/` - Training, extraction, evaluation, and live streaming server scripts across Phases 0 through 4b
- `data/*.json` - Exact evaluation reports from every phase (`phase0` through `phase4b`)
- `docs/phase2_ablation_notes.md` - Complete ablation log and physics diagnostics
- `paper/` - Publication LaTeX source, vector SVG/PDF figures, and compiled PDF
- `samples/phase4b_jenny/`, `samples/phase4b_ex04/` - Held-out OOD 30-reply synthesis WAVs
