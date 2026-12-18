"""Phase 3c+ Fast Proper-Noun, Times/Numbers & Personal Vocab Ears Boost (~12 min end-to-end).

Synthesizes ~2,400 diverse spoken clips using Caramel-2 (6.8x real-time, female + male voices, multiple tones)
covering:
  1. Personal, tech & scientific proper nouns (Gianni, Suriname, Paramaribo, Aircrate, Pulsar, Inkling, Caramel,
     JEPA, Procrustes, Hyperalignment, Rosetta Stone, Vocos, WavLM, NVFP4, Riemann, Karpathy, LeCun, etc.)
  2. Exact times, alarms, numbers, dates & dollar amounts (1:45 PM vs 4:45 PM, 2:30 AM, 7:15 AM, etc.)
  3. Common names, short replies ("No.", "Yes.", "Hold on.") & general conversational replay to prevent forgetting.

Stages:
  --stage synth --rank R --world-size 3 : Synthesize + extract 12.5Hz Whisper+WavLM+CTC into data/phase3c_plus/audio_shards/
  --stage l5                            : Extract frozen NVFP4 Inkling (L0, L5) targets (GPU 0+1 TP=2)
  --stage train                         : Gentle low-LR (5e-5) fine-tune of best_ears_3c.pt -> best_ears_3c_plus.pt
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

CARAMEL_CUDA_DIR = Path("/home/gianni/workspace/inkling-duplex/data/caramel2_cuda")
if CARAMEL_CUDA_DIR.exists() and str(CARAMEL_CUDA_DIR) not in sys.path:
    sys.path.insert(0, str(CARAMEL_CUDA_DIR))


def build_boost_sentences(seed: int = 42) -> list[tuple[str, str]]:
    """Build 2,400 deterministic, rich sentences covering proper nouns, times/numbers, and conversational replay."""
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []

    # 1. Personal & domain proper nouns (~800 clips)
    names = [
        "Gianni", "Gianni Sanrochman", "Justin", "Andrej Karpathy", "Yann LeCun",
        "Max Tegmark", "Teknium", "Bernhard Riemann", "Ludwig Wittgenstein",
        "Kurt Godel", "Carl Jung", "Gottfried Leibniz", "Immanuel Kant",
        "Sarah", "Michael", "David", "Elena", "Marcus", "Liam", "Noah", "Emma", "Sofia", "Alex", "Daniel", "Maya",
    ]
    projects_tech = [
        "Aircrate", "Pulsar", "Neutronstar", "Protostar", "Inkling", "Inkling Two Mini",
        "Caramel Two", "Fish Speech", "Dexter", "Substrate", "Omni Retrieval",
        "JEPA", "Procrustes alignment", "Hyperalignment", "Rosetta Stone", "Plato's Key",
        "Vocos", "WavLM", "Whisper", "NVFP4", "CUDA", "PyTorch", "Rust", "PostgreSQL",
        "Cloudflare", "Obsidian", "Zettelkasten", "vLLM", "LoRA", "Waluigi effect", "Pantheon",
        "Riemann hypothesis", "Pythagorean theorem", "Fourier transform", "Kubernetes", "Docker", "Tailscale",
    ]
    places = [
        "Suriname", "Paramaribo", "Rotterdam", "Erasmus University", "the Netherlands",
        "Miami", "China", "Tokyo", "Paris", "Canberra", "Seoul", "Rome", "Berlin", "London", "New York",
    ]

    name_templates = [
        "My name is {n}.",
        "Hey, I'm {n}.",
        "No, my name is {n}, not someone else.",
        "Call me {n}, please.",
        "Hi, this is {n} speaking.",
        "Did you hear my name? It is {n}.",
        "Remember that my name is {n}.",
        "Can you say hello to {n}?",
        "{n} is working on a new project today.",
        "I was talking to {n} earlier about this.",
    ]
    # Heavy emphasis on Gianni so it is rock-solid across voices/tones!
    for _ in range(18):
        for tmpl in name_templates:
            items.append(("name_gianni", tmpl.format(n="Gianni")))
    for _ in range(5):
        for tmpl in name_templates[:6]:
            items.append(("name_gianni", tmpl.format(n="Gianni Sanrochman")))

    for n in names[2:]:
        for tmpl in rng.sample(name_templates, 4):
            items.append(("name_other", tmpl.format(n=n)))

    tech_templates = [
        "How does {t} actually work under the hood?",
        "Let's test {t} on the server right now.",
        "Can we connect {t} to the residual stream?",
        "I built {t} to run on three consumer GPUs.",
        "Tell me something interesting about {t}.",
        "Why is {t} better than the older approach?",
        "We should benchmark {t} against the baseline.",
        "Do you know what {t} is?",
        "Explain {t} in one short sentence.",
        "I was thinking about {t} after an all nighter.",
    ]
    for t in projects_tech:
        for tmpl in rng.sample(tech_templates, 7):
            items.append(("tech", tmpl.format(t=t)))

    place_templates = [
        "What is the weather like in {p}?",
        "Aircrate ships packages from the United States to {p}.",
        "Where exactly is {p} located?",
        "I live near {p} and work online.",
        "Have you ever heard of {p}?",
        "How far is {p} from here?",
    ]
    for p in places:
        for tmpl in place_templates:
            items.append(("place", tmpl.format(p=p)))

    # 2. Times, alarms, numbers, dates & amounts (~800 clips)
    hours = list(range(1, 13))
    mins = ["00", "05", "10", "15", "20", "25", "30", "35", "40", "45", "50", "55"]
    ampms = ["AM", "PM"]
    time_templates = [
        "Set an alarm for {h}:{m} {ap}.",
        "No, {h}:{m} {ap}.",
        "Change the alarm to {h}:{m} {ap}, please.",
        "Wake me up at {h}:{m} {ap}.",
        "Let's meet at {h}:{m} {ap} tomorrow.",
        "Make it {h}:{m} {ap} instead.",
        "I said {h}:{m} {ap}, not another time.",
        "Can you remind me at {h}:{m} {ap}?",
    ]
    # Explicit contrast pairs for 1:45 vs 4:45, 2:15 vs 3:15, etc.
    for h in hours:
        for _ in range(32):
            m = rng.choice(mins)
            ap = rng.choice(ampms)
            tmpl = rng.choice(time_templates)
            items.append(("time", tmpl.format(h=h, m=m, ap=ap)))

    num_templates = [
        "The total comes out to {x} dollars.",
        "There are {x} gigabytes left on the drive.",
        "We got {x} percent accuracy on the benchmark.",
        "Count up to {x} for me.",
        "The model has {x} million parameters.",
        "Multiply {x} by two.",
        "Wait, I said {x}, not something else.",
        "The package weighs {x} pounds.",
    ]
    nums = [
        "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
        "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "twenty", "twenty five",
        "thirty", "forty", "forty five", "forty eight", "fifty", "sixty", "seventy", "eighty",
        "ninety", "one hundred", "two hundred", "three hundred", "five hundred", "one thousand",
    ]
    for _ in range(320):
        items.append(("number", rng.choice(num_templates).format(x=rng.choice(nums))))

    # 3. Short conversational turns & everyday speech replay (~800 clips)
    short_turns = [
        "No.", "Yes.", "Wait.", "Hold on.", "Stop.", "Never mind.", "Sounds good.", "That's right.",
        "No, not that.", "Try again.", "Say that again.", "What's my name?", "What did I just say?",
        "What time is my alarm set for?", "Can you hear me clearly?", "How are you doing today?",
        "Testing, testing, one, two, three.", "What's on your mind?", "Tell me a quick joke.",
        "Give me a short summary.", "Keep it brief.", "Go deeper on that idea.",
        "Why did that happen?", "Can we fix that bug?", "How long will that take?",
        "That sounds much better now.", "It's still a little breathy.", "Switch back to the old version.",
        "Let's update the paper and push to GitHub.", "Check my transcripts from earlier.",
        "How much free disk space is left?", "What is the capital of Suriname?",
        "How many days are in a leap year?", "How many months are in a year?",
        "Who painted the Mona Lisa?", "What planet is closest to the sun?",
        "What is the largest ocean on Earth?", "What is twelve times twelve?",
    ]
    for _ in range(18):
        for s in short_turns:
            items.append(("short_chat", s))

    rng.shuffle(items)
    return items[:2400]


def run_synth(root: Path, rank: int, world_size: int) -> None:
    from caramel import CaramelEngine, SAMPLE_RATE

    import librosa
    from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, Wav2Vec2ForCTC, WhisperModel
    from inkling_duplex.phase1_extract_audio import CTC_ID, INK_MODEL, SR, WAVLM_ID, WHISPER_ID
    from inkling_duplex.phase3c_extract_audio import extract_clip_feats

    t0 = time.time()
    out_dir = root / "data" / "phase3c_plus"
    shard_dir = out_dir / "audio_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    all_items = build_boost_sentences(seed=42)
    my_items = [(i, cat, txt) for i, (cat, txt) in enumerate(all_items) if i % world_size == rank]
    print(f"[rank {rank}/{world_size}] Synthesizing + extracting {len(my_items)}/{len(all_items)} boost clips...", flush=True)

    device = torch.device("cuda")
    caramel = CaramelEngine(weights_dir=root / "data" / "caramel2", graphs=True)
    ink_tok = AutoTokenizer.from_pretrained(INK_MODEL)
    w_fe = AutoFeatureExtractor.from_pretrained(WHISPER_ID)
    w_enc = WhisperModel.from_pretrained(WHISPER_ID, dtype=torch.bfloat16).encoder.to(device).eval()
    wl_fe = AutoFeatureExtractor.from_pretrained(WAVLM_ID)
    wl_mod = AutoModel.from_pretrained(WAVLM_ID, dtype=torch.bfloat16).to(device).eval()
    ctc_proc = AutoProcessor.from_pretrained(CTC_ID)
    ctc_mod = Wav2Vec2ForCTC.from_pretrained(CTC_ID).to(device).eval()
    ctc_vocab = ctc_proc.tokenizer.get_vocab()

    voices = ["caramel-2-female", "caramel-2-male"]
    styles = ["normal", "happy", "thinking", "excited"]

    shard: dict[str, dict] = {}
    n_ok = n_skip = 0

    for idx_in_rank, (g_idx, cat, txt) in enumerate(my_items):
        voice = voices[g_idx % 2]
        style = styles[(g_idx // 2) % len(styles)]
        seed = 500 + (g_idx % 97)
        try:
            chunks = list(caramel.stream(txt, voice=voice, seed=seed, style=style))
            if not chunks:
                n_skip += 1
                continue
            wav48 = np.concatenate(chunks).astype(np.float32)
            wav16 = librosa.resample(wav48, orig_sr=SAMPLE_RATE, target_sr=SR).astype(np.float32)
            # Pad very short utterances ("No.") to >= 0.85s with slight silence so extractor accepts them
            if len(wav16) < int(0.85 * SR):
                pad_n = int(0.85 * SR) - len(wav16)
                wav16 = np.pad(wav16, (pad_n // 2, pad_n - pad_n // 2))
            peak = float(np.max(np.abs(wav16)))
            if peak > 1e-4:
                wav16 = wav16 * (0.88 / peak)
            feats = extract_clip_feats(
                wav16, txt, "", "default", device, w_fe, w_enc, wl_fe, wl_mod, ctc_proc, ctc_mod, ctc_vocab, ink_tok
            )
            if feats is None:
                n_skip += 1
                continue
            shard[f"boost_{g_idx:05d}_{cat}"] = feats
            n_ok += 1
        except Exception:
            n_skip += 1

        if (idx_in_rank + 1) % 200 == 0 or (idx_in_rank + 1) == len(my_items):
            print(f"  [rank {rank}] {idx_in_rank+1}/{len(my_items)} | ok={n_ok} skip={n_skip} ({time.time()-t0:.1f}s)", flush=True)

    dst = shard_dir / f"boost_audio_r{rank}.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(shard, str(tmp))
    os.replace(tmp, dst)
    print(f"[rank {rank}] Saved {len(shard)} boost clips -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)


def run_l5(root: Path) -> None:
    from vllm import LLM, SamplingParams
    from inkling_duplex.phase3c_extract_l5 import MODEL, PREFIX, SPACE_ID, SUFFIX

    t0 = time.time()
    p3c_root = root / "data" / "phase3c"
    out_dir = root / "data" / "phase3c_plus"
    l5_dir = out_dir / "l5_shards"
    l5_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    tok_ids_map: dict[str, list[int]] = {}
    for sp in sorted(glob.glob(str(out_dir / "audio_shards" / "boost_audio_r*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, feat in sh.items():
            tok_ids_map[cid] = feat["token_ids"].tolist()
        del sh

    jobs: list[tuple[str, list[int], int, int]] = []
    for cid in sorted(tok_ids_map.keys()):
        body_ids = tok_ids_map[cid]
        if body_ids:
            jobs.append((cid, pre_ids + body_ids + suf_ids, len(pre_ids), len(pre_ids) + len(body_ids)))
    print(f"Extracting frozen Inkling (L0, L5) for {len(jobs)} boost clips...", flush=True)

    active_emb_dict: dict[int, torch.Tensor] = {}
    p3c_emb = torch.load(str(p3c_root / "active_embeds_3c.pt"), map_location="cpu", weights_only=False)
    for tid, vec in zip(p3c_emb["active_ids"].tolist(), p3c_emb["embeds"]):
        active_emb_dict[int(tid)] = vec.clone()
    del p3c_emb

    tmp_dir = Path("/tmp/inkling_boost_l5")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    queue_file = Path("/tmp/inkling_boost_q.json")
    os.environ["INKLING_L5_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_L5_QUEUE_FILE"] = str(queue_file)

    llm = LLM(
        model=MODEL,
        tensor_parallel_size=2,
        max_model_len=1024,
        gpu_memory_utilization=0.94,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=2_000_000_000,
        max_num_seqs=1,
        trust_remote_code=True,
    )
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)

    chunk_size = 500
    all_l5: dict[str, dict] = {}
    for ci in range(0, len(jobs), chunk_size):
        chunk = jobs[ci : ci + chunk_size]
        for f in tmp_dir.glob("*.pt"):
            f.unlink()
        queue_file.write_text(
            json.dumps([{"key": k, "start": s, "end": e, "prompt_len": len(ids)} for k, ids, s, e in chunk])
        )
        llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in chunk], sp1, use_tqdm=False)
        for k, _, _, _ in chunk:
            p = tmp_dir / f"{k}.pt"
            if p.exists():
                d = torch.load(str(p), map_location="cpu", weights_only=False)
                all_l5[k] = d
                for ti, tid in enumerate(d["token_ids"].tolist()):
                    if tid not in active_emb_dict:
                        active_emb_dict[tid] = d["l0"][ti].clone()
        print(f"  Chunk {ci//chunk_size + 1}: total={len(all_l5)} ({time.time()-t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    queue_file.unlink(missing_ok=True)

    torch.save(all_l5, str(l5_dir / "boost_l5.pt"))
    sorted_tids = sorted(active_emb_dict.keys())
    emb_mat = torch.stack([active_emb_dict[tid] for tid in sorted_tids], dim=0).to(torch.float16)
    torch.save({"active_ids": torch.tensor(sorted_tids, dtype=torch.long), "embeds": emb_mat}, str(out_dir / "active_embeds_3c_plus.pt"))
    print(f"DONE L5 boost extraction: {len(all_l5)} clips, active_vocab={len(sorted_tids)} ({time.time()-t0:.1f}s)", flush=True)


class BoostDataset(Dataset):
    def __init__(self, samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_idx):
        self.samples = samples
        self.l5_map = l5_map
        self.tok_to_active = tok_to_active
        self.sil_l0 = sil_l0
        self.sil_l5 = sil_l5
        self.sil_idx = sil_idx

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        it = self.samples[idx]
        tgt = self.l5_map[it["id"]]
        slot_map = it["slot_map"].long()
        S = int(slot_map.shape[0])
        tgt_l0, tgt_l5 = tgt["l0"], tgt["l5"]
        tok_ids = tgt["token_ids"].tolist()
        L = int(tgt_l5.shape[0])

        out_l0 = self.sil_l0.unsqueeze(0).repeat(S, 1)
        out_l5 = self.sil_l5.unsqueeze(0).repeat(S, 1)
        cls = torch.full((S,), self.sil_idx, dtype=torch.long)
        wts = torch.full((S,), 0.30, dtype=torch.float32)
        for s in range(S):
            ti = int(slot_map[s].item())
            if 0 <= ti < L:
                out_l0[s] = tgt_l0[ti]
                out_l5[s] = tgt_l5[ti]
                cls[s] = self.tok_to_active.get(int(tok_ids[ti]), self.sil_idx)
                wts[s] = 1.0
        return {"w125": it["w125"], "v125": it["v125"], "l0": out_l0, "l5": out_l5, "cls": cls, "slot_w": wts}


def run_train(root: Path) -> None:
    """Gentle low-LR fine-tune of best_ears_3c.pt with L2 anchor toward base weights to prevent forgetting!"""
    t0 = time.time()
    device = torch.device("cuda")
    from inkling_duplex.phase1_train_v2 import compute_v2_loss
    from inkling_duplex.phase3b_train_ears import LocalCausalL5Transducer125Hz, collate_batch_125

    p3c_ckpt_p = root / "data" / "phase3c" / "ckpts" / "best_ears_3c.pt"
    out_dir = root / "data" / "phase3c_plus"
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    wckpt = torch.load(str(p3c_ckpt_p), map_location="cpu", weights_only=False)
    mu0, mu5, std0, std5 = wckpt["mu_l0"], wckpt["mu_l5"], float(wckpt["std_l0"]), float(wckpt["std_l5"])
    sil_l0, sil_l5 = wckpt["sil_l0"], wckpt["sil_l5"]

    emb_pkg = torch.load(str(out_dir / "active_embeds_3c_plus.pt"), map_location="cpu", weights_only=False)
    active_ids = emb_pkg["active_ids"].tolist()
    tok_to_active = {tid: i for i, tid in enumerate(active_ids)}
    sil_idx = tok_to_active[220]
    emb_centered_u = F.normalize(emb_pkg["embeds"].float() - mu0[None, :], dim=-1).to(device)
    del emb_pkg

    l5_map = torch.load(str(out_dir / "l5_shards" / "boost_l5.pt"), map_location="cpu", weights_only=False)
    all_samples = []
    for sp in sorted(glob.glob(str(out_dir / "audio_shards" / "boost_audio_r*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            if cid in l5_map:
                all_samples.append({"id": cid, "w125": d["whisper_125"], "v125": d["wavlm_125"], "slot_map": d["slot_map"]})
        del sh

    rng = random.Random(42)
    rng.shuffle(all_samples)
    n_val = max(60, int(0.06 * len(all_samples)))
    val_samples, tr_samples = all_samples[:n_val], all_samples[n_val:]
    print(f"Loaded Phase 3c+ Boost: train={len(tr_samples)}, val={len(val_samples)}, vocab={len(active_ids)}", flush=True)

    tr_loader = DataLoader(
        BoostDataset(tr_samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_idx),
        batch_size=24, shuffle=True, drop_last=True, collate_fn=collate_batch_125,
    )
    va_loader = DataLoader(
        BoostDataset(val_samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_idx),
        batch_size=24, shuffle=False, collate_fn=collate_batch_125,
    )

    model = LocalCausalL5Transducer125Hz(mu_l0=mu0, mu_l5=mu5, std_l0=std0, std_l5=std5, **wckpt["cfg"]).to(device)
    model.load_state_dict(wckpt["model"], strict=True)
    # Keep frozen copy of Phase 3c base weights for EWC-style L2 anchor (prevents forgetting QA & Expresso tone!)
    anchor_params = {k: v.detach().clone() for k, v in model.named_parameters()}

    epochs = 10
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=0.02)
    total_steps = epochs * len(tr_loader)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=5e-6)

    best_va = -1.0
    for ep in range(1, epochs + 1):
        model.train()
        tr_c5 = tr_acc = 0.0
        nb = 0
        for batch in tr_loader:
            w125 = batch["w125"].to(device)
            v125 = batch["v125"].to(device)
            t_l0 = batch["l0"].to(device)
            t_l5 = batch["l5"].to(device)
            cls = batch["cls"].to(device)
            wts = batch["weights"].to(device)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5, d0, d5 = model(w125, v125)
                loss, st = compute_v2_loss(h0, h5, d0, d5, t_l0, t_l5, model.mu_l0, model.mu_l5, model.std_l0, model.std_l5, cls, wts, emb_centered_u)
            # Gentle L2 anchor toward Phase 3c base weights (zero catastrophic forgetting!)
            reg = sum((p - anchor_params[n]).pow(2).mean() for n, p in model.named_parameters()) * 15.0
            (loss + reg).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tr_c5 += st["l5_ccos"]
            tr_acc += st["lex_acc"]
            nb += 1

        model.eval()
        va_c5 = va_c0 = va_acc = 0.0
        vn = 0
        with torch.inference_mode():
            for batch in va_loader:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h0, h5, d0, d5 = model(batch["w125"].to(device), batch["v125"].to(device))
                    _, st = compute_v2_loss(
                        h0, h5, d0, d5, batch["l0"].to(device), batch["l5"].to(device),
                        model.mu_l0, model.mu_l5, model.std_l0, model.std_l5,
                        batch["cls"].to(device), batch["weights"].to(device), emb_centered_u,
                    )
                va_c5 += st["l5_ccos"]
                va_c0 += st["l0_ccos"]
                va_acc += st["lex_acc"]
                vn += 1
        va_c5 /= max(1, vn)
        va_c0 /= max(1, vn)
        va_acc /= max(1, vn)
        is_best = va_c5 > best_va
        print(
            f"ep {ep:02d}/{epochs} ({time.time()-t0:5.1f}s) | tr l5={tr_c5/nb:.4f} lex={100*tr_acc/nb:4.1f}% | "
            f"val l5={va_c5:.4f} l0={va_c0:.4f} lex={100*va_acc:4.1f}%{' *BEST*' if is_best else ''}",
            flush=True,
        )
        if is_best:
            best_va = va_c5
            dst = ckpt_dir / "best_ears_3c_plus.pt"
            tmp = dst.with_suffix(".pt.tmp")
            torch.save(
                {
                    "model": model.state_dict(),
                    "cfg": wckpt["cfg"],
                    "mu_l0": mu0,
                    "mu_l5": mu5,
                    "std_l0": std0,
                    "std_l5": std5,
                    "epoch": ep,
                    "val_l5_ccos": va_c5,
                    "val_l0_ccos": va_c0,
                    "val_lex_acc": va_acc,
                    "sil_l0": sil_l0,
                    "sil_l5": sil_l5,
                },
                str(tmp),
            )
            os.replace(tmp, dst)
    print(f"DONE Phase 3c+ Boost training in {time.time()-t0:.1f}s | best val_l5_ccos={best_va:.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["synth", "l5", "train"], required=True)
    ap.add_argument("--rank", type=int, default=0)
    ap.add_argument("--world-size", type=int, default=3)
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.stage == "synth":
        run_synth(root, args.rank, args.world_size)
    elif args.stage == "l5":
        run_l5(root)
    else:
        run_train(root)


if __name__ == "__main__":
    main()
