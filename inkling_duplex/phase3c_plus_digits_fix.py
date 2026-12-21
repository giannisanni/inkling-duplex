"""Surgical digit/time alignment fix for Phase 3c+ Ears.

Fixes the CTC alignment bug where numeric strings like '1:45' were stripped by [^A-Z']
by verbalizing all times ('one forty five PM') and numbers ('sixty four milliseconds',
'twenty three minutes') so wav2vec2 CTC aligns every spoken number token cleanly.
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
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

CARAMEL_CUDA_DIR = Path("/home/gianni/workspace/inkling-duplex/data/caramel2_cuda")
if CARAMEL_CUDA_DIR.exists() and str(CARAMEL_CUDA_DIR) not in sys.path:
    sys.path.insert(0, str(CARAMEL_CUDA_DIR))

ONES = [
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine",
    "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen",
    "seventeen", "eighteen", "nineteen",
]
TENS = ["", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety"]


def num_to_words(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        t, o = divmod(n, 10)
        return TENS[t] if o == 0 else f"{TENS[t]} {ONES[o]}"
    h, rem = divmod(n, 100)
    return f"{ONES[h]} hundred" if rem == 0 else f"{ONES[h]} hundred {num_to_words(rem)}"


def time_to_words(h: int, m: int, ap: str) -> str:
    hw = num_to_words(h)
    if m == 0:
        return f"{hw} {ap}"
    if m < 10:
        return f"{hw} oh {ONES[m]} {ap}"
    return f"{hw} {num_to_words(m)} {ap}"


def build_digit_fix_sentences(seed: int = 123) -> list[tuple[str, str]]:
    rng = random.Random(seed)
    items: list[tuple[str, str]] = []

    hours = list(range(1, 13))
    mins = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55]
    ampms = ["AM", "PM"]
    time_tmpls = [
        "Set an alarm for {t}.",
        "Change my alarm to {t}, please.",
        "Wake me up at {t} tomorrow.",
        "Remind me at {t} tonight.",
        "No, make it {t} instead.",
        "Move the meeting to {t}.",
        "Confirm the exact time: {t}.",
        "I said {t}, not another time.",
    ]
    # Cover every hour + common minute cleanly (~380 clips)
    for h in hours:
        for _ in range(30):
            m = rng.choice(mins)
            ap = rng.choice(ampms)
            t = time_to_words(h, m, ap)
            items.append(("time_words", rng.choice(time_tmpls).format(t=t)))

    # Numbers 1..99 across minutes, milliseconds, seconds, dollars, percent (~220 clips)
    num_tmpls = [
        "Set a timer for {x} minutes.",
        "Each audio patch is {x} milliseconds long.",
        "Wait for {x} seconds and check again.",
        "The total comes out to {x} dollars.",
        "We reached {x} percent accuracy on the benchmark.",
        "How many minutes? I said {x} minutes.",
        "How many milliseconds? Exactly {x} milliseconds.",
        "Count to {x} for me.",
    ]
    for _ in range(220):
        n = rng.randint(1, 99)
        items.append(("num_words", rng.choice(num_tmpls).format(x=num_to_words(n))))

    rng.shuffle(items)
    return items


def run_synth(root: Path) -> None:
    import librosa
    from transformers import AutoFeatureExtractor, AutoModel, AutoProcessor, Wav2Vec2ForCTC, WhisperModel
    from inkling_duplex.caramel_engine import Caramel2DualEngine
    from inkling_duplex.phase1_extract_audio import CTC_ID, INK_MODEL, SR, WAVLM_ID, WHISPER_ID
    from inkling_duplex.phase3c_extract_audio import extract_clip_feats

    t0 = time.time()
    out_dir = root / "data" / "phase3c_plus"
    shard_dir = out_dir / "audio_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    items = build_digit_fix_sentences(seed=123)
    print(f"Synthesizing + extracting {len(items)} verbalized time/number clips on GPU...", flush=True)

    device = torch.device("cuda")
    caramel = Caramel2DualEngine(root / "data" / "caramel2", rosetta_ckpt=None, device="cuda", graphs=True)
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
    for idx, (cat, txt) in enumerate(items):
        voice = voices[idx % 2]
        style = styles[(idx // 2) % len(styles)]
        try:
            chunks = list(caramel.stream_text(txt, voice=voice, tone_style=style, steps=7, out_sr=SR))
            if not chunks:
                n_skip += 1
                continue
            wav16 = np.concatenate(chunks).astype(np.float32)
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
            shard[f"digitfix_{idx:05d}_{cat}"] = feats
            n_ok += 1
        except Exception:
            n_skip += 1
        if (idx + 1) % 100 == 0 or (idx + 1) == len(items):
            print(f"  {idx+1}/{len(items)} | ok={n_ok} skip={n_skip} ({time.time()-t0:.1f}s)", flush=True)

    dst = shard_dir / "boost_audio_digits.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(shard, str(tmp))
    os.replace(tmp, dst)
    print(f"Saved {len(shard)} verbalized time/number clips -> {dst.name} ({dst.stat().st_size/1e6:.1f} MB, {time.time()-t0:.1f}s)", flush=True)


def run_l5_merge(root: Path) -> None:
    from vllm import LLM, SamplingParams
    from inkling_duplex.phase3c_extract_l5 import MODEL, PREFIX, SUFFIX

    t0 = time.time()
    out_dir = root / "data" / "phase3c_plus"
    sh = torch.load(str(out_dir / "audio_shards" / "boost_audio_digits.pt"), map_location="cpu", weights_only=False)
    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    jobs = []
    for cid in sorted(sh.keys()):
        body_ids = sh[cid]["token_ids"].tolist()
        if body_ids:
            jobs.append((cid, pre_ids + body_ids + suf_ids, len(pre_ids), len(pre_ids) + len(body_ids)))
    del sh
    print(f"Extracting frozen Inkling (L0, L5) for {len(jobs)} verbalized time/number clips...", flush=True)

    emb_pkg = torch.load(str(out_dir / "active_embeds_3c_plus.pt"), map_location="cpu", weights_only=False)
    active_emb_dict = {int(tid): vec.clone() for tid, vec in zip(emb_pkg["active_ids"].tolist(), emb_pkg["embeds"])}
    del emb_pkg

    tmp_dir = Path("/tmp/inkling_digitfix_l5")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    queue_file = Path("/tmp/inkling_digitfix_q.json")
    os.environ["INKLING_L5_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_L5_QUEUE_FILE"] = str(queue_file)

    llm = LLM(
        model=MODEL, tensor_parallel_size=2, max_model_len=1024, gpu_memory_utilization=0.94,
        enforce_eager=True, enable_prefix_caching=False, max_num_batched_tokens=1024,
        kv_cache_memory_bytes=2_000_000_000, max_num_seqs=1, trust_remote_code=True,
    )
    sp1 = SamplingParams(max_tokens=1, temperature=0.0)

    all_l5 = torch.load(str(out_dir / "l5_shards" / "boost_l5.pt"), map_location="cpu", weights_only=False)
    for ci in range(0, len(jobs), 300):
        chunk = jobs[ci : ci + 300]
        for f in tmp_dir.glob("*.pt"):
            f.unlink()
        queue_file.write_text(json.dumps([{"key": k, "start": s, "end": e, "prompt_len": len(ids)} for k, ids, s, e in chunk]))
        llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in chunk], sp1, use_tqdm=False)
        for k, _, _, _ in chunk:
            p = tmp_dir / f"{k}.pt"
            if p.exists():
                d = torch.load(str(p), map_location="cpu", weights_only=False)
                all_l5[k] = d
                for ti, tid in enumerate(d["token_ids"].tolist()):
                    if tid not in active_emb_dict:
                        active_emb_dict[tid] = d["l0"][ti].clone()

    shutil.rmtree(tmp_dir, ignore_errors=True)
    queue_file.unlink(missing_ok=True)

    torch.save(all_l5, str(out_dir / "l5_shards" / "boost_l5.pt"))
    sorted_tids = sorted(active_emb_dict.keys())
    emb_mat = torch.stack([active_emb_dict[tid] for tid in sorted_tids], dim=0).to(torch.float16)
    torch.save({"active_ids": torch.tensor(sorted_tids, dtype=torch.long), "embeds": emb_mat}, str(out_dir / "active_embeds_3c_plus.pt"))
    print(f"DONE L5 merge: total={len(all_l5)} clips, vocab={len(sorted_tids)} ({time.time()-t0:.1f}s)", flush=True)


def run_train_all(root: Path) -> None:
    """Re-run anchored Phase 3c+ training across ALL boost shards (proper nouns + verbalized times/numbers)."""
    from inkling_duplex.phase1_train_v2 import compute_v2_loss
    from inkling_duplex.phase3b_train_ears import LocalCausalL5Transducer125Hz, collate_batch_125
    from inkling_duplex.phase3c_plus_boost import BoostDataset

    t0 = time.time()
    device = torch.device("cuda")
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
    for sp in sorted(glob.glob(str(out_dir / "audio_shards" / "boost_audio_*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            # Skip the old broken digit clips that had stripped numbers!
            if cid.endswith("_time"):
                continue
            if cid in l5_map:
                all_samples.append({"id": cid, "w125": d["whisper_125"], "v125": d["wavlm_125"], "slot_map": d["slot_map"]})
        del sh

    rng = random.Random(42)
    rng.shuffle(all_samples)
    n_val = max(80, int(0.06 * len(all_samples)))
    val_samples, tr_samples = all_samples[:n_val], all_samples[n_val:]
    print(f"Loaded Phase 3c+ (with fixed digits): train={len(tr_samples)}, val={len(val_samples)}, vocab={len(active_ids)}", flush=True)

    tr_loader = DataLoader(BoostDataset(tr_samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_idx), batch_size=24, shuffle=True, drop_last=True, collate_fn=collate_batch_125)
    va_loader = DataLoader(BoostDataset(val_samples, l5_map, tok_to_active, sil_l0, sil_l5, sil_idx), batch_size=24, shuffle=False, collate_fn=collate_batch_125)

    model = LocalCausalL5Transducer125Hz(mu_l0=mu0, mu_l5=mu5, std_l0=std0, std_l5=std5, **wckpt["cfg"]).to(device)
    model.load_state_dict(wckpt["model"])
    anchor = {k: v.detach().clone().to(device) for k, v in model.named_parameters() if v.requires_grad}

    epochs = 10
    opt = torch.optim.AdamW(model.parameters(), lr=6e-5, weight_decay=1e-2)
    total_steps = max(1, epochs * len(tr_loader))
    best_val = -1.0
    step = 0

    for ep in range(1, epochs + 1):
        model.train()
        tr_l5_sum = tr_lex_sum = 0.0
        n_tr = 0
        for batch in tr_loader:
            w125 = batch["w125"].to(device)
            v125 = batch["v125"].to(device)
            t_l0 = batch["l0"].to(device)
            t_l5 = batch["l5"].to(device)
            cls = batch["cls"].to(device)
            wts = batch["weights"].to(device)
            step += 1
            lr = 6e-5 * 0.5 * (1.0 + math.cos(math.pi * step / total_steps))
            for pg in opt.param_groups:
                pg["lr"] = max(5e-6, lr)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h0, h5, d0, d5 = model(w125, v125)
                loss, metrics = compute_v2_loss(h0, h5, d0, d5, t_l0, t_l5, model.mu_l0, model.mu_l5, model.std_l0, model.std_l5, cls, wts, emb_centered_u)
            l2_anc = sum(((p - anchor[name]) ** 2).mean() for name, p in model.named_parameters() if name in anchor) * 15.0
            (loss + l2_anc).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_l5_sum += metrics["l5_ccos"]
            tr_lex_sum += metrics["lex_acc"]
            n_tr += 1

        model.eval()
        va_l5_sum = va_l0_sum = va_lex_sum = 0.0
        n_va = 0
        with torch.inference_mode():
            for batch in va_loader:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h0, h5, d0, d5 = model(batch["w125"].to(device), batch["v125"].to(device))
                    _, metrics = compute_v2_loss(
                        h0, h5, d0, d5, batch["l0"].to(device), batch["l5"].to(device),
                        model.mu_l0, model.mu_l5, model.std_l0, model.std_l5,
                        batch["cls"].to(device), batch["weights"].to(device), emb_centered_u,
                    )
                va_l5_sum += metrics["l5_ccos"]
                va_l0_sum += metrics["l0_ccos"]
                va_lex_sum += metrics["lex_acc"]
                n_va += 1

        va_l5 = va_l5_sum / max(1, n_va)
        va_l0 = va_l0_sum / max(1, n_va)
        va_lex = va_lex_sum / max(1, n_va)
        mark = ""
        if va_l5 > best_val:
            best_val = va_l5
            torch.save({
                "model": model.state_dict(), "cfg": wckpt["cfg"],
                "mu_l0": mu0, "mu_l5": mu5, "std_l0": std0, "std_l5": std5,
                "sil_l0": sil_l0, "sil_l5": sil_l5,
                "epoch": ep, "val_l5_ccos": va_l5, "val_l0_ccos": va_l0, "val_lex_acc": va_lex,
            }, str(ckpt_dir / "best_ears_3c_plus.pt"))
            mark = " *BEST*"
        print(f"ep {ep:02d}/{epochs} ({time.time()-t0:5.1f}s) | tr l5={tr_l5_sum/max(1,n_tr):.4f} lex={100*tr_lex_sum/max(1,n_tr):.1f}% | val l5={va_l5:.4f} l0={va_l0:.4f} lex={100*va_lex:.1f}%{mark}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["synth", "l5", "train"])
    args = ap.parse_args()
    root = Path(__file__).resolve().parent.parent
    if args.stage == "synth":
        run_synth(root)
    elif args.stage == "l5":
        run_l5_merge(root)
    else:
        run_train_all(root)


if __name__ == "__main__":
    main()
