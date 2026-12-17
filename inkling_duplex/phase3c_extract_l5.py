"""Phase 3c Step 2: Extract Inkling 2 Mini L0+L5 targets for Phase 3c (~37k NEW clips + 4.9k trailing-tone Expresso).

Reuses all 18,000 VA-400K L0+L5 targets directly from `data/phase3b/l5_shards/` (zero recompute, zero extra disk!).
Extracts fresh L0+L5 targets ONLY for:
  1. All NEW Phase 3c clips (`data/phase3c/audio_shards/audio3c_*.pt`: LibriTTS-R + Emilia-YODAS + 1k DSP augs)
  2. All 4,900 Expresso train clips with TRAILING ` [tone: {style}]` (`data/phase3c/expresso_trailing_meta.pt`)

Merges newly seen token embeddings with `data/phase3b/active_embeds_3b.pt` into `data/phase3c/active_embeds_3c.pt`.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
SPACE_ID = 220

PREFIX = (
    "<|message_system|><|content_text|>"
    "You are a helpful voice assistant. Listen to the user's spoken audio and answer concisely in one short sentence."
    "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>User said: \""
)
SUFFIX = "\"<|end_message|><|message_model|><|content_text|>"


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p3b_root = root / "data" / "phase3b"
    p3c_root = root / "data" / "phase3c"
    l5_shard_dir = p3c_root / "l5_shards"
    l5_shard_dir.mkdir(parents=True, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    # 1. Scan Phase 3c audio shards + trailing-tone Expresso meta for exact token_ids
    print("Scanning Phase 3c audio shards + trailing Expresso meta for exact token_ids...", flush=True)
    tok_ids_map: dict[str, list[int]] = {}
    for sp in sorted(glob.glob(str(p3c_root / "audio_shards" / "audio3c_*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, feat in sh.items():
            tok_ids_map[cid] = feat["token_ids"].tolist()
        del sh

    exp_meta_path = p3c_root / "expresso_trailing_meta.pt"
    if exp_meta_path.exists():
        exp_meta = torch.load(str(exp_meta_path), map_location="cpu", weights_only=False)
        for cid, m in exp_meta.items():
            tok_ids_map[cid] = m["token_ids"].tolist()
        print(f"Added {len(exp_meta)} trailing-tone Expresso clips.", flush=True)
        del exp_meta

    print(f"Total Phase 3c L5 extraction targets: {len(tok_ids_map)} clips ({time.time()-t0:.1f}s)", flush=True)

    jobs: list[tuple[str, list[int], int, int]] = []
    sil_ids = pre_ids + [SPACE_ID, SPACE_ID] + suf_ids
    jobs.append(("__silence__", sil_ids, len(pre_ids), len(pre_ids) + 2))

    for cid in sorted(tok_ids_map.keys()):
        body_ids = tok_ids_map[cid]
        if not body_ids:
            continue
        full_ids = pre_ids + body_ids + suf_ids
        jobs.append((cid, full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

    # Seed active_emb_dict from Phase 3b active_embeds_3b.pt
    active_emb_dict: dict[int, torch.Tensor] = {}
    p3b_emb_path = p3b_root / "active_embeds_3b.pt"
    if p3b_emb_path.exists():
        p3b_emb = torch.load(str(p3b_emb_path), map_location="cpu", weights_only=False)
        for tid, vec in zip(p3b_emb["active_ids"].tolist(), p3b_emb["embeds"]):
            active_emb_dict[int(tid)] = vec.clone()
        print(f"Seeded {len(active_emb_dict)} active L0 embeds from Phase 3b.", flush=True)

    chunk_size = 500
    n_chunks = (len(jobs) + chunk_size - 1) // chunk_size

    pending_chunks = []
    for ci in range(n_chunks):
        dst = l5_shard_dir / f"l5_3c_{ci:03d}.pt"
        if dst.exists():
            sh = torch.load(str(dst), map_location="cpu", weights_only=False)
            for d in sh.values():
                for ti, tid in enumerate(d["token_ids"].tolist()):
                    if tid not in active_emb_dict:
                        active_emb_dict[tid] = d["l0"][ti].clone()
            del sh
        else:
            pending_chunks.append(ci)

    print(f"Chunks: {n_chunks} total, {len(pending_chunks)} pending.", flush=True)

    if pending_chunks:
        tmp_dir = Path("/tmp/inkling_p3c_l5_dump")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        queue_file = Path("/tmp/inkling_p3c_queue.json")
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

        for ci in pending_chunks:
            c_start = ci * chunk_size
            chunk = jobs[c_start : c_start + chunk_size]
            for f in tmp_dir.glob("*.pt"):
                f.unlink()
            q_payload = [
                {"key": key, "start": s, "end": e, "prompt_len": len(ids)}
                for key, ids, s, e in chunk
            ]
            queue_file.write_text(json.dumps(q_payload))

            prompts = [{"prompt_token_ids": ids} for _, ids, _, _ in chunk]
            llm.generate(prompts, sp1, use_tqdm=False)

            shard_dict = {}
            missing = []
            for key, _, _, _ in chunk:
                p = tmp_dir / f"{key}.pt"
                if not p.exists():
                    missing.append(key)
                else:
                    d = torch.load(str(p), map_location="cpu", weights_only=False)
                    shard_dict[key] = d
                    for ti, tid in enumerate(d["token_ids"].tolist()):
                        if tid not in active_emb_dict:
                            active_emb_dict[tid] = d["l0"][ti].clone()
            if missing:
                raise RuntimeError(f"Chunk {ci} missing {len(missing)} keys, e.g. {missing[:5]}")

            dst = l5_shard_dir / f"l5_3c_{ci:03d}.pt"
            tmp = dst.with_suffix(".pt.tmp")
            torch.save(shard_dict, str(tmp))
            os.replace(tmp, dst)
            del shard_dict
            if (ci + 1) % 5 == 0 or ci == pending_chunks[-1]:
                print(
                    f"  Chunk {ci:02d}/{n_chunks-1:02d}: saved {len(chunk)} items -> {dst.name} "
                    f"(active_vocab={len(active_emb_dict)}, {time.time()-t0:.1f}s)",
                    flush=True,
                )

        shutil.rmtree(tmp_dir, ignore_errors=True)
        queue_file.unlink(missing_ok=True)

    sorted_tids = sorted(active_emb_dict.keys())
    emb_mat = torch.stack([active_emb_dict[tid] for tid in sorted_tids], dim=0).to(torch.float16)
    emb_dst = p3c_root / "active_embeds_3c.pt"
    emb_tmp = emb_dst.with_suffix(".pt.tmp")
    torch.save({"active_ids": torch.tensor(sorted_tids, dtype=torch.long), "embeds": emb_mat}, str(emb_tmp))
    os.replace(emb_tmp, emb_dst)
    print(
        f"Saved {len(sorted_tids)} unified active L0 embeds -> {emb_dst} ({emb_dst.stat().st_size / 1e6:.1f} MB)",
        flush=True,
    )
    print(f"DONE Phase 3c L0+L5 extraction in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
