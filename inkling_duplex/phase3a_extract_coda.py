"""Phase 3a Step 2: Tone-aware sharded Inkling 2 Mini coda extraction (L18 + L23) on GPU 0+1.

- Reuses all 12,858 LJSpeech + 30 eval coda entries already in `data/phase2b/inkling_coda_v2.pt`!
- Extracts tone-prompted Inkling coda states for all Expresso clips (so emotional tone lives purely inside
  frozen Inkling's L18/L23 hidden states — zero emotion-ID bolt-on!) + LibriTTS-R clips + 8 emotional eval prompts.
- Saves sharded `coda_shard_00.pt .. coda_shard_07.pt` (~800 MB each) + `coda_eval.pt` so 2-GPU DDP ranks
  only load half the shards each (~3.5 GB RAM/rank, zero OOM risk!).
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from inkling_duplex.phase2b_extract_inkling_coda import INK_MODEL, SUFFIX

NUM_SHARDS = 8


def build_tone_prefix(style: str) -> str:
    st = (style or "default").lower().strip()
    if st in ("default", "", "neutral"):
        instr = "Speak the following response clearly."
    else:
        instr = f"Speak the following response clearly in a {st} tone."
    return (
        "<|message_system|><|content_text|>You are a helpful voice assistant.<|end_message|>"
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        f"<|message_user|><|content_text|>{instr}<|end_message|>"
        "<|message_model|><|content_text|>"
    )


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p2b = root / "data" / "phase2b"
    p3a = root / "data" / "phase3a"
    shard_dir = p3a / "coda_shards"
    shard_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p3a / "manifest_3a.json").read_text())
    existing: dict[str, dict] = torch.load(str(p2b / "inkling_coda_v2.pt"), map_location="cpu", weights_only=False)

    # Identify all clips not already in existing coda dict (Expresso + LibriTTS-R + 8 eval_emo)
    todo = [r for r in manifest if r["id"] not in existing]
    print(f"Reusing {len(existing)} existing LJSpeech/eval coda entries; extracting {len(todo)} new tone-aware clips...", flush=True)

    tok = AutoTokenizer.from_pretrained(INK_MODEL)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)
    prefix_cache: dict[str, list[int]] = {}

    def get_pre(style: str) -> list[int]:
        if style not in prefix_cache:
            prefix_cache[style] = tok.encode(build_tone_prefix(style), add_special_tokens=False)
        return prefix_cache[style]

    # Route every clip deterministically to a shard (eval/val clips go into coda_eval.pt too!)
    train_shards: list[dict[str, dict]] = [{} for _ in range(NUM_SHARDS)]
    eval_coda: dict[str, dict] = {}
    id_to_split = {r["id"]: r["split"] for r in manifest}

    # Populate existing clips into shards / eval_coda right away, then free `existing`
    train_idx = 0
    for r in manifest:
        rid = r["id"]
        if rid in existing:
            if r["split"] == "train":
                train_shards[train_idx % NUM_SHARDS][rid] = existing[rid]
                train_idx += 1
            else:
                eval_coda[rid] = existing[rid]
    del existing

    if todo:
        jobs = []
        for r in todo:
            pre_ids = get_pre(r.get("style", "default"))
            body_ids = tok.encode(r["text"], add_special_tokens=False)
            full_ids = pre_ids + body_ids + suf_ids
            jobs.append((r["id"], full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

        tmp_dir = Path("/tmp/inkling_p3a_coda_dump")
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        q_file = Path("/tmp/inkling_p3a_coda_queue.json")
        os.environ["INKLING_CODA_EXTRACT_DIR"] = str(tmp_dir)
        os.environ["INKLING_CODA_QUEUE_FILE"] = str(q_file)

        llm = LLM(
            model=INK_MODEL,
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
        done_new = 0
        for c0 in range(0, len(jobs), chunk_size):
            chunk = jobs[c0 : c0 + chunk_size]
            for f in tmp_dir.glob("*.pt"):
                f.unlink()
            q_file.write_text(
                json.dumps([{"key": k, "start": s, "end": e, "prompt_len": len(ids)} for k, ids, s, e in chunk])
            )
            llm.generate([{"prompt_token_ids": ids} for _, ids, _, _ in chunk], sp1, use_tqdm=False)
            for k, _, _, _ in chunk:
                p = tmp_dir / f"{k}.pt"
                assert p.exists(), f"Missing coda extract for {k}"
                d = torch.load(str(p), map_location="cpu", weights_only=False)
                if id_to_split[k] == "train":
                    train_shards[train_idx % NUM_SHARDS][k] = d
                    train_idx += 1
                else:
                    eval_coda[k] = d
            done_new += len(chunk)
            if done_new % 2000 == 0 or done_new == len(jobs):
                print(f"  Phase 3a coda extracted {done_new}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

        shutil.rmtree(tmp_dir, ignore_errors=True)
        q_file.unlink(missing_ok=True)

    # Save sharded train coda + eval coda atomically
    for si, sd in enumerate(train_shards):
        dst = shard_dir / f"coda_shard_{si:02d}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(sd, str(tmp))
        os.replace(tmp, dst)
        print(f"  Saved {dst.name}: {len(sd)} clips ({dst.stat().st_size/1e6:.1f} MB)", flush=True)

    edst = shard_dir / "coda_eval.pt"
    etmp = edst.with_suffix(".pt.tmp")
    torch.save(eval_coda, str(etmp))
    os.replace(etmp, edst)
    print(f"Saved {edst.name}: {len(eval_coda)} val/eval clips ({edst.stat().st_size/1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
