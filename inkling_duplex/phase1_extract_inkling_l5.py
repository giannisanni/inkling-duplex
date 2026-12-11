"""Extract Inkling 2 Mini L0+L5 targets for all 10,000 Phase 1 clips + export frozen active embed_tokens."""

from __future__ import annotations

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


def export_active_embeddings(active_ids: list[int], out_path: Path) -> None:
    """Load Inkling's frozen embed_tokens + embed_norm from safetensors and save normalized active rows."""
    sf_path = Path(MODEL) / "model-00001-of-00001.safetensors"
    with safe_open(str(sf_path), framework="pt", device="cpu") as f:
        keys = f.keys()
        emb_key = [k for k in keys if k.endswith("embed_tokens.weight")][0]
        norm_keys = [k for k in keys if "embed_norm" in k and k.endswith(".weight")]
        emb = f.get_tensor(emb_key)
        idx = torch.tensor(active_ids, dtype=torch.long)
        sub = emb[idx].float()
        if norm_keys:
            w = f.get_tensor(norm_keys[0]).float()
            # Apply RMSNorm(eps=1e-6) * w matching Inkling2Model.embed_input_ids
            rms = torch.rsqrt(sub.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            sub = sub * rms * w
            print(f"Applied {norm_keys[0]} to {len(active_ids)} active embeddings.", flush=True)
        else:
            print(f"No embed_norm weight found; exported raw {emb_key} for {len(active_ids)} tokens.", flush=True)

    tmp = out_path.with_suffix(".pt.tmp")
    torch.save({"active_ids": idx, "embeds": sub.to(torch.float16)}, str(tmp))
    os.replace(tmp, out_path)
    print(f"Saved active embeddings to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    p1_root = root / "data" / "phase1"
    l5_shard_dir = p1_root / "l5_shards"
    l5_shard_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p1_root / "manifest.json").read_text())
    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    # Collect active vocabulary IDs across all 10k clips (+ SPACE_ID for silence)
    active_set = {SPACE_ID}
    jobs: list[tuple[str, list[int], int, int]] = []
    # First job: silence anchor (2 space tokens)
    sil_ids = pre_ids + [SPACE_ID, SPACE_ID] + suf_ids
    jobs.append(("__silence__", sil_ids, len(pre_ids), len(pre_ids) + 2))

    for row in manifest:
        body_ids = tok.encode(row["text"], add_special_tokens=False)
        active_set.update(body_ids)
        full_ids = pre_ids + body_ids + suf_ids
        jobs.append((row["id"], full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

    active_ids = sorted(active_set)
    print(f"Total jobs: {len(jobs)}, unique active Inkling tokens: {len(active_ids)}", flush=True)
    active_emb_dict: dict[int, torch.Tensor] = {}

    tmp_dir = Path("/tmp/inkling_p1_l5_dump")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    queue_file = Path("/tmp/inkling_p1_queue.json")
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

    # Process in chunks of 500 prompts so vLLM runs with zero per-prompt ZMQ round-trip overhead!
    chunk_size = 500
    for c_start in range(0, len(jobs), chunk_size):
        chunk = jobs[c_start : c_start + chunk_size]
        # Clean tmp_dir for this chunk
        for f in tmp_dir.glob("*.pt"):
            f.unlink()
        q_payload = [
            {"key": key, "start": s, "end": e, "prompt_len": len(ids)}
            for key, ids, s, e in chunk
        ]
        queue_file.write_text(json.dumps(q_payload))

        prompts = [{"prompt_token_ids": ids} for _, ids, _, _ in chunk]
        llm.generate(prompts, sp1, use_tqdm=False)

        # Pack this chunk into one shard file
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
                        active_emb_dict[tid] = d["l0"][ti]
        if missing:
            raise RuntimeError(f"Chunk {c_start} missing {len(missing)} keys, e.g. {missing[:5]}")

        shard_idx = c_start // chunk_size
        dst = l5_shard_dir / f"l5_{shard_idx:03d}.pt"
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(shard_dict, str(tmp))
        os.replace(tmp, dst)
        print(f"  Chunk {shard_idx:02d}: saved {len(shard_dict)} items -> {dst.name} ({time.time()-t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    queue_file.unlink(missing_ok=True)
    # Save exact active L0 embedding table harvested directly from Inkling stack[0]
    sorted_tids = sorted(active_emb_dict.keys())
    emb_mat = torch.stack([active_emb_dict[tid] for tid in sorted_tids], dim=0).to(torch.float16)
    emb_dst = p1_root / "active_embeds.pt"
    emb_tmp = emb_dst.with_suffix(".pt.tmp")
    torch.save({"active_ids": torch.tensor(sorted_tids, dtype=torch.long), "embeds": emb_mat}, str(emb_tmp))
    os.replace(emb_tmp, emb_dst)
    print(f"Saved {len(sorted_tids)} exact active L0 embeds to {emb_dst} ({emb_dst.stat().st_size / 1e6:.1f} MB)", flush=True)
    print(f"DONE extracting all {len(jobs)} Inkling L0+L5 spans in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
