"""30-second Oracle Pacing Gate: verifies how Inkling reads 1:1, 6.25 Hz (2x repeat), and 12.5 Hz (3x repeat) L0+L5 streams."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
SPACE_ID = 220  # plain space token " "

PREFIX = (
    "<|message_system|><|content_text|>"
    "You are a helpful voice assistant. Listen to the user's spoken audio and answer concisely in one short sentence."
    "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>User said: \""
)
SUFFIX = "\"<|end_message|><|message_model|><|content_text|>"


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()


def match_any(output: str, accepted: list[str]) -> bool:
    norm_out = " " + norm_text(output) + " "
    raw_low = output.lower()
    for ans in accepted:
        a = ans.lower()
        if a in raw_low or (" " + norm_text(a) + " ") in norm_out:
            return True
    return False


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    qa_items = json.loads((root / "data" / "phase0_mac" / "qa_manifest.json").read_text())[:30]

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)
    assert tok.decode([SPACE_ID]) == " ", f"Expected space for id {SPACE_ID}, got {tok.decode([SPACE_ID])!r}"

    tmp_dir = Path("/tmp/inkling_pacing_dump")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    meta_file = Path("/tmp/inkling_pacing_meta.json")
    patch_file = Path("/tmp/inkling_pacing_patch.pt")
    patch_file.unlink(missing_ok=True)

    os.environ["INKLING_L5_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_L5_META_FILE"] = str(meta_file)
    os.environ["INKLING_L5_PATCH_FILE"] = str(patch_file)
    os.environ["INKLING_L5_VERIFY_NOOP"] = "1"

    t0 = time.time()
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
    sp = SamplingParams(max_tokens=24, temperature=0.0)

    # Step 1: Extract exact clean L0+L5 spans for 30 QA questions + a 2-space silence anchor
    print("Extracting clean L0+L5 spans for 30 QA questions + silence anchor...")
    # Silence anchor
    sil_ids = pre_ids + [SPACE_ID, SPACE_ID] + suf_ids
    meta_file.write_text(json.dumps({"key": "silence", "start": len(pre_ids), "end": len(pre_ids) + 2, "prompt_len": len(sil_ids)}))
    llm.generate([{"prompt_token_ids": sil_ids}], sp1, use_tqdm=False)
    sil = torch.load(str(tmp_dir / "silence.pt"), map_location="cpu", weights_only=False)
    sil_l5, sil_l0 = sil["l5"][:1], sil["l0"][:1]

    spans = {}
    for row in qa_items:
        body_ids = tok.encode(row["text"], add_special_tokens=False)
        full_ids = pre_ids + body_ids + suf_ids
        meta_file.write_text(
            json.dumps({"key": row["id"], "start": len(pre_ids), "end": len(pre_ids) + len(body_ids), "prompt_len": len(full_ids)})
        )
        llm.generate([{"prompt_token_ids": full_ids}], sp1, use_tqdm=False)
        spans[row["id"]] = torch.load(str(tmp_dir / f"{row['id']}.pt"), map_location="cpu", weights_only=False)

    # Switch from extract -> patch mode by deleting meta_file!
    meta_file.unlink(missing_ok=True)

    def run_regime(name: str, repeat_n: int, pad_sil: int, patch_l0: bool, noise_std: float = 0.0) -> None:
        hits = 0
        ex = []
        g = torch.Generator().manual_seed(0)
        for row in qa_items:
            d = spans[row["id"]]
            l5 = d["l5"].repeat_interleave(repeat_n, dim=0)
            l0 = d["l0"].repeat_interleave(repeat_n, dim=0)
            if pad_sil > 0:
                l5 = torch.cat([sil_l5.repeat(pad_sil, 1), l5, sil_l5.repeat(pad_sil, 1)], dim=0)
                l0 = torch.cat([sil_l0.repeat(pad_sil, 1), l0, sil_l0.repeat(pad_sil, 1)], dim=0)
            if noise_std > 0:
                l5 = l5 + torch.randn(l5.shape, generator=g, dtype=l5.dtype) * (noise_std * l5.float().std())
                l0 = l0 + torch.randn(l0.shape, generator=g, dtype=l0.dtype) * (noise_std * l0.float().std())

            n_slots = l5.shape[0]
            prompt_ids = pre_ids + [SPACE_ID] * n_slots + suf_ids
            tmp = patch_file.with_suffix(".pt.tmp")
            torch.save(
                {
                    "l5": l5,
                    "l0": l0,
                    "patch_l0": patch_l0,
                    "start": len(pre_ids),
                    "end": len(pre_ids) + n_slots,
                    "prompt_len": len(prompt_ids),
                },
                str(tmp),
            )
            os.replace(tmp, patch_file)
            out = llm.generate([{"prompt_token_ids": prompt_ids}], sp, use_tqdm=False)[0].outputs[0].text.strip()
            ok = match_any(out, row["answers"])
            hits += int(ok)
            if len(ex) < 3:
                ex.append(f"{row['id']}({'OK' if ok else 'X'}): {out[:50]}")
        print(f"  [{name:32s}] acc = {hits:2d}/{len(qa_items)} ({100*hits/len(qa_items):5.1f}%) | {' ; '.join(ex)}")

    print("\n=== 6.25 Hz / 12.5 Hz Oracle Pacing Gate (n=30 QA questions) ===")
    run_regime("1:1 oracle L0+L5", repeat_n=1, pad_sil=0, patch_l0=True)
    run_regime("1:1 oracle L5-only (spaces L0)", repeat_n=1, pad_sil=0, patch_l0=False)
    run_regime("6.25Hz (2x repeat + sil) L0+L5", repeat_n=2, pad_sil=2, patch_l0=True)
    run_regime("12.5Hz (3x repeat + sil) L0+L5", repeat_n=3, pad_sil=3, patch_l0=True)
    run_regime("6.25Hz + 20% noise L0+L5", repeat_n=2, pad_sil=2, patch_l0=True, noise_std=0.20)
    run_regime("6.25Hz + 40% noise L0+L5", repeat_n=2, pad_sil=2, patch_l0=True, noise_std=0.40)

    patch_file.unlink(missing_ok=True)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
