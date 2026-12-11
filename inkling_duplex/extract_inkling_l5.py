"""Extract Layer-5 (and Layer-0) hidden states from Inkling 2 Mini NVFP4 on 2x 5060 Ti."""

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
START_TOK = "<|unused_200011|>"
END_TOK = "<|unused_200012|>"


def make_speech_prompt(text: str) -> str:
    return (
        "<|message_system|><|content_text|>"
        "You are a helpful voice assistant. Listen to the user's spoken audio and answer concisely in one short sentence."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Spoken input: {START_TOK}{text}{END_TOK}"
        "<|end_message|><|message_model|><|content_text|>"
    )


def make_acoustic_prompt(caption: str) -> str:
    return (
        "<|message_system|><|content_text|>"
        "You are an audio analyst. Listen to the audio clip and answer the question concisely."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Audio clip: {START_TOK}{caption}{END_TOK}\nQuestion: Describe this clip."
        "<|end_message|><|message_model|><|content_text|>"
    )


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    sub_dir = data_root / "phase0_sub"
    tmp_dir = data_root / "tmp_l5_dump"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    key_file = data_root / "tmp_l5_key.txt"
    os.environ["INKLING_L5_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_L5_KEY_FILE"] = str(key_file)
    os.environ["INKLING_L5_START_ID"] = "200011"
    os.environ["INKLING_L5_END_ID"] = "200012"

    speech_train = json.loads((sub_dir / "speech_train.json").read_text())
    acoustic_train = json.loads((sub_dir / "acoustic_train.json").read_text())

    tok = AutoTokenizer.from_pretrained(MODEL)
    jobs: list[tuple[str, list[int]]] = []
    for row in speech_train:
        ids = tok.encode(make_speech_prompt(row["text"]), add_special_tokens=False)
        assert 200011 in ids and 200012 in ids, f"Missing sentinels in {row['id']}"
        jobs.append((row["id"], ids))
    for row in acoustic_train:
        ids = tok.encode(make_acoustic_prompt(row["caption"]), add_special_tokens=False)
        assert 200011 in ids and 200012 in ids, f"Missing sentinels in {row['id']}"
        jobs.append((row["id"], ids))

    print(f"Extracting Inkling L5/L0 states for {len(jobs)} prompts from {MODEL}...")
    t0 = time.time()
    llm = LLM(
        model=MODEL,
        tensor_parallel_size=int(os.environ.get("EVAL_TP", "2")),
        max_model_len=1024,
        gpu_memory_utilization=0.94,
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=2_000_000_000,
        max_num_seqs=1,
        trust_remote_code=True,
    )
    sp = SamplingParams(max_tokens=1, temperature=0.0)

    # Run in sequential single-prompt calls with explicit key_file so key mapping is 100% exact.
    for idx, (key, ids) in enumerate(jobs):
        key_file.write_text(key)
        llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)
        if (idx + 1) % 100 == 0 or (idx + 1) == len(jobs):
            print(f"  Extracted {idx + 1}/{len(jobs)} ({time.time() - t0:.1f}s)")

    l5_map: dict[str, torch.Tensor] = {}
    l0_map: dict[str, torch.Tensor] = {}
    missing = []
    for key, _ in jobs:
        p = tmp_dir / f"{key}.pt"
        if not p.exists():
            missing.append(key)
            continue
        d = torch.load(str(p), map_location="cpu", weights_only=False)
        l5_map[key] = d["l5"]
        l0_map[key] = d["l0"]

    if missing:
        raise RuntimeError(f"Missing {len(missing)} extracted L5 files, e.g. {missing[:5]}")

    out_path = data_root / "phase0_inkling_l5.pt"
    tmp_out = out_path.with_suffix(".pt.tmp")
    torch.save({"model": MODEL, "l5": l5_map, "l0": l0_map}, str(tmp_out))
    os.replace(tmp_out, out_path)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    key_file.unlink(missing_ok=True)
    print(f"Saved {len(l5_map)} L5/L0 spans to {out_path} ({out_path.stat().st_size / 1e6:.1f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
