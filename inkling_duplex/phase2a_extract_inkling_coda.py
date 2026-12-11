"""Track 2a: Extract Inkling 2 Mini frozen coda hidden states (L18 + L23) for 2,000 shared sentences + 30 held-out replies."""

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

# 30 clean held-out assistant replies to voice through CSM-1B / Flow-Matching Talker (NEVER in training!).
HELD_OUT_REPLIES: list[tuple[str, str]] = [
    ("rep_01", "The capital of France is Paris."),
    ("rep_02", "There are three hundred sixty-six days in a leap year."),
    ("rep_03", "Mixing blue and yellow gives you green."),
    ("rep_04", "The largest ocean on Earth is the Pacific Ocean."),
    ("rep_05", "Congratulations on your well-deserved promotion!"),
    ("rep_06", "I am sorry to hear you are feeling overwhelmed today."),
    ("rep_07", "Twelve times twelve is one hundred forty-four."),
    ("rep_08", "Neil Armstrong was the first person to walk on the Moon."),
    ("rep_09", "The Great Pyramids of Giza are located in Egypt."),
    ("rep_10", "Plants absorb carbon dioxide from the atmosphere."),
    ("rep_11", "The tallest mountain in the world is Mount Everest."),
    ("rep_12", "Good morning! How can I help you with your work today?"),
    ("rep_13", "Let me check your course notes in the background while we talk."),
    ("rep_14", "Water freezes at zero degrees Celsius and boils at one hundred."),
    ("rep_15", "The blue whale is the largest mammal living on Earth."),
    ("rep_16", "Jupiter is the biggest planet in our solar system."),
    ("rep_17", "Thursday is the day of the week that comes after Wednesday."),
    ("rep_18", "The heart pumps blood throughout the entire human body."),
    ("rep_19", "Sure thing, I have saved that reminder for tomorrow afternoon."),
    ("rep_20", "Please close the door quietly before you leave the room."),
    ("rep_21", "A hexagon has six straight sides and six angles."),
    ("rep_22", "Leonardo da Vinci painted the Mona Lisa during the Renaissance."),
    ("rep_23", "The Amazon is the longest river in South America."),
    ("rep_24", "Take a deep breath and let us break this problem down step by step."),
    ("rep_25", "Mercury is the closest planet to the Sun."),
    ("rep_26", "The currency used in Japan is the Japanese yen."),
    ("rep_27", "Spring is the season that follows winter every year."),
    ("rep_28", "A piano has eighty-eight black and white keys."),
    ("rep_29", "The cheetah is the fastest land animal in the world."),
    ("rep_30", "Everything looks good on my end, ready whenever you are."),
]

# Frame the reply inside Inkling's natural assistant response position so L18/L23 are true assistant-coda states!
PREFIX = (
    "<|message_system|><|content_text|>You are a helpful voice assistant.<|end_message|>"
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>Speak the following response clearly.<|end_message|>"
    "<|message_model|><|content_text|>"
)
SUFFIX = "<|content_model_end_sampling|>"


def build_shared_texts(root: Path, n_train: int = 2000) -> list[dict]:
    p1_manifest = json.loads((root / "data" / "phase1" / "manifest.json").read_text())
    rows = []
    seen = {t.lower() for _, t in HELD_OUT_REPLIES}
    for r in p1_manifest:
        if len(rows) >= n_train:
            break
        if r.get("acoustic_prefix"):
            continue
        t = r["text"].strip()
        if not t or len(t.split()) < 4 or len(t.split()) > 24:
            continue
        if t.lower() in seen:
            continue
        seen.add(t.lower())
        rows.append({"id": f"sh_{len(rows):04d}", "split": "train", "text": t})
    for rid, txt in HELD_OUT_REPLIES:
        rows.append({"id": rid, "split": "eval", "text": txt})
    return rows


def main() -> None:
    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    out_dir = root / "data" / "phase2a"
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = out_dir / "shared_texts.json"
    if manifest_path.exists():
        rows = json.loads(manifest_path.read_text())
    else:
        rows = build_shared_texts(root, n_train=2000)
        manifest_path.write_text(json.dumps(rows, indent=2))
    print(f"Prepared {len(rows)} shared texts (train={sum(r['split']=='train' for r in rows)}, eval={sum(r['split']=='eval' for r in rows)})", flush=True)

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_ids = tok.encode(PREFIX, add_special_tokens=False)
    suf_ids = tok.encode(SUFFIX, add_special_tokens=False)

    jobs = []
    for r in rows:
        body_ids = tok.encode(r["text"], add_special_tokens=False)
        full_ids = pre_ids + body_ids + suf_ids
        jobs.append((r["id"], full_ids, len(pre_ids), len(pre_ids) + len(body_ids)))

    tmp_dir = Path("/tmp/inkling_p2a_coda_dump")
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    q_file = Path("/tmp/inkling_p2a_coda_queue.json")
    os.environ["INKLING_CODA_EXTRACT_DIR"] = str(tmp_dir)
    os.environ["INKLING_CODA_QUEUE_FILE"] = str(q_file)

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

    coda_data = {}
    chunk_size = 500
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
            coda_data[k] = torch.load(str(p), map_location="cpu", weights_only=False)
        print(f"  Extracted {len(coda_data)}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    q_file.unlink(missing_ok=True)
    dst = out_dir / "inkling_coda.pt"
    tmp = dst.with_suffix(".pt.tmp")
    torch.save(coda_data, str(tmp))
    os.replace(tmp, dst)
    print(f"Saved {len(coda_data)} Inkling coda (L18+L23) spans to {dst} ({dst.stat().st_size / 1e6:.1f} MB) in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
