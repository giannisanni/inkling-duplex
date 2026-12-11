"""Phase 1 Free-Running Gate: live NVFP4 Inkling 2 Mini fed by our 6.25 Hz Causal Streaming L0+L5 Projector."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from .phase1_train_projector import CausalL5BusProjector
from .phase1_train_v2 import LocalCausalL5Transducer

MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
SPACE_ID = 220

PREFIX_QA = (
    "<|message_system|><|content_text|>"
    "You are a helpful voice assistant. Listen to the user's spoken audio and answer concisely in one short sentence."
    "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>User said: \""
)
SUFFIX_QA = "\"<|end_message|><|message_model|><|content_text|>"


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


def parse_acoustic(out: str, task: str) -> str:
    low = norm_text(out)
    if task == "reverb":
        if any(w in low for w in ("reverb", "indoor", "echo")):
            return "reverb"
        if any(w in low for w in ("dry", "studio", "no echo")):
            return "dry"
    elif task == "pitch":
        if "high" in low:
            return "high"
        if any(w in low for w in ("low", "deep")):
            return "low"
    elif task == "count":
        if any(w in low.split() for w in ("three", "3")):
            return "three"
        if any(w in low.split() for w in ("one", "1", "once", "single")):
            return "one"
    return "other"


@torch.inference_mode()
def precompute_eval_streams(
    p1_root: Path, ckpt_path: Path
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], torch.Tensor, torch.Tensor]:
    """Run the trained causal projector (v1 or v2) on all held-out eval 25Hz clips."""
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    cfg = ckpt["cfg"]
    is_v2 = "mu_l5" in ckpt
    if is_v2:
        proj = LocalCausalL5Transducer(
            mu_l0=ckpt["mu_l0"], mu_l5=ckpt["mu_l5"], std_l0=ckpt["std_l0"], std_l5=ckpt["std_l5"], **cfg
        ).eval()
        proj.load_state_dict(ckpt["model"])
        print(
            f"Loaded v2 transducer ckpt ep={ckpt['epoch']} val_l5_ccos={ckpt['val_l5_ccos']:.4f} "
            f"val_l0_ccos={ckpt['val_l0_ccos']:.4f} val_lex_acc={100*ckpt['val_lex_acc']:.1f}%",
            flush=True,
        )
    else:
        proj = CausalL5BusProjector(**cfg).eval()
        proj.load_state_dict(ckpt["model"])
        print(
            f"Loaded v1 projector ckpt ep={ckpt['epoch']} val_l5_cos={ckpt['val_l5_cos']:.4f} "
            f"val_l0_cos={ckpt['val_l0_cos']:.4f} val_lex_acc={100*ckpt['val_lex_acc']:.1f}%",
            flush=True,
        )

    eval_audio = torch.load(str(p1_root / "eval_audio_25hz.pt"), map_location="cpu", weights_only=False)
    streams = {}
    for key, d in eval_audio.items():
        w25 = d["w25"].float().unsqueeze(0)
        v25 = d["v25"].float().unsqueeze(0)
        out = proj(w25, v25)
        h0, h5 = out[0], out[1]
        streams[key] = (h0[0].to(torch.float16), h5[0].to(torch.float16))
    return streams, ckpt["sil_l0"].to(torch.float16), ckpt["sil_l5"].to(torch.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="data/phase1/ckpts/best_projector.pt")
    ap.add_argument("--out", type=str, default="data/phase1/phase1_eval_report.json")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    p1_root = data_root / "phase1"
    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"

    streams, sil_l0, sil_l5 = precompute_eval_streams(p1_root, root / args.ckpt)
    qa_items = json.loads((mac_dir / "qa_manifest.json").read_text())
    order_items = json.loads((mac_dir / "order_manifest.json").read_text())
    acoustic_items = json.loads((sub_dir / "acoustic_eval.json").read_text())

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_qa_ids = tok.encode(PREFIX_QA, add_special_tokens=False)
    suf_qa_ids = tok.encode(SUFFIX_QA, add_special_tokens=False)

    patch_path = Path("/tmp/inkling_p1_eval_patch.pt")
    patch_path.unlink(missing_ok=True)
    os.environ["INKLING_L5_PATCH_FILE"] = str(patch_path)
    os.environ["INKLING_L5_VERIFY_NOOP"] = "1"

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
    sp_qa = SamplingParams(max_tokens=36, temperature=0.0)
    sp_short = SamplingParams(max_tokens=10, temperature=0.0)

    def run_patched(pre_ids: list[int], suf_ids: list[int], l0: torch.Tensor, l5: torch.Tensor, sp: SamplingParams, patch_l0: bool = True) -> str:
        n_slots = l5.shape[0]
        prompt_ids = pre_ids + [SPACE_ID] * n_slots + suf_ids
        tmp = patch_path.with_suffix(".pt.tmp")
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
        os.replace(tmp, patch_path)
        return llm.generate([{"prompt_token_ids": prompt_ids}], sp, use_tqdm=False)[0].outputs[0].text.strip()

    report: dict = {"qa": {}, "order": {}, "acoustic": {}}

    # ============================================================
    # SUITE 1: 60 Held-out Spoken QA Questions (9 unseen voices, ZERO text!)
    # ============================================================
    print("\n=== PHASE 1 SUITE 1: Held-out Spoken QA (n=60, 6.25 Hz streaming) ===", flush=True)
    rng = random.Random(42)
    shuf_ids = [r["id"] for r in qa_items]
    rng.shuffle(shuf_ids)
    for i, r in enumerate(qa_items):
        if shuf_ids[i] == r["id"]:
            j = (i + 1) % len(qa_items)
            shuf_ids[i], shuf_ids[j] = shuf_ids[j], shuf_ids[i]

    for mode, patch_l0 in [("streaming_L0L5", True), ("streaming_L5only", False), ("shuffled_ctrl", True), ("zero_ctrl", True)]:
        hits = 0
        samples = []
        for idx, row in enumerate(qa_items):
            qid = row["id"]
            if mode == "shuffled_ctrl":
                l0, l5 = streams[shuf_ids[idx]]
            elif mode == "zero_ctrl":
                l0_r, l5_r = streams[qid]
                l0, l5 = torch.zeros_like(l0_r), torch.zeros_like(l5_r)
            else:
                l0, l5 = streams[qid]
            out = run_patched(pre_qa_ids, suf_qa_ids, l0, l5, sp_qa, patch_l0=patch_l0)
            ok = match_any(out, row["answers"])
            hits += int(ok)
            samples.append({"id": qid, "q": row["text"], "gold": row["answers"][0], "out": out, "ok": ok})
        report["qa"][mode] = {"acc": round(hits / len(qa_items), 4), "hits": hits, "n": len(qa_items), "samples": samples}
        print(f"  [{mode:18s}] acc = {hits:2d}/{len(qa_items)} ({100*hits/len(qa_items):5.1f}%)", flush=True)
        if mode == "streaming_L0L5":
            for s in samples[:10]:
                print(f"    {'OK' if s['ok'] else ' X'} {s['q']} -> {s['out'][:75]}", flush=True)

    # ============================================================
    # SUITE 2: Zero-Shot Temporal Order (20 pairs x 2 = 40 trials)
    # ============================================================
    print("\n=== PHASE 1 SUITE 2: Zero-Shot Temporal Order (40 trials) ===", flush=True)
    pre_ord = tok.encode(
        "<|message_system|><|content_text|>You are a helpful voice assistant. Answer concisely with a single word."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>User said: \"",
        add_special_tokens=False,
    )
    ok_trials = 0
    ok_pairs = 0
    ord_samples = []
    for row in order_items:
        la, lb = row["label_a"], row["label_b"]
        l0_a, l5_a = streams[f"{row['id']}_a"]
        l0_b, l5_b = streams[f"{row['id']}_b"]
        suf_ord = tok.encode(
            f"\"\nWhich was mentioned first: {la} or {lb}? Answer with only '{la}' or '{lb}'."
            "<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        # A then B (with 2 silence slots between)
        l0_ab = torch.cat([l0_a, sil_l0.unsqueeze(0).repeat(2, 1), l0_b], dim=0)
        l5_ab = torch.cat([l5_a, sil_l5.unsqueeze(0).repeat(2, 1), l5_b], dim=0)
        out_ab = run_patched(pre_ord, suf_ord, l0_ab, l5_ab, sp_short, patch_l0=True)
        ok_ab = (la.lower() in out_ab.lower()) and (lb.lower() not in out_ab.lower())

        # B then A
        l0_ba = torch.cat([l0_b, sil_l0.unsqueeze(0).repeat(2, 1), l0_a], dim=0)
        l5_ba = torch.cat([l5_b, sil_l5.unsqueeze(0).repeat(2, 1), l5_a], dim=0)
        out_ba = run_patched(pre_ord, suf_ord, l0_ba, l5_ba, sp_short, patch_l0=True)
        ok_ba = (lb.lower() in out_ba.lower()) and (la.lower() not in out_ba.lower())

        ok_trials += int(ok_ab) + int(ok_ba)
        ok_pairs += int(ok_ab and ok_ba)
        if len(ord_samples) < 5:
            ord_samples.append({"pair": f"{la}/{lb}", "ab": out_ab, "ok_ab": ok_ab, "ba": out_ba, "ok_ba": ok_ba})

    report["order"]["streaming_L0L5"] = {
        "trial_acc": round(ok_trials / (2 * len(order_items)), 4),
        "pair_acc": round(ok_pairs / len(order_items), 4),
        "samples": ord_samples,
    }
    print(
        f"  [streaming_L0L5    ] trial={ok_trials}/{2*len(order_items)} ({100*ok_trials/(2*len(order_items)):.1f}%) | "
        f"pair_both={ok_pairs}/{len(order_items)} ({100*ok_pairs/len(order_items):.1f}%)",
        flush=True,
    )

    # ============================================================
    # SUITE 3: Held-out Acoustic & Prosody Minimal Pairs (150 clips)
    # ============================================================
    print("\n=== PHASE 1 SUITE 3: Unseen-Speaker Acoustic & Prosody Minimal Pairs ===", flush=True)
    pre_ac = tok.encode(
        "<|message_system|><|content_text|>You are an audio analyst. Listen to the audio clip and answer with a single word."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>User said: \"",
        add_special_tokens=False,
    )
    q_map = {
        "reverb": "Was this audio recorded in an echoing indoor room with reverb, or in a dry studio with no echo? Answer with only 'reverb' or 'dry'.",
        "pitch": "Is the speaker's voice high-pitched or low-pitched? Answer with only 'high' or 'low'.",
        "count": "How many speech bursts are in this clip, one or three? Answer with only 'one' or 'three'.",
    }
    by_task: dict[str, dict[int, dict[str, bool]]] = {"reverb": {}, "pitch": {}, "count": {}}
    for row in acoustic_items:
        task = row["task"]
        gold = row["label"]
        pidx = row["pair_idx"]
        l0, l5 = streams[row["id"]]
        suf_ac = tok.encode(
            f"\"\nQuestion: {q_map[task]}<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        out = run_patched(pre_ac, suf_ac, l0, l5, sp_short, patch_l0=True)
        pred_lbl = parse_acoustic(out, task)
        by_task[task].setdefault(pidx, {})[gold] = (pred_lbl == gold)

    parts = []
    for task in ("reverb", "pitch", "count"):
        pairs = by_task[task]
        t_ok = sum(int(ok) for d in pairs.values() for ok in d.values())
        t_n = sum(len(d) for d in pairs.values())
        p_ok = sum(int(all(d.values()) and len(d) == 2) for d in pairs.values())
        report["acoustic"][task] = {
            "trial_acc": round(t_ok / max(1, t_n), 4),
            "pair_acc": round(p_ok / max(1, len(pairs)), 4),
        }
        parts.append(f"{task}={100*t_ok/max(1,t_n):.1f}%(pair {100*p_ok/max(1,len(pairs)):.1f}%)")
    print("  [streaming_L0L5    ] " + " | ".join(parts), flush=True)

    patch_path.unlink(missing_ok=True)
    out_file = root / args.out
    out_file.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase 1 evaluation report to {out_file} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
