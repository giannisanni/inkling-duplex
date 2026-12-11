"""Phase 3b Step 4: Live NVFP4 Inkling 2 Mini Free-Running Gate for Tone-Aware 28k L0+L5 Ears.

Evaluates 4 held-out suites (ZERO spoken transcript text in the prompt!):
  1. 60 Unseen Spoken QA (9 voices) -> compare vs Phase 1 v2 (51.7%)
  2. 40 Zero-Shot Temporal Order Trials -> compare vs Phase 1 v2 (70.0%)
  3. 150 Unseen-Speaker Acoustic Minimal Pairs (reverb, pitch, count)
  4. 210 Zero-Shot Expresso Tone/Emotion Classification (7 styles: happy, sad, confused, laughing, whisper, emphasis, default)
     + shuffled-audio control + qualitative tone-aware assistant reply samples!
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from .phase1_eval import MODEL, PREFIX_QA, SPACE_ID, SUFFIX_QA, match_any, norm_text, parse_acoustic
from .phase3b_train_ears import LocalCausalL5Transducer125Hz, downsample_25_to_125

STYLES = ["happy", "sad", "confused", "laughing", "whisper", "emphasis", "default"]
STYLE_ALIASES = {
    "happy": ("happy", "joy", "cheerful", "excited", "glad"),
    "sad": ("sad", "sorrow", "unhappy", "melancholy", "grief", "depressed"),
    "confused": ("confused", "puzzled", "unsure", "uncertain", "perplexed", "questioning"),
    "laughing": ("laughing", "laugh", "giggle", "chuckle", "amused"),
    "whisper": ("whisper", "whispered", "whispering", "quiet", "hushed"),
    "emphasis": ("emphasis", "emphatic", "emphasized", "stressed", "assertive"),
    "default": ("default", "neutral", "normal", "plain", "calm", "matter-of-fact"),
}


def parse_tone(out: str) -> str:
    low = norm_text(out)
    words = low.split()
    for st in STYLES:
        if st in words:
            return st
    for st, aliases in STYLE_ALIASES.items():
        if any(a in low for a in aliases):
            return st
    return "other"


@torch.inference_mode()
def precompute_all_streams(
    p1_root: Path, p3b_root: Path, ckpt_path: Path
) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], dict[str, tuple[torch.Tensor, torch.Tensor]], list[dict], torch.Tensor, torch.Tensor]:
    ckpt = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    proj = LocalCausalL5Transducer125Hz(
        mu_l0=ckpt["mu_l0"], mu_l5=ckpt["mu_l5"], std_l0=ckpt["std_l0"], std_l5=ckpt["std_l5"], **ckpt["cfg"]
    ).eval()
    proj.load_state_dict(ckpt["model"])
    print(
        f"Loaded Phase 3b ears ckpt ep={ckpt['epoch']} val_l5_ccos={ckpt['val_l5_ccos']:.4f} "
        f"val_l0_ccos={ckpt['val_l0_ccos']:.4f} val_lex_acc={100*ckpt['val_lex_acc']:.1f}%",
        flush=True,
    )

    # 1. Phase 0/1 held-out eval streams (downsample 25 Hz -> 12.5 Hz)
    eval_audio = torch.load(str(p1_root / "eval_audio_25hz.pt"), map_location="cpu", weights_only=False)
    p1_streams: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for key, d in eval_audio.items():
        w125 = downsample_25_to_125(d["w25"]).float().unsqueeze(0)
        v125 = downsample_25_to_125(d["v25"]).float().unsqueeze(0)
        h0, h5, _, _ = proj(w125, v125)
        p1_streams[key] = (h0[0].to(torch.float16), h5[0].to(torch.float16))

    # 2. Phase 3b strictly held-out Expresso tone_eval streams (210 clips)
    manifest_3b = json.loads((p3b_root / "manifest_3b.json").read_text())
    tone_items = [r for r in manifest_3b if r["split"] == "tone_eval"]
    tone_ids = {r["id"] for r in tone_items}
    tone_streams: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for sp in sorted(glob.glob(str(p3b_root / "audio_shards" / "audio_shard_*.pt"))):
        sh = torch.load(sp, map_location="cpu", weights_only=False)
        for cid, d in sh.items():
            if cid in tone_ids:
                w125 = d["whisper_125"].float().unsqueeze(0)
                v125 = d["wavlm_125"].float().unsqueeze(0)
                h0, h5, _, _ = proj(w125, v125)
                tone_streams[cid] = (h0[0].to(torch.float16), h5[0].to(torch.float16))
        del sh
    print(f"Precomputed {len(p1_streams)} Phase 1 eval streams + {len(tone_streams)} Expresso tone_eval streams.", flush=True)
    return p1_streams, tone_streams, tone_items, ckpt["sil_l0"].to(torch.float16), ckpt["sil_l5"].to(torch.float16)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=str, default="data/phase3b/ckpts/best_ears_3b.pt")
    ap.add_argument("--out", type=str, default="data/phase3b/phase3b_eval_report.json")
    args = ap.parse_args()

    t0 = time.time()
    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    p1_root = data_root / "phase1"
    p3b_root = data_root / "phase3b"
    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"

    p1_streams, tone_streams, tone_items, sil_l0, sil_l5 = precompute_all_streams(p1_root, p3b_root, root / args.ckpt)
    qa_items = json.loads((mac_dir / "qa_manifest.json").read_text())
    order_items = json.loads((mac_dir / "order_manifest.json").read_text())
    acoustic_items = json.loads((sub_dir / "acoustic_eval.json").read_text())

    tok = AutoTokenizer.from_pretrained(MODEL)
    pre_qa_ids = tok.encode(PREFIX_QA, add_special_tokens=False)
    suf_qa_ids = tok.encode(SUFFIX_QA, add_special_tokens=False)

    patch_path = Path("/tmp/inkling_p3b_eval_patch.pt")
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

    def run_patched(
        pre_ids: list[int], suf_ids: list[int], l0: torch.Tensor, l5: torch.Tensor, sp: SamplingParams, patch_l0: bool = True
    ) -> str:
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

    report: dict = {"qa": {}, "order": {}, "acoustic": {}, "tone": {}, "tone_chat_samples": []}

    # ============================================================
    # SUITE 1: 60 Held-out Spoken QA
    # ============================================================
    print("\n=== PHASE 3b SUITE 1: Held-out Spoken QA (n=60, 6.25 Hz streaming) ===", flush=True)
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
                l0, l5 = p1_streams[shuf_ids[idx]]
            elif mode == "zero_ctrl":
                l0_r, l5_r = p1_streams[qid]
                l0, l5 = torch.zeros_like(l0_r), torch.zeros_like(l5_r)
            else:
                l0, l5 = p1_streams[qid]
            out = run_patched(pre_qa_ids, suf_qa_ids, l0, l5, sp_qa, patch_l0=patch_l0)
            ok = match_any(out, row["answers"])
            hits += int(ok)
            samples.append({"id": qid, "q": row["text"], "gold": row["answers"][0], "out": out, "ok": ok})
        report["qa"][mode] = {"acc": round(hits / len(qa_items), 4), "hits": hits, "n": len(qa_items), "samples": samples}
        print(f"  [{mode:18s}] acc = {hits:2d}/{len(qa_items)} ({100*hits/len(qa_items):5.1f}%)", flush=True)
        if mode == "streaming_L0L5":
            for s in samples[:12]:
                print(f"    {'OK' if s['ok'] else ' X'} {s['q']} -> {s['out'][:75]}", flush=True)

    # ============================================================
    # SUITE 2: Zero-Shot Temporal Order (40 trials)
    # ============================================================
    print("\n=== PHASE 3b SUITE 2: Zero-Shot Temporal Order (40 trials) ===", flush=True)
    pre_ord = tok.encode(
        "<|message_system|><|content_text|>You are a helpful voice assistant. Answer concisely with a single word."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>User said: \"",
        add_special_tokens=False,
    )
    ok_trials = ok_pairs = 0
    for row in order_items:
        la, lb = row["label_a"], row["label_b"]
        l0_a, l5_a = p1_streams[f"{row['id']}_a"]
        l0_b, l5_b = p1_streams[f"{row['id']}_b"]
        suf_ord = tok.encode(
            f"\"\nWhich was mentioned first: {la} or {lb}? Answer with only '{la}' or '{lb}'."
            "<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        out_ab = run_patched(
            pre_ord,
            suf_ord,
            torch.cat([l0_a, sil_l0.unsqueeze(0).repeat(2, 1), l0_b], dim=0),
            torch.cat([l5_a, sil_l5.unsqueeze(0).repeat(2, 1), l5_b], dim=0),
            sp_short,
        )
        ok_ab = (la.lower() in out_ab.lower()) and (lb.lower() not in out_ab.lower())
        out_ba = run_patched(
            pre_ord,
            suf_ord,
            torch.cat([l0_b, sil_l0.unsqueeze(0).repeat(2, 1), l0_a], dim=0),
            torch.cat([l5_b, sil_l5.unsqueeze(0).repeat(2, 1), l5_a], dim=0),
            sp_short,
        )
        ok_ba = (lb.lower() in out_ba.lower()) and (la.lower() not in out_ba.lower())
        ok_trials += int(ok_ab) + int(ok_ba)
        ok_pairs += int(ok_ab and ok_ba)

    report["order"]["streaming_L0L5"] = {
        "trial_acc": round(ok_trials / (2 * len(order_items)), 4),
        "pair_acc": round(ok_pairs / len(order_items), 4),
    }
    print(
        f"  [streaming_L0L5    ] trial={ok_trials}/{2*len(order_items)} ({100*ok_trials/(2*len(order_items)):.1f}%) | "
        f"pair_both={ok_pairs}/{len(order_items)} ({100*ok_pairs/len(order_items):.1f}%)",
        flush=True,
    )

    # ============================================================
    # SUITE 3: Unseen-Speaker Acoustic Minimal Pairs (150 clips)
    # ============================================================
    print("\n=== PHASE 3b SUITE 3: Unseen-Speaker Acoustic & Prosody Minimal Pairs ===", flush=True)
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
        task, gold, pidx = row["task"], row["label"], row["pair_idx"]
        l0, l5 = p1_streams[row["id"]]
        suf_ac = tok.encode(
            f"\"\nQuestion: {q_map[task]}<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        out = run_patched(pre_ac, suf_ac, l0, l5, sp_short)
        by_task[task].setdefault(pidx, {})[gold] = (parse_acoustic(out, task) == gold)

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

    # ============================================================
    # SUITE 4: NEW 210 Zero-Shot Expresso Conversational Tone/Emotion Eval!
    # ============================================================
    print("\n=== PHASE 3b SUITE 4: Zero-Shot Expresso Tone/Emotion Classification (n=210, 7 styles) ===", flush=True)
    pre_tone = tok.encode(
        "<|message_system|><|content_text|>You are an audio analyst. Identify the speaker's emotional tone or speaking style "
        "from the audio. Answer with exactly one word from: happy, sad, confused, laughing, whisper, emphasis, default."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>User said: \"",
        add_special_tokens=False,
    )
    suf_tone = tok.encode(
        "\"\nQuestion: What is the speaker's tone or speaking style? If no special tone is marked, answer 'default'. "
        "Answer with only one word from: happy, sad, confused, laughing, whisper, emphasis, default."
        "<|end_message|><|message_model|><|content_text|>",
        add_special_tokens=False,
    )

    shuf_tone = [r["id"] for r in tone_items]
    random.Random(123).shuffle(shuf_tone)

    for mode in ("streaming_L0L5", "shuffled_ctrl"):
        hits_all = 0
        hits_6 = 0
        n_6 = 0
        per_style_ok: Counter = Counter()
        per_style_n: Counter = Counter()
        preds_sample = []
        for idx, row in enumerate(tone_items):
            cid = row["id"]
            gold = row["style"]
            l0, l5 = tone_streams[shuf_tone[idx] if mode == "shuffled_ctrl" else cid]
            out = run_patched(pre_tone, suf_tone, l0, l5, sp_short)
            pred = parse_tone(out)
            ok = pred == gold
            hits_all += int(ok)
            per_style_n[gold] += 1
            per_style_ok[gold] += int(ok)
            if gold != "default":
                n_6 += 1
                hits_6 += int(ok)
            if len(preds_sample) < 14:
                preds_sample.append({"id": cid, "gold": gold, "pred": pred, "raw_out": out, "text": row["raw_text"]})

        per_style_acc = {st: round(per_style_ok[st] / max(1, per_style_n[st]), 4) for st in STYLES}
        report["tone"][mode] = {
            "acc_7way": round(hits_all / max(1, len(tone_items)), 4),
            "acc_6expressive": round(hits_6 / max(1, n_6), 4),
            "hits_7way": hits_all,
            "n": len(tone_items),
            "per_style": per_style_acc,
            "samples": preds_sample,
        }
        st_str = " ".join(f"{st[:4]}={100*per_style_acc[st]:.0f}%" for st in STYLES)
        print(
            f"  [{mode:18s}] 7-way={hits_all}/{len(tone_items)} ({100*hits_all/max(1,len(tone_items)):5.1f}%) | "
            f"6-expr={hits_6}/{n_6} ({100*hits_6/max(1,n_6):5.1f}%) | {st_str}",
            flush=True,
        )

    # Qualitative tone-aware conversational replies (normal voice assistant prompt, zero tone question!)
    print("\n=== BONUS: Tone-Aware Conversational Replies (Zero Text, Normal Assistant Prompt) ===", flush=True)
    seen_st: set[str] = set()
    for row in tone_items:
        st = row["style"]
        if st in seen_st:
            continue
        seen_st.add(st)
        l0, l5 = tone_streams[row["id"]]
        reply = run_patched(pre_qa_ids, suf_qa_ids, l0, l5, sp_qa)
        report["tone_chat_samples"].append({"id": row["id"], "style": st, "text": row["raw_text"], "reply": reply})
        print(f"  [{st:8s}] heard='{row['raw_text'][:50]}' -> Inkling: {reply[:85]}", flush=True)

    patch_path.unlink(missing_ok=True)
    out_file = root / args.out
    out_file.write_text(json.dumps(report, indent=2))
    print(f"\nSaved Phase 3b evaluation report to {out_file} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
