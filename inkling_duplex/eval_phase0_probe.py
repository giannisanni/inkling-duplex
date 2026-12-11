"""Phase 0 live NVFP4 falsification probes: Spoken QA, Temporal Order, Acoustic/Prosody minimal pairs."""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = os.environ.get("INK_MODEL", "/mnt/models/inkling2-mini-unbound-v3.1")
START_TOK = "<|unused_200011|>"
END_TOK = "<|unused_200012|>"
SLOT_TOK = "<|unused_200013|>"


def write_patch(patch_path: Path, l5: torch.Tensor, l0: torch.Tensor | None = None, patch_l0: bool = False) -> None:
    tmp = patch_path.with_suffix(".pt.tmp")
    torch.save({"l5": l5.cpu(), "l0": (l0.cpu() if l0 is not None else None), "patch_l0": patch_l0}, str(tmp))
    os.replace(tmp, patch_path)


def clear_patch(patch_path: Path) -> None:
    patch_path.unlink(missing_ok=True)


def norm_text(s: str) -> str:
    return re.sub(r"[^a-z0-9\s]", " ", s.lower()).strip()


def match_any(output: str, accepted: list[str]) -> bool:
    norm_out = " " + norm_text(output) + " "
    raw_low = output.lower()
    for ans in accepted:
        a = ans.lower()
        if a in raw_low:
            return True
        if (" " + norm_text(a) + " ") in norm_out:
            return True
    return False


def make_qa_prompt(body: str) -> str:
    return (
        "<|message_system|><|content_text|>"
        "You are a helpful voice assistant. Listen to the user's spoken audio and answer concisely in one short sentence."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Spoken input: {START_TOK}{body}{END_TOK}"
        "<|end_message|><|message_model|><|content_text|>"
    )


def make_order_prompt(slots_body: str, label_a: str, label_b: str) -> str:
    return (
        "<|message_system|><|content_text|>"
        "You are a helpful voice assistant. Answer concisely with a single word."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Spoken input: {START_TOK}{slots_body}{END_TOK}\n"
        f"Which was mentioned first: {label_a} or {label_b}? Answer with only '{label_a}' or '{label_b}'."
        "<|end_message|><|message_model|><|content_text|>"
    )


def make_acoustic_prompt(slots_body: str, task: str) -> str:
    if task == "reverb":
        q = "Was this audio recorded in an echoing indoor room with reverb, or in a dry studio with no echo? Answer with only 'reverb' or 'dry'."
    elif task == "pitch":
        q = "Is the speaker's voice high-pitched or low-pitched? Answer with only 'high' or 'low'."
    elif task == "count":
        q = "How many speech bursts are in this clip, one or three? Answer with only 'one' or 'three'."
    else:
        raise ValueError(task)
    return (
        "<|message_system|><|content_text|>"
        "You are an audio analyst. Listen to the audio clip and answer with a single word."
        "<|end_message|><|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>"
        f"Audio clip: {START_TOK}{slots_body}{END_TOK}\nQuestion: {q}"
        "<|end_message|><|message_model|><|content_text|>"
    )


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


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    data_root = root / "data"
    mac_dir = data_root / "phase0_mac"
    sub_dir = data_root / "phase0_sub"

    ridge = torch.load(str(data_root / "phase0_ridge_preds.pt"), map_location="cpu", weights_only=False)
    qa_items = json.loads((mac_dir / "qa_manifest.json").read_text())
    order_items = json.loads((mac_dir / "order_manifest.json").read_text())
    acoustic_items = json.loads((sub_dir / "acoustic_eval.json").read_text())

    patch_path = Path("/tmp/inkling_l5_patch.pt")
    clear_patch(patch_path)
    os.environ["INKLING_L5_PATCH_FILE"] = str(patch_path)
    os.environ["INKLING_L5_SLOT_ID"] = "200013"
    os.environ["INKLING_L5_VERIFY_NOOP"] = "1"

    print(f"Loading Inkling 2 Mini NVFP4 from {MODEL}...")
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
    tok = AutoTokenizer.from_pretrained(MODEL)
    sp_qa = SamplingParams(max_tokens=32, temperature=0.0)
    sp_short = SamplingParams(max_tokens=10, temperature=0.0)

    def gen_one(prompt: str, sp: SamplingParams) -> str:
        ids = tok.encode(prompt, add_special_tokens=False)
        out = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0].outputs[0].text
        return out.strip()

    report: dict = {"model": MODEL, "qa": {}, "order": {}, "acoustic": {}}

    # ============================================================
    # SUITE 1: HELD-OUT SPOKEN QA (60 questions, ZERO question text!)
    # ============================================================
    print("\n=== SUITE 1: Held-out Spoken QA (n=60) ===")
    # 1a. Oracle text baseline
    clear_patch(patch_path)
    oracle_ok = 0
    oracle_samples = []
    for row in qa_items:
        ans = gen_one(make_qa_prompt(row["text"]), sp_qa)
        ok = match_any(ans, row["answers"])
        oracle_ok += int(ok)
        if len(oracle_samples) < 5:
            oracle_samples.append({"q": row["text"], "out": ans, "ok": ok})
    report["qa"]["oracle_text"] = {"acc": round(oracle_ok / len(qa_items), 4), "n": len(qa_items), "samples": oracle_samples}
    print(f"  [oracle_text        ] acc = {oracle_ok}/{len(qa_items)} ({100*oracle_ok/len(qa_items):.1f}%)")

    # 1b. L5 Ridge configs + controls
    rng = random.Random(42)
    shuffled_ids = [r["id"] for r in qa_items]
    rng.shuffle(shuffled_ids)
    # Ensure derangement
    for i, r in enumerate(qa_items):
        if shuffled_ids[i] == r["id"]:
            j = (i + 1) % len(qa_items)
            shuffled_ids[i], shuffled_ids[j] = shuffled_ids[j], shuffled_ids[i]

    qa_configs = [
        ("whisper_k1_shared", 1, "l5", False),
        ("whisper_k4_shared", 4, "l5", False),
        ("whisper_k4_shared", 4, "l5", True),
        ("whisper_k4_joint", 4, "l5", False),
        ("whisper_k8_shared", 8, "l5", False),
        ("whisper_k8_shared", 8, "l5", True),
        ("wavlm_both_k4_shared", 4, "l5", False),
        ("fused_k4_shared", 4, "l5", False),
        ("fused_k4_shared", 4, "l5", True),
        ("fused_k8_shared", 8, "l5", False),
        ("fused_k8_shared", 8, "l5", True),
        ("whisper_k4_shared", 4, "l5_nn", False),      # NN-snap falsification control
        ("whisper_k4_shared", 4, "shuffled", False),   # Mismatched audio control
        ("whisper_k4_shared", 4, "zero", False),       # Zero-vector control
    ]

    for tag, k, mode, patch_l0 in qa_configs:
        preds = ridge["speech_preds"][tag]
        slots = SLOT_TOK * k
        prompt = make_qa_prompt(slots)
        hits = 0
        samples = []
        for idx, row in enumerate(qa_items):
            qid = row["id"]
            if mode == "shuffled":
                src = preds[shuffled_ids[idx]]
                l5, l0 = src["l5"], src["l0"]
            elif mode == "zero":
                l5 = torch.zeros_like(preds[qid]["l5"])
                l0 = torch.zeros_like(preds[qid]["l0"])
            elif mode == "l5_nn":
                l5 = preds[qid]["l5_nn"]
                l0 = preds[qid]["l0"]
            else:
                l5 = preds[qid]["l5"]
                l0 = preds[qid]["l0"]

            write_patch(patch_path, l5, l0=l0, patch_l0=patch_l0)
            out = gen_one(prompt, sp_qa)
            ok = match_any(out, row["answers"])
            hits += int(ok)
            if len(samples) < 8:
                samples.append({"q": row["text"], "gold": row["answers"][0], "out": out, "ok": ok})

        label = f"{tag}_{mode}{'_L0L5' if patch_l0 else '_L5'}"
        report["qa"][label] = {"acc": round(hits / len(qa_items), 4), "hits": hits, "n": len(qa_items), "samples": samples}
        print(f"  [{label:34s}] acc = {hits:2d}/{len(qa_items)} ({100*hits/len(qa_items):5.1f}%) | ex: {samples[0]['out'][:60]!r}")

    # ============================================================
    # SUITE 2: TEMPORAL ORDER (20 pairs x 2 orders = 40 trials, 2 chunks x K=4 = 8 slots)
    # ============================================================
    print("\n=== SUITE 2: Zero-shot Temporal Order (20 pairs x 2 = 40 trials) ===")
    for tag, patch_l0 in [("whisper_k4_shared", False), ("fused_k4_shared", False), ("fused_k4_shared", True)]:
        preds = ridge["speech_preds"][tag]
        slots8 = SLOT_TOK * 8
        correct_trials = 0
        both_correct_pairs = 0
        samples = []
        for row in order_items:
            ka = f"{row['id']}_a"
            kb = f"{row['id']}_b"
            la, lb = row["label_a"], row["label_b"]
            # Order 1: A then B -> gold is la
            l5_ab = torch.cat([preds[ka]["l5"], preds[kb]["l5"]], dim=0)
            l0_ab = torch.cat([preds[ka]["l0"], preds[kb]["l0"]], dim=0)
            write_patch(patch_path, l5_ab, l0=l0_ab, patch_l0=patch_l0)
            out_ab = gen_one(make_order_prompt(slots8, la, lb), sp_short)
            ok_ab = (la.lower() in out_ab.lower()) and (lb.lower() not in out_ab.lower())

            # Order 2: B then A -> gold is lb
            l5_ba = torch.cat([preds[kb]["l5"], preds[ka]["l5"]], dim=0)
            l0_ba = torch.cat([preds[kb]["l0"], preds[ka]["l0"]], dim=0)
            write_patch(patch_path, l5_ba, l0=l0_ba, patch_l0=patch_l0)
            out_ba = gen_one(make_order_prompt(slots8, la, lb), sp_short)
            ok_ba = (lb.lower() in out_ba.lower()) and (la.lower() not in out_ba.lower())

            correct_trials += int(ok_ab) + int(ok_ba)
            both_correct_pairs += int(ok_ab and ok_ba)
            if len(samples) < 5:
                samples.append({"pair": f"{la}/{lb}", "ab": out_ab, "ok_ab": ok_ab, "ba": out_ba, "ok_ba": ok_ba})

        label = f"{tag}{'_L0L5' if patch_l0 else '_L5'}"
        report["order"][label] = {
            "trial_acc": round(correct_trials / (2 * len(order_items)), 4),
            "pair_flip_acc": round(both_correct_pairs / len(order_items), 4),
            "samples": samples,
        }
        print(
            f"  [{label:26s}] trial={correct_trials:2d}/{2*len(order_items)} "
            f"({100*correct_trials/(2*len(order_items)):5.1f}%) | pair_both={both_correct_pairs:2d}/{len(order_items)} "
            f"({100*both_correct_pairs/len(order_items):5.1f}%)"
        )

    # ============================================================
    # SUITE 3: ACOUSTIC / PROSODY MINIMAL PAIRS (25 unseen-speaker pairs x 3 tasks)
    # ============================================================
    print("\n=== SUITE 3: Held-out Acoustic & Prosody Minimal Pairs (reverb / pitch / count) ===")
    ac_configs = [
        ("whisper_k4_shared", 4, "l5", False),
        ("wavlm_both_k4_shared", 4, "l5", False),
        ("fused_k4_shared", 4, "l5", False),
        ("fused_k4_joint", 4, "l5", False),
        ("wavlm_both_k4_joint", 4, "l5", False),
        ("fused_k8_shared", 8, "l5", False),
        ("fused_k8_shared", 8, "l5", True),
        ("wavlm_both_k4_shared", 4, "l5_nn", False),   # NN-snap control
    ]
    for tag, k, mode, patch_l0 in ac_configs:
        preds = ridge["acoustic_preds"][tag]
        slots = SLOT_TOK * k
        by_task: dict[str, dict[int, dict[str, bool]]] = {"reverb": {}, "pitch": {}, "count": {}}
        for row in acoustic_items:
            cid = row["id"]
            task = row["task"]
            gold = row["label"]
            pidx = row["pair_idx"]
            src = preds[cid]
            l5 = src["l5_nn"] if mode == "l5_nn" else src["l5"]
            l0 = src["l0"]
            write_patch(patch_path, l5, l0=l0, patch_l0=patch_l0)
            out = gen_one(make_acoustic_prompt(slots, task), sp_short)
            pred_lbl = parse_acoustic(out, task)
            by_task[task].setdefault(pidx, {})[gold] = (pred_lbl == gold)

        label = f"{tag}_{mode}{'_L0L5' if patch_l0 else '_L5'}"
        task_summary = {}
        parts = []
        for task in ("reverb", "pitch", "count"):
            pairs = by_task[task]
            trials_ok = sum(int(ok) for d in pairs.values() for ok in d.values())
            trials_n = sum(len(d) for d in pairs.values())
            both_ok = sum(int(all(d.values()) and len(d) == 2) for d in pairs.values())
            task_summary[task] = {
                "trial_acc": round(trials_ok / max(1, trials_n), 4),
                "pair_acc": round(both_ok / max(1, len(pairs)), 4),
            }
            parts.append(f"{task}={100*trials_ok/max(1,trials_n):4.1f}%(pair {100*both_ok/max(1,len(pairs)):4.1f}%)")
        report["acoustic"][label] = task_summary
        print(f"  [{label:34s}] " + " | ".join(parts))

    clear_patch(patch_path)
    out_file = data_root / "phase0_probe_report.json"
    out_file.write_text(json.dumps(report, indent=2))
    print(f"\nSaved full Phase 0 probe report to {out_file} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
