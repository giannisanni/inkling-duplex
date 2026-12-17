"""GPU 0+1 Frozen NVFP4 Inkling 2 Mini Brain Worker v2 for True Streaming Full-Duplex Call.

Key upgrades:
  - Invariant PREFIX_QA BEFORE [L0, L5] so pre-loop L0..L5 RoPE geometry stays 100% aligned on every turn!
  - Conversational suffix + max_tokens=72 so Inkling always finishes complete natural spoken sentences!
  - Supports Input Modes: `chat` (conversational friend), `tone_probe` (Phase 3b 7-way emotion), `acoustic_probe` (pitch/reverb/bursts).
  - Auto-tone coda matching (`tone_style == "auto"`) drives expressive L18+L23 hidden states naturally without text!
"""

from __future__ import annotations

import base64
import json
import os
import re
import shutil
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from .phase1_eval import MODEL, PREFIX_QA, SPACE_ID, SUFFIX_QA
from .phase2b_extract_inkling_coda import SUFFIX as CODA_SUFFIX
from .phase3a_extract_coda import build_tone_prefix

PATCH_FILE = Path("/tmp/duplex_l5_patch.pt")
CODA_DIR = Path("/tmp/duplex_coda_out")
CODA_QUEUE = Path("/tmp/duplex_coda_queue.json")


def b64_to_f16_tensor(b64_str: str, shape: list[int]) -> torch.Tensor:
    raw = base64.b64decode(b64_str)
    arr = np.frombuffer(raw, dtype=np.float16).reshape(tuple(shape)).copy()
    return torch.from_numpy(arr)


def f16_tensor_to_b64(t: torch.Tensor) -> tuple[str, list[int]]:
    arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
    return base64.b64encode(arr.tobytes()).decode("ascii"), list(arr.shape)


def infer_auto_tone(reply_text: str) -> str:
    low = reply_text.lower()
    if any(w in low for w in ("haha", "hilarious", "funny", "joke", "punchline", "laugh")):
        return "laughing"
    if any(w in low for w in ("sorry to hear", "condolences", "tough day", "overwhelmed", "sad", "heartbreaking")):
        return "sad"
    if any(w in low for w in ("congratulations", "awesome", "excited", "fantastic", "wonderful", "great news", "love that")):
        return "happy"
    if any(w in low for w in ("whisper", "quietly", "secret", "shh")):
        return "whisper"
    if reply_text.count("?") >= 1 and any(w in low for w in ("wait", "sure", "clarify", "what do you mean", "confused")):
        return "confused"
    return "default"


def clean_spoken_reply(text: str) -> str:
    s = (
        text.replace("\u2014", ", ")
        .replace("\u2013", ", ")
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("*", "")
        .replace("#", "")
    )
    s = " ".join(s.strip().split())
    # If truncated near token limit without ending punctuation, trim back to last clean sentence boundary if reasonable
    if s and s[-1] not in ".!?" and len(s) > 60:
        m = list(re.finditer(r"[.!?]", s))
        if m and m[-1].end() >= len(s) * 0.55:
            s = s[: m[-1].end()].strip()
    return s


class InklingBrainEngine:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.turn_counter = 0
        self.coda_tick = time.time() + 100.0

        PATCH_FILE.unlink(missing_ok=True)
        CODA_QUEUE.unlink(missing_ok=True)
        if CODA_DIR.exists():
            shutil.rmtree(CODA_DIR)
        CODA_DIR.mkdir(parents=True, exist_ok=True)

        os.environ["INKLING_L5_PATCH_FILE"] = str(PATCH_FILE)
        os.environ["INKLING_CODA_EXTRACT_DIR"] = str(CODA_DIR)
        os.environ["INKLING_CODA_QUEUE_FILE"] = str(CODA_QUEUE)
        os.environ["INKLING_L5_VERIFY_NOOP"] = "1"

        print("Loading 100% Frozen NVFP4 Inkling 2 Mini (TP=2 on GPU 0+1)...", flush=True)
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.pre_qa_ids = self.tok.encode(PREFIX_QA, add_special_tokens=False)
        self.suf_chat_ids = self.tok.encode(
            "\"\nTalk like a sharp, laid-back friend on a live voice call, not a formal AI assistant. Use natural spoken English with contractions, zero markdown or bullet points, and never offer menu lists like 'want A, B, or C?' or ask 'how can I help you today?'. Skip filler openers like 'Sure', 'Got it', or 'I hear you', and do not tack a question onto the end of every reply. Keep casual replies punchy (1 to 2 sentences), or go deep only if they ask for a long story, poem, or explanation."
            "<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        self.suf_tone_ids = self.tok.encode(
            "\"\nQuestion: What is the speaker's emotional tone or speaking style (happy, sad, confused, laughing, whisper, emphasis, or default), and briefly respond to what they said in one short sentence?"
            "<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        self.suf_acoustic_ids = self.tok.encode(
            "\"\nQuestion: Describe the speaker's voice pitch (high or low), room acoustics (dry studio or indoor reverb), and burst pattern in one short sentence."
            "<|end_message|><|message_model|><|content_text|>",
            add_special_tokens=False,
        )
        self.coda_suf_ids = self.tok.encode(CODA_SUFFIX, add_special_tokens=False)
        self.tone_pre_cache: dict[str, list[int]] = {}

        self.llm = LLM(
            model=MODEL,
            tensor_parallel_size=2,
            max_model_len=4096,
            gpu_memory_utilization=0.94,
            enforce_eager=True,
            enable_prefix_caching=False,
            max_num_batched_tokens=4096,
            kv_cache_dtype="fp8",
            kv_cache_memory_bytes=3_500_000_000,
            max_num_seqs=1,
            trust_remote_code=True,
        )
        self.sp_coda = SamplingParams(max_tokens=1, temperature=0.0)
        print("Inkling Brain Worker v2 READY on http://127.0.0.1:8781", flush=True)

    def _get_tone_pre(self, style: str) -> list[int]:
        key = (style or "default").lower().strip()
        if key not in self.tone_pre_cache:
            self.tone_pre_cache[key] = self.tok.encode(build_tone_prefix(key), add_special_tokens=False)
        return self.tone_pre_cache[key]

    def _extract_coda_locked(self, token_ids: list[int], tone_style: str) -> tuple[torch.Tensor, torch.Tensor, float]:
        t0 = time.perf_counter()
        PATCH_FILE.unlink(missing_ok=True)
        self.turn_counter += 1
        key = f"turn_{self.turn_counter:06d}"
        out_pt = CODA_DIR / f"{key}.pt"
        out_pt.unlink(missing_ok=True)

        pre_ids = self._get_tone_pre(tone_style)
        full_ids = pre_ids + token_ids + self.coda_suf_ids
        q_payload = [{"key": key, "start": len(pre_ids), "end": len(pre_ids) + len(token_ids), "prompt_len": len(full_ids)}]
        CODA_QUEUE.write_text(json.dumps(q_payload))
        self.coda_tick += 1.0
        os.utime(CODA_QUEUE, (self.coda_tick, self.coda_tick))

        self.llm.generate([{"prompt_token_ids": full_ids}], self.sp_coda, use_tqdm=False)
        CODA_QUEUE.unlink(missing_ok=True)

        if not out_pt.exists():
            raise RuntimeError(f"Coda capture failed for key={key} (prompt_len={len(full_ids)})")
        d = torch.load(str(out_pt), map_location="cpu", weights_only=False)
        out_pt.unlink(missing_ok=True)
        return d["l18"], d["l23"], (time.perf_counter() - t0) * 1000.0

    def run_turn(self, req: dict) -> dict:
        with self.lock:
            l0 = b64_to_f16_tensor(req["l0_b64"], req["l0_shape"])
            l5 = b64_to_f16_tensor(req["l5_b64"], req["l5_shape"])
            n_slots = int(l5.shape[0])
            tone_req = str(req.get("tone_style", "auto"))
            input_mode = str(req.get("input_mode", "chat"))
            max_tokens = max(16, min(320, int(req.get("max_tokens", 240))))
            temperature = float(req.get("temperature", 0.65))
            history = req.get("history") or []

            # Invariant PREFIX_QA before [L0, L5] so pre-loop RoPE & attention stay 100% aligned!
            pre_ids = self.pre_qa_ids
            if input_mode == "tone_probe":
                suf_ids = self.suf_tone_ids
            elif input_mode == "acoustic_probe":
                suf_ids = self.suf_acoustic_ids
            elif history:
                hist_lines = " | ".join(f"Turn {i+1} you replied: \"{r.replace(chr(10), ' ').strip()[:140]}\"" for i, r in enumerate(history[-12:]))
                suf_str = (
                    f"\"\n(The audio above contains all of the user's spoken turns from this conversation in chronological order, separated by brief pauses. "
                    f"Your earlier replies were: {hist_lines}. Respond naturally to the user's LATEST turn at the end of the audio while remembering everything they told you earlier! "
                    f"Talk like a sharp, laid-back friend on a live call, not a polite assistant. Use natural spoken English with plain ASCII punctuation, no markdown, no menu lists, no 'Sure' / 'Got it' / 'I hear you' openers, and do not end every turn with a question. Keep casual replies to 1 to 2 punchy sentences.)"
                    "<|end_message|><|message_model|><|content_text|>"
                )
                suf_ids = self.tok.encode(suf_str, add_special_tokens=False)
            else:
                suf_ids = self.suf_chat_ids

            max_slots = 3400 - len(pre_ids) - len(suf_ids)
            if n_slots > max_slots:
                l0 = l0[-max_slots:]
                l5 = l5[-max_slots:]
                n_slots = max_slots

            prompt_ids = pre_ids + [SPACE_ID] * n_slots + suf_ids

            t_think0 = time.perf_counter()
            CODA_QUEUE.unlink(missing_ok=True)
            tmp = PATCH_FILE.with_suffix(".pt.tmp")
            torch.save(
                {
                    "l5": l5,
                    "l0": l0,
                    "patch_l0": True,
                    "start": len(pre_ids),
                    "end": len(pre_ids) + n_slots,
                    "prompt_len": len(prompt_ids),
                },
                str(tmp),
            )
            os.replace(tmp, PATCH_FILE)

            sp = SamplingParams(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=0.95 if temperature > 0 else 1.0,
                repetition_penalty=1.08,
            )
            out_obj = self.llm.generate([{"prompt_token_ids": prompt_ids}], sp, use_tqdm=False)[0].outputs[0]
            PATCH_FILE.unlink(missing_ok=True)
            t_think_ms = (time.perf_counter() - t_think0) * 1000.0

            reply_text = clean_spoken_reply(out_obj.text)
            if not reply_text:
                reply_text = "Could you say that again?"
            reply_ids = self.tok.encode(reply_text, add_special_tokens=False)

            tone_used = infer_auto_tone(reply_text) if tone_req == "auto" else tone_req
            l18, l23, t_coda_ms = self._extract_coda_locked(reply_ids, tone_used)
            l18_b64, l18_shape = f16_tensor_to_b64(l18)
            l23_b64, l23_shape = f16_tensor_to_b64(l23)

            return {
                "reply_text": reply_text,
                "reply_token_ids": reply_ids,
                "tone_used": tone_used,
                "l18_b64": l18_b64,
                "l18_shape": l18_shape,
                "l23_b64": l23_b64,
                "l23_shape": l23_shape,
                "t_think_ms": round(t_think_ms, 1),
                "t_coda_ms": round(t_coda_ms, 1),
                "n_in_slots": n_slots,
                "n_out_tokens": len(reply_ids),
            }

    def run_turn_stream(self, req: dict, emit_fn) -> None:
        """Two-stage Sentence-1 streaming: emits Sentence 1 Coda immediately (~300-450ms) so GPU 2
        starts talking while GPU 0+1 generates any remaining sentences in parallel!"""
        with self.lock:
            l0 = b64_to_f16_tensor(req["l0_b64"], req["l0_shape"])
            l5 = b64_to_f16_tensor(req["l5_b64"], req["l5_shape"])
            n_slots = int(l5.shape[0])
            tone_req = str(req.get("tone_style", "auto"))
            input_mode = str(req.get("input_mode", "chat"))
            max_tokens = max(16, min(320, int(req.get("max_tokens", 240))))
            temperature = float(req.get("temperature", 0.72))
            history = req.get("history") or []

            pre_ids = self.pre_qa_ids
            if input_mode == "tone_probe":
                suf_ids = self.suf_tone_ids
            elif input_mode == "acoustic_probe":
                suf_ids = self.suf_acoustic_ids
            elif history:
                hist_lines = " | ".join(f"Turn {i+1} you replied: \"{r.replace(chr(10), ' ').strip()[:140]}\"" for i, r in enumerate(history[-12:]))
                suf_str = (
                    f"\"\n(The audio above contains all of the user's spoken turns from this conversation in chronological order, separated by brief pauses. "
                    f"Your earlier replies were: {hist_lines}. Respond naturally to the user's LATEST turn at the end of the audio while remembering everything they told you earlier! "
                    f"Talk like a sharp, laid-back friend on a live call, not a polite assistant. Use natural spoken English with plain ASCII punctuation, no markdown, no menu lists, no 'Sure' / 'Got it' / 'I hear you' openers, and do not end every turn with a question. Keep casual replies to 1 to 2 punchy sentences.)"
                    "<|end_message|><|message_model|><|content_text|>"
                )
                suf_ids = self.tok.encode(suf_str, add_special_tokens=False)
            else:
                suf_ids = self.suf_chat_ids

            max_slots = 3400 - len(pre_ids) - len(suf_ids)
            if n_slots > max_slots:
                l0 = l0[-max_slots:]
                l5 = l5[-max_slots:]
                n_slots = max_slots

            prompt_ids = pre_ids + [SPACE_ID] * n_slots + suf_ids

            def write_patch(plen: int) -> None:
                CODA_QUEUE.unlink(missing_ok=True)
                tmp = PATCH_FILE.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "l5": l5,
                        "l0": l0,
                        "patch_l0": True,
                        "start": len(pre_ids),
                        "end": len(pre_ids) + n_slots,
                        "prompt_len": plen,
                    },
                    str(tmp),
                )
                os.replace(tmp, PATCH_FILE)

            # Pass 1: Stop right at first sentence boundary ('. ', '! ', '? ', '\n') to emit fast!
            t0 = time.perf_counter()
            write_patch(len(prompt_ids))
            sent_stops = [". ", "! ", "? ", "\n"]
            sp1 = SamplingParams(
                max_tokens=min(36, max_tokens),
                temperature=temperature,
                top_p=0.95 if temperature > 0 else 1.0,
                repetition_penalty=1.08,
                stop=sent_stops,
                include_stop_str_in_output=True,
            )
            out1 = self.llm.generate([{"prompt_token_ids": prompt_ids}], sp1, use_tqdm=False)[0].outputs[0]
            PATCH_FILE.unlink(missing_ok=True)
            t1_ms = (time.perf_counter() - t0) * 1000.0

            raw1 = out1.text
            stop_r1 = out1.stop_reason
            hit_sent_break = (out1.finish_reason == "stop" and stop_r1 in sent_stops) or (out1.finish_reason == "length" and max_tokens > 36)

            part1_text = clean_spoken_reply(raw1)
            if not part1_text:
                part1_text = "Could you say that again?"
                hit_sent_break = False
            part1_ids = self.tok.encode(part1_text, add_special_tokens=False)
            tone_used = infer_auto_tone(part1_text) if tone_req == "auto" else tone_req
            l18_1, l23_1, c1_ms = self._extract_coda_locked(part1_ids, tone_used)
            l18_b64_1, l18_sh_1 = f16_tensor_to_b64(l18_1)
            l23_b64_1, l23_sh_1 = f16_tensor_to_b64(l23_1)

            emit_fn(
                {
                    "chunk_idx": 0,
                    "is_final": not hit_sent_break,
                    "reply_text": part1_text,
                    "reply_token_ids": part1_ids,
                    "tone_used": tone_used,
                    "l18_b64": l18_b64_1,
                    "l18_shape": l18_sh_1,
                    "l23_b64": l23_b64_1,
                    "l23_shape": l23_sh_1,
                    "t_think_ms": round(t1_ms, 1),
                    "t_coda_ms": round(c1_ms, 1),
                    "n_in_slots": n_slots,
                    "n_out_tokens": len(part1_ids),
                }
            )

            if not hit_sent_break:
                return

            # Pass 2: Continue seamlessly while GPU 2 is already speaking Sentence 1!
            # Encode exact truncated raw1 text (not out1.token_ids, which may hold chars past stop_str)
            raw1_ids = self.tok.encode(raw1, add_special_tokens=False)
            prompt_ids_2 = prompt_ids + raw1_ids
            rem_tokens = max(16, max_tokens - len(raw1_ids))
            if len(prompt_ids_2) + rem_tokens > 980:
                rem_tokens = max(16, 980 - len(prompt_ids_2))

            t2 = time.perf_counter()
            write_patch(len(prompt_ids_2))
            sp2 = SamplingParams(
                max_tokens=rem_tokens,
                temperature=temperature,
                top_p=0.95 if temperature > 0 else 1.0,
                repetition_penalty=1.08,
            )
            out2 = self.llm.generate([{"prompt_token_ids": prompt_ids_2}], sp2, use_tqdm=False)[0].outputs[0]
            PATCH_FILE.unlink(missing_ok=True)
            t2_ms = (time.perf_counter() - t2) * 1000.0

            part2_text = clean_spoken_reply(out2.text)
            if not part2_text:
                emit_fn({"chunk_idx": 1, "is_final": True, "empty": True, "t_think_ms": round(t2_ms, 1), "t_coda_ms": 0.0})
                return
            part2_ids = self.tok.encode(part2_text, add_special_tokens=False)
            l18_2, l23_2, c2_ms = self._extract_coda_locked(part2_ids, tone_used)
            l18_b64_2, l18_sh_2 = f16_tensor_to_b64(l18_2)
            l23_b64_2, l23_sh_2 = f16_tensor_to_b64(l23_2)
            emit_fn(
                {
                    "chunk_idx": 1,
                    "is_final": True,
                    "reply_text": part2_text,
                    "reply_token_ids": part2_ids,
                    "tone_used": tone_used,
                    "l18_b64": l18_b64_2,
                    "l18_shape": l18_sh_2,
                    "l23_b64": l23_b64_2,
                    "l23_shape": l23_sh_2,
                    "t_think_ms": round(t2_ms, 1),
                    "t_coda_ms": round(c2_ms, 1),
                    "n_in_slots": n_slots,
                    "n_out_tokens": len(part2_ids),
                }
            )

    def run_coda_only(self, req: dict) -> dict:
        with self.lock:
            text = clean_spoken_reply(str(req.get("text", ""))) or "Hello, I am Inkling speaking directly from my internal hidden states."
            tone_req = str(req.get("tone_style", "default"))
            tone_used = infer_auto_tone(text) if tone_req == "auto" else tone_req
            token_ids = self.tok.encode(text, add_special_tokens=False)
            l18, l23, t_coda_ms = self._extract_coda_locked(token_ids, tone_used)
            l18_b64, l18_shape = f16_tensor_to_b64(l18)
            l23_b64, l23_shape = f16_tensor_to_b64(l23)
            return {
                "reply_text": text,
                "reply_token_ids": token_ids,
                "tone_used": tone_used,
                "l18_b64": l18_b64,
                "l18_shape": l18_shape,
                "l23_b64": l23_b64,
                "l23_shape": l23_shape,
                "t_think_ms": 0.0,
                "t_coda_ms": round(t_coda_ms, 1),
                "n_in_slots": 0,
                "n_out_tokens": len(token_ids),
            }


def main() -> None:
    port = int(os.environ.get("BRAIN_PORT", "8781"))
    engine = InklingBrainEngine()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args) -> None:
            pass

        def _send_json(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send_json(200, {"ok": True, "model": "Inkling-2-Mini-Unbound-v3.1 (NVFP4 Frozen)"})
            else:
                self._send_json(404, {"error": "not found"})

        def do_POST(self) -> None:
            try:
                clen = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(clen).decode("utf-8"))
                if self.path == "/turn":
                    res = engine.run_turn(req)
                elif self.path == "/turn_stream":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Cache-Control", "no-cache")
                    self.end_headers()

                    def emit_chunk(obj: dict) -> None:
                        raw_line = (json.dumps(obj) + "\n").encode("utf-8")
                        self.wfile.write(raw_line)
                        self.wfile.flush()

                    engine.run_turn_stream(req, emit_chunk)
                    return
                elif self.path == "/coda_only":
                    res = engine.run_coda_only(req)
                else:
                    self._send_json(404, {"error": "not found"})
                    return
                self._send_json(200, res)
            except Exception as e:
                print(f"[BRAIN ERROR] {e}", flush=True)
                self._send_json(500, {"error": str(e)})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.serve_forever()


if __name__ == "__main__":
    main()
