"""Idempotently install the dormant, env-gated L5 bus hook into ~/workspace/vllm-inkling2."""

from __future__ import annotations

import shutil
from pathlib import Path

VLLM_NV = Path.home() / "workspace" / "vllm-inkling2" / "vllm" / "models" / "inkling2" / "nvidia"
MODEL_PY = VLLM_NV / "model.py"
LOOP_PY = VLLM_NV / "loop.py"

MODEL_MARKER = "# INKLING_L5_BUS_HOOK_V2"
LOOP_MARKER = "# INKLING_L5_BUS_HOOK"


def patch_model() -> None:
    bak = MODEL_PY.with_suffix(".py.bak-l5bus")
    if not bak.exists():
        shutil.copy2(MODEL_PY, bak)
    txt = bak.read_text()

    # Hook Inkling2Model.embed_input_ids so vLLM V1 (which pre-embeds and passes input_ids=None
    # to forward) still preserves input_ids for dormant L5 extraction/patching.
    target = (
        "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
        "        return self.embed_norm(self.embed_tokens(input_ids))"
    )
    replacement = (
        "    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:\n"
        f"        {MODEL_MARKER}\n"
        "        self._cur_input_ids = input_ids\n"
        "        return self.embed_norm(self.embed_tokens(input_ids))"
    )
    assert txt.count(target) == 1, f"Expected 1 occurrence in model.py, found {txt.count(target)}"
    MODEL_PY.write_text(txt.replace(target, replacement, 1))
    print(f"Patched {MODEL_PY} (v2 embed_input_ids hook; backup at {bak})")


def patch_loop() -> None:
    bak = LOOP_PY.with_suffix(".py.bak-l5bus")
    if not bak.exists():
        shutil.copy2(LOOP_PY, bak)
    txt = bak.read_text()
    target = (
        "            if i == core.start and not looped:\n"
        "                prelude_blocks = num_blocks\n"
        "                prelude_partial = stack[num_blocks].clone()"
    )
    replacement = (
        "            if i == core.start and not looped:\n"
        f"                {LOOP_MARKER}\n"
        "                if os.environ.get('INKLING_L5_EXTRACT_DIR') or os.environ.get('INKLING_L5_PATCH_FILE'):\n"
        "                    from inkling_duplex.l5_bus_hook import maybe_run_l5_hook\n"
        "                    inputs = maybe_run_l5_hook(\n"
        "                        self, getattr(self, '_cur_input_ids', None), stack, num_blocks, inputs\n"
        "                    )\n"
        "                prelude_blocks = num_blocks\n"
        "                prelude_partial = stack[num_blocks].clone()"
    )
    assert txt.count(target) == 1, f"Expected 1 occurrence in loop.py, found {txt.count(target)}"
    txt = txt.replace(target, replacement, 1)

    target_aux = "            if visit in self.aux_hidden_state_layers:"
    replacement_aux = (
        "            if i == core.stop and os.environ.get('INKLING_CODA_EXTRACT_DIR'):\n"
        "                self._l18_state = stack[num_blocks].clone()\n"
        "            if visit in self.aux_hidden_state_layers:"
    )
    assert txt.count(target_aux) == 1, f"Expected 1 aux occurrence in loop.py, found {txt.count(target_aux)}"
    txt = txt.replace(target_aux, replacement_aux, 1)

    target_out = "        out = inputs[0]"
    replacement_out = (
        "        out = inputs[0]\n"
        "        if os.environ.get('INKLING_CODA_EXTRACT_DIR'):\n"
        "            from inkling_duplex.l5_bus_hook import maybe_extract_coda\n"
        "            maybe_extract_coda(self, getattr(self, '_cur_input_ids', None), getattr(self, '_l18_state', None), out)"
    )
    assert txt.count(target_out) == 1, f"Expected 1 out occurrence in loop.py, found {txt.count(target_out)}"
    LOOP_PY.write_text(txt.replace(target_out, replacement_out, 1))
    print(f"Patched {LOOP_PY} (L5 + coda L18/L23 hooks; backup at {bak})")


def main() -> None:
    patch_model()
    patch_loop()


if __name__ == "__main__":
    main()
