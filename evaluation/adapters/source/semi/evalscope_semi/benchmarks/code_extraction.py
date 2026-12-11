from __future__ import annotations

import re


_FENCE = re.compile(r"```(?:\w+)?\s*\n?(.*?)```", re.DOTALL)
_CODE_TAG = re.compile(r"<code>\s*(.*?)\s*</code\s*>", re.DOTALL | re.IGNORECASE)


def final_answer(text: str) -> str:
    """Handle chat servers that include a leading thinking block in content."""
    stripped = text.lstrip()
    if stripped.startswith("<think>"):
        return stripped.partition("</think>")[2].lstrip()
    # The released template may prefill the opening tag before generation.
    boundary = re.search(r"(?m)^[ \t]*</think>[ \t]*(?:\r?\n|$)", text)
    if boundary:
        return text[boundary.end():].lstrip()
    return text


def extract_code(prediction: str, mode: str) -> str:
    text = final_answer(prediction)
    code_blocks = _CODE_TAG.findall(text)
    if code_blocks:
        text = "\n\n".join(code_blocks) if mode == "verilog" else code_blocks[-1]
    fenced_blocks = _FENCE.findall(text)
    if mode == "verilog" and fenced_blocks:
        return "\n\n".join(block.strip() for block in fenced_blocks)
    if fenced_blocks:
        text = fenced_blocks[-1]

    if mode == "notsotiny":
        lines = []
        for line in text.splitlines():
            stripped = line.strip().lower()
            if stripped.startswith("module ") or stripped.startswith("endmodule"):
                continue
            if "module implementation begin" in stripped or "module implementation end" in stripped:
                continue
            lines.append(line)
        return "\n".join(lines).strip()
    return text.strip()
