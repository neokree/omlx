# SPDX-License-Identifier: Apache-2.0
"""One product per 3, 5 or 6-bit weight in the transcribed MLX ``qmv`` kernels.

MLX reads these weights byte by byte, so a weight that straddles two bytes costs
two products and two additions: 10 for 8 weights at 3 bits, 12 at 5 bits, and 6
for 4 weights at 6 bits. On GPUs where the arithmetic and not the memory limits
these kernels (measured on an M4 Pro, also with every weight in cache) reading
the pack as one word and taking each weight once is faster.

Every product is still exact in float32; only the order of the float32 additions
changes, so an output can differ from MLX's in the last bit. Use it only where
one-token decode and verify windows run the same header.
``OMLX_WHOLE_WEIGHT_TERMS=0`` restores MLX's additions.
"""

from __future__ import annotations

import os
import re

ENABLED = os.environ.get("OMLX_WHOLE_WEIGHT_TERMS", "1") != "0"

# bits: (weights per pack, bytes per pack, weights per word)
_PACKS = {3: (8, 3, 8), 5: (8, 5, 4), 6: (4, 3, 4)}

# Words of one pack from bytes ``w``, and of two packs from aligned ushorts ``p``.
_BYTES = {
    3: ("w[0] | (w[1] << 8) | (w[2] << 16)",),
    5: ("w[0] | (w[1] << 8) | (w[2] << 16)", "(w[2] >> 4) | (w[3] << 4) | (w[4] << 12)"),
    6: ("w[0] | (w[1] << 8) | (w[2] << 16)",),
}
_USHORTS = {
    3: ("p[0] | (p[1] << 16)", "(p[1] >> 8) | (p[2] << 8)"),
    5: (
        "p[0] | (p[1] << 16)",
        "(p[1] >> 4) | (p[2] << 12)",
        "(p[2] >> 8) | (p[3] << 8)",
        "(p[3] >> 12) | (p[4] << 4)",
    ),
    6: ("p[0] | (p[1] << 16)", "(p[1] >> 8) | (p[2] << 8)"),
}


def _terms(bits: int, words: tuple[str, ...], source: str, x: str) -> str:
    per_word = _PACKS[bits][2]
    lines = []
    for n, word in enumerate(words):
        word = re.sub(rf"{source}\[(\d)\]", rf"uint({source}[\1])", word)
        lines.append(f"{{ const uint q = {word};")
        for j in range(per_word):
            mask = ((1 << bits) - 1) << (bits * j)
            lines.append(f"accum += float(q & {mask}u) * {x}[{n * per_word + j}];")
        lines.append("}")
    return "\n".join(lines)


def _dot(bits: int, x: str, count: str) -> str:
    weights, size, _ = _PACKS[bits]
    return f"""
    if ({count} == {2 * weights}) {{
      const device ushort* p = (const device ushort*)w;
      {_terms(bits, _USHORTS[bits], "p", x)}
    }} else {{
      for (int i = 0; i < {count} / {weights}; i++) {{
        {_terms(bits, _BYTES[bits], "w", x)}
        w += {size};
        {x} += {weights};
      }}
    }}
  """


def whole_weight_terms(header: str) -> str:
    """``header`` with its 3, 5 and 6-bit input loads and dot products rewritten."""
    if not ENABLED:
        return header
    # Branches of the load and dot functions: "if (bits == B) {" up to the next one.
    parts = re.split(r"((?:else )?if \((?:BITS|bits) == \d\) \{)", header)
    for n in range(1, len(parts), 2):
        bits = int(re.search(r"== (\d)", parts[n])[1])
        if bits not in _PACKS:
            continue
        body, per_word = parts[n + 1], _PACKS[bits][2]
        if "accum +=" in body:
            x = re.search(r"\* (x_thread|xt)\[", body)[1]
            end = body.rindex("}")
            parts[n + 1] = _dot(bits, x, "N") + body[end:]
        else:
            parts[n + 1] = re.sub(
                r"x\[i \+ (\d)\] / [\d.]+f",
                lambda m: f"x[i + {m[1]}] / {float(1 << bits * (int(m[1]) % per_word))}f",
                body,
            )
            # weight 4 of a 5-bit pack starts a word: its divisor is 1.
    return "".join(parts)
