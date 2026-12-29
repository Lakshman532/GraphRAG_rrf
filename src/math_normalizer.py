"""
Normalize known mathematical PDF extraction errors.
"""

import re


class MathNormalizer:

    def __init__(self):
        self.rules = [
            (
                r"Sp\s*=\s*1\s+fseq\s*\+\s*1\s*[−-]\s*fseq\s+p\b",
                "Sp = 1 / (fseq + (1 - fseq) / p)"
            ),
            (
                r"Tp\s*=\s*fseq\s*·\s*W\s*·\s*tc\s*\+\s*"
                r"fpar\s*·\s*W\s*·\s*tc\s+p\b",
                "Tp = (fseq + fpar / p) * W * tc"
            )
        ]

    def normalize(self, text: str) -> str:
        """Repair recognized mathematical expressions."""

        if not text:
            return text

        for pattern, replacement in self.rules:
            text = re.sub(pattern, replacement, text)

        return text


if __name__ == "__main__":
    normalizer = MathNormalizer()

    samples = [
        "Sp = 1 fseq + 1− fseq p",
        "Tp = fseq ·W ·tc + fpar ·W ·tc p",
        "Parallel computing uses multiple processors."
    ]

    for sample in samples:
        print("\nOriginal:", sample)
        print("Normalized:", normalizer.normalize(sample))