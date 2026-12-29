"""Compute ideal fixed-workload speedup for explicit Amdahl questions."""
import re


class MathEngine:
    @staticmethod
    def amdahl_speedup(parallel_fraction: float, processors: int) -> float:
        if not 0 <= parallel_fraction <= 1:
            raise ValueError("Parallel fraction must be between 0 and 1")
        if type(processors) is not int or processors < 1:
            raise ValueError("Processor count must be a positive integer")
        return 1 / ((1 - parallel_fraction) + parallel_fraction / processors)

    def solve_query(self, query: str):
        """Return None for ambiguous inputs or unsupported phrasing."""
        text = query.casefold().replace("’", "'")
        if not re.search(r"\bamdahl\b", text) or text.count("%") != 1:
            return None
        if re.search(r"\b(?:not|except|compare|versus|vs|gustafson)\b", text):
            return None
        share = re.search(
            r"(?<![\w.,+−/-])(\d{1,3}(?:\.\d+)?)\s*%\s*"
            r"(?:of\s+(?:(?:a|the)\s+)?(?:program|code|workload)\s+)?"
            r"(?:is\s+)?(parallelizable|parallelisable|parallel|serial|sequential)\b",
            text,
        )
        count = re.search(r"(?<![\w.,+−/-])(\d{1,9})\s*(?:processors?|cores?|cpus?)\b", text)
        if not share or not count or len(re.findall(r"\d+(?:\.\d+)?", text)) != 2:
            return None
        percent = float(share[1])
        processors = int(count[1])
        if percent > 100 or processors == 0:
            return None
        if share[2] in {"serial", "sequential"}:
            percent = 100 - percent
        fraction = percent / 100
        return {
            "formula": "Amdahl's Law",
            "parallel_fraction": fraction,
            "sequential_fraction": (100 - percent) / 100,
            "processors": processors,
            "speedup": round(self.amdahl_speedup(fraction, processors), 4),
        }

    def answer(self, query: str):
        result = self.solve_query(query)
        if result is None:
            return None
        p = result["parallel_fraction"]
        n = result["processors"]
        s = result["sequential_fraction"]
        return (
            f"**Ideal speedup: {result['speedup']}×**\n\n"
            f"With {p:.6g} of the work parallelizable, {s:.6g} runs sequentially. "
            f"The parallel part is split evenly across {n} processors.\n\n"
            f"Amdahl's Law gives S = 1 / ({s:.6g} + {p:.6g} / {n}). "
            "This assumes a fixed workload and no parallelization overhead."
        )
