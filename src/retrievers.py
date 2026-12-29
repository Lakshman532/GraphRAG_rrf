"""Fuse ranked chunk IDs before formatting any presentation text."""
import re
import numpy as np

from .local_entity_extractor import LocalEntityExtractor
from .query_expander import QueryExpander
from .math_normalizer import MathNormalizer


def fuse(vector, graph, weighted=True, k=60):
    if k <= 0:
        raise ValueError("RRF constant must be positive")
    scores = {}
    for ids, weight in ((vector, 0.6), (graph, 0.4)):
        for rank, key in enumerate(dict.fromkeys(ids), 1):
            scores[key] = scores.get(key, 0) + (weight if weighted else 1) / (k + rank)
    return sorted(scores, key=lambda key: (-scores[key], key))


def rank(rows, query):
    if not rows:
        return []
    matrix = np.asarray([r[2] for r in rows.values()], dtype=float)
    norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(query)
    scores = dict(zip(rows, matrix @ query / np.maximum(norms, 1e-12)))
    return sorted(rows, key=lambda key: (-scores[key], key))


class Retriever:
    def __init__(self, store, tokenizer):
        self.db = store
        self.encoder = tokenizer
        self.entities = LocalEntityExtractor()
        self.expand = QueryExpander()
        self.normalize = MathNormalizer().normalize

    def retrieve(self, query, mode):
        if mode == "no-rag":
            return {}, {"chunks_retrieved": 0}
        embedding = self.db.embed(query)
        vector = [] if mode == "graph-only" else self.db.nearest(embedding)
        names = [x["name"] for x in self.entities.extract_entities(query)]
        expanded = self.expand.expand(names)
        ids = [] if mode == "vector-only" else self.db.neighbors(expanded, query)
        rows = self.db.fetch(list(dict.fromkeys(vector + ids)))
        candidates = {i: rows[i] for i in ids if i in rows}
        graph = rank(candidates, embedding)[:10]
        priority = []
        if candidates and re.search(r"\b(differences?|compare|versus|vs|contrast|distinguish)\b", query, re.I):
            lower = query.lower().replace("’", "'")
            ordered = sorted(names, key=lambda n: lower.index(n.lower()) if n.lower() in lower else len(lower))
            for name in ordered[:2]:
                terms = self.expand.expand([name])
                pattern = r"\b(?:" + "|".join(map(re.escape, terms)) + r")\b"
                hits = {i: row for i, row in candidates.items()
                        if i not in priority and re.search(pattern, row[0], re.I)}
                if hits:
                    priority.append(rank(hits, self.db.embed(" ".join(terms)))[0])
            graph = list(dict.fromkeys(priority + graph))[:10]
        ranked = fuse(vector, graph, weighted=mode != "rrf")
        # Reserve comparison evidence even when vector matches dominate RRF.
        sources = {}
        budget = 1200
        for key in dict.fromkeys(priority + ranked):
            if key not in rows:
                continue
            text, meta, _ = rows[key]
            chapter = str(meta.get("chapter", ""))
            if not chapter.isdigit():
                continue
            label = f"Chapter {chapter}, chunk {meta['chunk_index']}"
            passage = self.normalize(text)
            cost = len(self.encoder.encode(f"[{label}]\n{passage}\n\n", disallowed_special=()))
            if cost <= budget and label not in sources:
                sources[label] = passage
                budget -= cost
        return sources, {"chunks_retrieved": len(vector) + len(graph),
                         "unique_chunks": len(ranked), "used_chunks": len(sources),
                         "context_tokens": 1200 - budget, "graph_candidates": len(ids)}
