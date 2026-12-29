import unittest
from unittest.mock import Mock
import numpy as np

from index_documents import split
from src.chatbot import CDERChatbot, validate
from src.retrievers import Retriever, fuse
from src.math_normalizer import MathNormalizer


class Fixture:
    def embed(self, question):
        return np.array([1., 0.])

    def nearest(self, query):
        return ["a", "b"]

    def neighbors(self, terms, query):
        self.terms = terms
        return ["a", "b", "c"]

    def fetch(self, ids):
        passages = ["Shared memory for threads", "Thread synchronization", "MPI between nodes"]
        vectors = [[1, 0], [1, .1], [0, 1]]
        return {i: (text, dict(chapter=2, chunk_index=j), vectors[j])
                for j, (i, text) in enumerate(zip("abc", passages)) if i in ids}

    def encode(self, text, **kwargs):
        return text.split()


class PipelineTests(unittest.TestCase):
    def test_math_route(self):
        generator = Mock()
        bot = CDERChatbot(Mock(), generator)
        res = bot.process_query("Amdahl’s Law with 80% parallel and 4 cores")
        self.assertIn("2.5×", res["answer"])
        self.assertTrue(res["metadata"]["calculation"])
        generator.assert_not_called()
        bot.retriever.retrieve.assert_not_called()

    def test_fusion(self):
        self.assertEqual(fuse(["a","a","b"], ["b","c"]), ["b","a","c"])
        self.assertEqual(fuse(["a","b"], ["b","a"])[0], "a")
        self.assertEqual(fuse(["a","b"], ["b","a"], False)[0], "a")

    def test_comparison_and_attribution(self):
        db = Fixture()
        generator = Mock(return_value=("Example [Chapter 2, chunk 2] [9]", 5, 6))
        res = CDERChatbot(Retriever(db, db), generator).process_query(
            "What is the difference between shared memory and message passing in parallel computing?")
        self.assertIn("MPI", db.terms)
        meta = res["metadata"]
        self.assertEqual(meta["citations"], ["Chapter 2, chunk 2"])
        self.assertEqual(meta["retrieved_sources"][:2], ["Chapter 2, chunk 0", "Chapter 2, chunk 2"])
        self.assertEqual(meta["retrieval"]["unique_chunks"], 3)
        self.assertEqual(meta["generation"]["tokens_used"]["total"], 11)
        self.assertIn("Unverified source", res["answer"])

    def test_citations(self):
        a, refs = validate("[Chapter 4] [Chapter 1, chunk 9]", {"Chapter 4, chunk 1":"x"})
        self.assertEqual(refs, [])
        self.assertEqual(a.count("Unverified"), 2)

    def test_empty(self):
        retrieval, generator = Mock(), Mock()
        retrieval.retrieve.return_value = ({}, {})
        bot = CDERChatbot(retrieval, generator)
        self.assertIn("No supporting", bot.process_query("query")["answer"])
        generator.assert_not_called()

    def test_modes(self):
        for mode, total in [("graph-only",3), ("vector-only",2), ("no-rag",0), ("rrf",3)]:
            self.assertEqual(len(Retriever(Fixture(), Fixture()).retrieve("MPI", mode)[0]), total)

    def test_math_normalization(self):
        self.assertEqual(MathNormalizer().normalize("Sp = 1 fseq + 1− fseq p"),
                         "Sp = 1 / (fseq + (1 - fseq) / p)")

    def test_windows(self):
        text = "a"*500
        tokenizer = Mock(return_value={"offset_mapping":[(i,i+1) for i in range(len(text))]})
        self.assertEqual([len(x) for x in split(text, tokenizer)], [240,240,80])
