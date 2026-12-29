"""Persistent storage for CDER chapter embeddings and linked entities."""
import os
import re
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]


class Store:
    def __init__(self, create=False):
        import certifi
        import chromadb
        from neo4j import GraphDatabase, TrustCustomCAs
        from sentence_transformers import SentenceTransformer

        load_dotenv(ROOT / ".env")
        self.database = os.getenv("NEO4J_DATABASE", "neo4j")
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        self.client = chromadb.PersistentClient(path=str(ROOT / "artifacts/vector_store"))
        name = "cder_embeddings"
        self.collection = (self.client.get_or_create_collection(name) if create
                           else self.client.get_collection(name))
        uri = os.environ["NEO4J_URI"]
        if not uri.startswith("neo4j+s://"):
            raise ValueError("Use an encrypted neo4j+s:// Aura URI")
        self.driver = GraphDatabase.driver(
            uri.replace("neo4j+s://", "neo4j://", 1),
            auth=(os.environ["NEO4J_USER"], os.environ["NEO4J_PASSWORD"]),
            encrypted=True, trusted_certificates=TrustCustomCAs(certifi.where())
        )

    def run(self, statement, **params):
        with self.driver.session(database=self.database) as session:
            return session.run(statement, **params).data()

    def embed(self, text):
        return self.model.encode(text, normalize_embeddings=True)

    def nearest(self, query):
        count = min(3, self.collection.count())
        if not count:
            return []
        return self.collection.query(query_embeddings=[query.tolist()],
                                     n_results=count, include=["distances"])["ids"][0]

    def fetch(self, ids):
        if not ids:
            return {}
        result = self.collection.get(ids=ids, include=["documents", "metadatas", "embeddings"])
        return dict(zip(result["ids"], zip(result["documents"], result["metadatas"],
                                           result["embeddings"])))

    def neighbors(self, names, query):
        params = [n.lower() for n in names]
        words = [w for w in re.findall(r"[a-z]+", query.lower())
                 if len(w) >= 4 and w not in {"what", "with", "explain", "does", "from", "that"}]
        for fallback in (False, True):
            rows = self.run("""
                MATCH (e:Entity)<-[:HAS_ENTITY]-(c:Chunk)
                WHERE (NOT $fallback AND toLower(e.name) IN $names)
                   OR ($fallback AND any(w IN $words WHERE toLower(e.name) CONTAINS w))
                MATCH (c)-[:NEXT_CHUNK*0..1]-(near:Chunk)
                RETURN near.id AS id, count(DISTINCT e) AS hits
                ORDER BY hits DESC, id LIMIT 300
            """, fallback=fallback, names=params, words=words)
            if rows:
                return [r["id"] for r in rows]
        return []

    def close(self):
        self.driver.close()
