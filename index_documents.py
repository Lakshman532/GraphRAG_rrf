"""Build both stores from authorized chapterN.pdf files in one pass."""
import hashlib
import re

from src.local_entity_extractor import LocalEntityExtractor
from src.store import Store, ROOT


def split(text, tokenizer):
    offsets = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True,
                        truncation=False, verbose=False)["offset_mapping"]
    for start in range(0, len(offsets), 210):
        end = min(start + 240, len(offsets))
        yield text[offsets[start][0]:offsets[end - 1][1]]
        if end == len(offsets):
            break


def build(db, path):
    from pypdf import PdfReader
    chapter = int(re.fullmatch(r"chapter(\d+)\.pdf", path.name, re.I)[1])
    text = "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    if not text.strip():
        raise ValueError(f"No readable text in {path.name}")
    doc = "doc_" + hashlib.sha256(path.read_bytes()).hexdigest()[:20]
    extractor = LocalEntityExtractor()
    rows = []
    for i, passage in enumerate(split(text, db.model.tokenizer)):
        entities = [{"name": e["name"], "id": "entity_" + e["name"].lower().replace(" ", "_"),
                     "type": e["type"]} for e in extractor.extract_entities(passage)]
        rows.append({"id": f"{doc}_chunk_{i}", "index": i, "text": passage,
                     "entities": entities, "previous": rows[-1]["id"] if rows else None})
    if not rows:
        raise ValueError(f"No chunks in {path.name}")
    for start in range(0, len(rows), 32):
        batch = rows[start:start + 32]
        texts = [r["text"] for r in batch]
        db.collection.upsert(ids=[r["id"] for r in batch], documents=texts,
            embeddings=db.model.encode(texts, normalize_embeddings=True).tolist(),
            metadatas=[dict(source=path.name, chapter=chapter, chunk_index=r["index"],
                            doc_id=doc) for r in batch])
        db.run("""
            MERGE (d:Document {id: $doc}) SET d.filename = $filename
            WITH d UNWIND $rows AS row
            MERGE (c:Chunk {id: row.id}) SET c.chunk_index = row.index
            MERGE (c)-[:PART_OF]->(d)
            FOREACH (item IN row.entities |
                MERGE (e:Entity {id: item.id}) SET e.name = item.name, e.type = item.type
                MERGE (c)-[:HAS_ENTITY]->(e))
            WITH c, row WHERE row.previous IS NOT NULL
            MERGE (prev:Chunk {id: row.previous})
            MERGE (prev)-[:NEXT_CHUNK]->(c)
        """, doc=doc, filename=path.name,
               rows=[{k:v for k,v in r.items() if k != "text"} for r in batch])
    print(path.name, len(rows), "chunks")


if __name__ == "__main__":
    paths = sorted((ROOT / "data/cder_chapters").glob("chapter*.pdf"))
    if not paths:
        raise SystemExit("Add chapter1.pdf, chapter2.pdf, ... under data/cder_chapters/")
    db = Store(create=True)
    try:
        for path in paths:
            build(db, path)
    finally:
        db.close()
