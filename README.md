# GraphRAG Assistant

Ask questions about parallel and distributed computing in a single Chainlit chat. The assistant searches textbook passages with MiniLM and Neo4j, combines rankings by chunk ID, and sends selected evidence to a local Qwen model. Open **Response details** to inspect the excerpts that reached the model.

## Engineering skills

| Area | Implementation |
| --- | --- |
| Python backend | Session management, asynchronous UI calls and deterministic calculations |
| Information retrieval | MiniLM embeddings, cosine similarity, query expansion and weighted reciprocal rank fusion |
| Data modeling | Neo4j and Cypher for connected concepts, ChromaDB for passage embeddings |
| Testing | Python unit tests, retrieval comparisons and source-label validation |

[Retrieval code](src/retrievers.py) · [Answer pipeline](src/chatbot.py) · [Test suite](tests/) · [Evaluation script](evaluate.py)

## Run on Windows

Use Python 3.11–3.13, Git, Ollama, and a dedicated Neo4j Aura database. Run commands from the repository root. The first run downloads MiniLM and a tokenizer vocabulary. Neo4j Aura requires internet access.

~~~powershell
git clone https://github.com/Lakshman532/GraphRAG_rrf.git
Set-Location GraphRAG_rrf
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
ollama pull qwen2.5:3b
Copy-Item .env.example .env
code .env
~~~

Enter the Aura URI, user, password and database in the local .env file. Keep Ollama running on 127.0.0.1:11434. No OpenAI key is needed.

**Existing GraphRAG installation** — keep the old folder intact. Stop Chainlit before copying its artifacts/vector_store directory into the same location in this clone. Use the matching Neo4j database and a compatible ChromaDB version. Back up the index before opening it with another version. Skip indexing when reusing the original paired stores.

**Fresh installation** — supply PDFs you have permission to use in data/cder_chapters as chapter1.pdf, chapter2.pdf, etc. With an empty local index and a separate empty graph, run:

~~~powershell
python index_documents.py
~~~

This builds both indexes. Chunks use up to 240 MiniLM tokens with 30-token overlap. Indexing sends document names, chunk identifiers and concept relationships to Aura. PDF passages and embeddings stay in ChromaDB. Changed files produce new IDs. Use clean stores for a rebuild to avoid stale records. Scanned PDFs need OCR first.

Start the UI and open http://localhost:8000 once:

~~~powershell
python -m chainlit run frontend/app.py --host 127.0.0.1 --port 8000
~~~

## How answers are produced

1. The rule-based extractor recognizes domain concepts. Controlled expansion adds related terms such as MPI for message passing.
2. Neo4j selects entity-linked chunks and neighboring chunks. Keyword matching provides a fallback. Cosine similarity reranks up to 300 candidates using stored embeddings.
3. Weighted reciprocal rank fusion adds 0.6/(60 + vector rank) and 0.4/(60 + graph rank) for each available result. The vector list contains up to three IDs and the graph list up to ten. Comparison questions reserve evidence for two recognized concepts where possible.
4. The assistant repairs two known PDF equation patterns and packs complete passages within an approximate 1,200-token budget. Qwen uses its own tokenizer. Missing evidence produces an explicit message.
5. Cited labels must match supplied chapter and chunk numbers. This verifies source availability only. Check the excerpt for factual support. The retrieved list includes uncited evidence.

**Example** — ask “Using Amdahl's Law, calculate the speedup when 80% of a program is parallelizable and 4 processors are used.” Python computes 1 / (0.2 + 0.8 / 4) = **2.5×**. This route bypasses generation and uses no textbook citation. It accepts common explicit percentage and processor-count patterns. Ambiguous percentage questions request clarification. General math remains subject to model errors.

## Testing and evaluation

~~~powershell
python -m unittest discover -s tests -v
python evaluate.py --limit 1
python evaluate.py --modes no-rag vector-only graph-only rrf hybrid
~~~

Unit tests use fixtures without external services. The last command runs five questions across five modes, including an unweighted RRF baseline. It records each answer, timing, available excerpts, source labels and token counts under artifacts/evaluation-*.jsonl. Keep these files private. Startup time is excluded. Errors are recorded separately. Review factual correctness and citation support manually before reporting accuracy. No performance claim is made for unmeasured runs.

## Project background

Educational adaptation inspired by [Rithvik-d’s Graph RAG project for parallel and distributed computing](https://github.com/Rithvik-d/Enhanced-Parallel-and-Distributed-Computing-Learning-through-Graph-RAG). This edition uses the custom local extractor, query expansion, equation repairs and single-response frontend developed during the project, with a rewritten storage and retrieval pipeline. Course PDFs, original datasets, local credentials and upstream deployment scripts are excluded. This edition targets local Ollama and Aura. It does not include the upstream OpenAI provider or Docker setup.

## More projects by Lakshman Chillapalli

- [NetScope](https://github.com/Lakshman532/NetScope) · Windows network diagnostics
- [Digital Dumpster](https://github.com/Lakshman532/Digital-Dumpster) · Web reporting prototype
