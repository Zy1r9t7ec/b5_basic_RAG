# Local PDF RAG

A small retrieval-augmented generation pipeline that answers questions about a PDF without anything leaving the machine. Text extraction, embeddings, the vector store and the language model all run locally, using Ollama for the models and ChromaDB for storage. I built it in March 2026 as a from-scratch RAG exercise, using the "AI Agents Handbook" PDF as the test document.

## How it works

`main.py` does everything in one script:

1. **Extract.** `pypdf` reads the PDF page by page and concatenates the text. Pages with no extractable text (usually images) are reported and skipped.
2. **Chunk.** The text is split into fixed windows of 1000 characters with a 250-character overlap (a step of 750). Whitespace-only chunks are dropped.
3. **Embed and store.** Each chunk is embedded with an Ollama embedding model and added to a persistent ChromaDB collection on disk.
4. **Retrieve.** In the question loop, the question is embedded with the same model and the 6 nearest chunks are fetched from Chroma.
5. **Generate.** The chunks are joined into a `Context: ... Question: ... Answer using the context above:` prompt and sent to a local Ollama model, `llama3.2:3b` by default.

```mermaid
flowchart LR
    PDF --> E[pypdf text] --> C[1000-char chunks<br/>250 overlap] --> V[Ollama embeddings] --> DB[(ChromaDB<br/>on disk)]
    Q[Question] --> QE[Ollama embedding] --> DB
    DB -->|top 6 chunks| P[Prompt] --> LLM[llama3.2:3b via Ollama] --> A[Answer]
```

## Design decisions

- **Re-index only when something changed.** Embedding a whole PDF locally takes a while, so the index is persisted. To avoid answering from a stale index, the collection is stamped with an MD5 hash of the PDF path, its file size, the chunk size and the overlap. On start-up the script compares that hash and rebuilds the collection only if it differs or the collection is empty.
- **Character-based chunks with a large overlap.** Fixed-size character windows are the simplest splitter to reason about. The first version used a 150-character overlap and retrieved 2 chunks; the current one uses 250 and 6, which gives the model more surrounding text at the cost of a longer prompt.
- **No framework.** The pipeline calls `ollama` and `chromadb` directly instead of going through LangChain or LlamaIndex. The whole pipeline is about 100 lines, and every stage can be changed in place.
- **Small local model.** A 3B model keeps generation fast on a laptop. The trade-off is weaker reasoning on questions that need more than fact lookup from the retrieved text.

## Running it locally

Prerequisites: Python 3.9+ and [Ollama](https://ollama.com) running locally.

```bash
ollama pull llama3.2:3b
ollama pull mxbai-embed-large

python -m venv venv && source venv/bin/activate
pip install -r requirements.txt
```

Create a `.env` in the repo root. All four variables are required; the script has no defaults.

```text
EMBED_MODEL="mxbai-embed-large"
LLM_MODEL="llama3.2:3b"
CHROMA_PATH="./chroma_db"
PDF_NAME="AI Agents Handbook.pdf"
```

Any Ollama embedding model works (e.g. `nomic-embed-text`); delete `chroma_db/` after switching models so the index is rebuilt with the new embeddings.

```bash
python main.py
```

The first run indexes the PDF and prints progress every 10 chunks; later runs reuse the stored index. Type a question at the prompt, or `exit` to quit. To use another document, put the PDF in the repo root and change `PDF_NAME`.

## Project structure

```
main.py                  The whole pipeline: extract, chunk, embed, index, query loop
requirements.txt         ollama, chromadb, pypdf, python-dotenv
AI Agents Handbook.pdf   Sample document used for testing
chroma_db/               Created on first run (git-ignored)
```

## Next steps

- Cite the source page for each answer.
- Use a sentence-aware splitter and batch the embedding requests.
- Index several documents at once and add a small evaluation set for retrieval quality.

## License

MIT, see `LICENSE`.
