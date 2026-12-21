# How RAG is built, and what this project chose

Researched December 2026. Most comparisons online are blogs or vendor reports, so treat numbers as hints, not guarantees.

RAG has two halves. **Indexing:** read files, cut them into chunks, turn each chunk into a vector. **Asking:** find the best chunks, then have a language model answer from them only.

| Step | What the sources say | Choice here |
|---|---|---|
| Parsing | No parser wins everywhere; start light, go heavier only if tables or layouts hurt results ([comparison](https://dev.to/dmaxdev/markitdown-vs-docling-vs-marker-pdf-to-markdown-for-llms-571o)) | pypdfium2 for PDF, MarkItDown for Office, Tesseract for scans, Whisper for audio |
| Chunk context | Adding context to each chunk before indexing cut failed retrievals by 35%, by 49% with contextual BM25, and by 67% with reranking, in Anthropic's own tests ([source](https://www.anthropic.com/engineering/contextual-retrieval)) | Each chunk is labelled with its file path, page/slide/time and heading |
| Search | Keyword and vector search fail in different ways, so run both and merge | SQLite FTS5 (BM25) + vectors, merged with reciprocal rank fusion |
| Embeddings | Qwen3-Embedding-0.6B: 100+ languages, Apache 2.0, ahead of BGE-M3 in Qwen's own table ([source](https://qwenlm.github.io/blog/qwen3-embedding)) | Qwen3-Embedding-0.6B |
| Reranking | A cross-encoder re-scores the first candidates for precision | bge-reranker-v2-m3: Qwen reports a higher score for its own reranker, but this one loads directly as a standard cross-encoder |
| Answering | Colab includes Gemini with no API key ([source](https://medium.com/google-colab/introducing-google-colab-ai-the-easiest-way-to-use-generative-ai-in-colab-no-setup-required-eee01230e0cf)) | `google.colab.ai`, newest Flash model |

**Not the same as Anthropic's method:** they have a language model write a short context for every chunk. Here the label comes from the file itself, which is free and instant but weaker, so don't expect the same percentages.

## Other decisions

- **One SQLite file, no vector database.** Easy to move and back up. Search compares every vector, which is exact.
- **Work on local disk, copy to Drive.** The index is copied to Drive every 10 minutes and at the end, so a disconnect loses little.
- **Tables repeat their header row in every chunk,** so numbers keep their column names.

## Known limits

- Complex PDF tables and multi-column pages can come out jumbled. Docling is the next thing to try.
- Search quality has not been measured on a real collection. A list of 20-30 real questions with the right file for each would show it.
- Each question stands alone; follow-ups like "and the second one?" don't see earlier questions.
