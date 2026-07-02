# Retrieval Augmented Generation Overview

Retrieval Augmented Generation, commonly called RAG, is an AI architecture that improves language model answers by retrieving relevant information from a trusted document collection before generating a response.

A RAG system usually has two major phases. The first phase is ingestion, where documents are loaded, cleaned, split into chunks, embedded as numerical vectors, and stored in a vector database. The second phase is question answering, where a user question is embedded, the most similar chunks are retrieved, and an LLM generates a grounded answer using those chunks.

RAG is useful when teams need answers from private documents, course material, company FAQs, internal policies, customer support tickets, or technical manuals. It reduces hallucination risk because the model is instructed to answer from retrieved context instead of relying only on memory.

Good RAG applications should include source citations, confidence scores, document previews, and fallback responses when the knowledge base does not contain enough information.
