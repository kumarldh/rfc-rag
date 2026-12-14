"""Ingest parsed RFC chunks into the configured vector store."""

from __future__ import annotations

import logging
from pathlib import Path

from src.config import Settings, get_settings
from src.ingestion.parser import RFCChunk, parse_all_rfcs
from src.providers.factory import create_embedding, create_vector_store

logger = logging.getLogger(__name__)


def _chunk_metadata(chunk: RFCChunk) -> dict:
    return {
        "rfc_number": chunk.rfc_number,
        "rfc_title": chunk.rfc_title,
        "section_number": chunk.section_number,
        "section_title": chunk.section_title,
        "is_obsolete": chunk.is_obsolete,
        "obsoleted_by": ",".join(str(n) for n in chunk.obsoleted_by),
    }


def ingest(
    settings: Settings | None = None,
    batch_size: int = 100,
    full: bool = False,
) -> int:
    """Parse all RFCs, embed new chunks, and store in the vector store.

    By default, skips chunks already in the index (incremental).
    Pass full=True to re-embed and upsert everything.

    Returns the total number of chunks in the collection after ingestion.
    """
    s = settings or get_settings()
    rfc_dir = Path(s.rfc_dir)

    logger.info("Parsing RFCs from %s", rfc_dir)
    all_metadata, all_chunks = parse_all_rfcs(rfc_dir, max_tokens=s.chunk_max_tokens)
    logger.info("Parsed %d RFCs into %d chunks", len(all_metadata), len(all_chunks))

    emb = create_embedding(s)
    store = create_vector_store(s)

    collection_name = s.chroma_collection if s.provider_vectordb.value == "chroma" else s.qdrant_collection
    store.create_collection(collection_name, emb.dimension)

    if full:
        new_chunks = all_chunks
        logger.info("Full re-index: processing all %d chunks", len(new_chunks))
    else:
        existing_ids = store.get_existing_ids(collection_name)
        new_chunks = [c for c in all_chunks if c.node_id not in existing_ids]

        # Obsoletions may have changed — update metadata for chunks whose
        # is_obsolete or obsoleted_by differs from what's already stored.
        obsolete_updates = [c for c in all_chunks if c.node_id in existing_ids and c.is_obsolete]
        if obsolete_updates:
            logger.info("Updating obsolete metadata for %d existing chunks", len(obsolete_updates))
            for i in range(0, len(obsolete_updates), batch_size):
                batch = obsolete_updates[i : i + batch_size]
                ids = [c.node_id for c in batch]
                texts = [c.text for c in batch]
                metadatas = [_chunk_metadata(c) for c in batch]
                embeddings = emb.get_text_embeddings(texts)
                store.add_nodes(
                    collection=collection_name,
                    ids=ids,
                    embeddings=embeddings,
                    texts=texts,
                    metadatas=metadatas,
                )

        if not new_chunks:
            count = store.collection_count(collection_name)
            logger.info("No new chunks to index. Collection has %d chunks.", count)
            return count
        logger.info("Incremental: %d new chunks to index (%d already exist)", len(new_chunks), len(existing_ids))

    for i in range(0, len(new_chunks), batch_size):
        batch = new_chunks[i : i + batch_size]
        ids = [c.node_id for c in batch]
        texts = [c.text for c in batch]
        metadatas = [_chunk_metadata(c) for c in batch]

        logger.info(
            "Embedding batch %d/%d (%d chunks)",
            i // batch_size + 1,
            (len(new_chunks) + batch_size - 1) // batch_size,
            len(batch),
        )
        embeddings = emb.get_text_embeddings(texts)

        store.add_nodes(
            collection=collection_name,
            ids=ids,
            embeddings=embeddings,
            texts=texts,
            metadatas=metadatas,
        )

    count = store.collection_count(collection_name)
    logger.info("Ingestion complete: %d chunks in collection '%s'", count, collection_name)
    return count


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    parser = argparse.ArgumentParser(description="Index RFC chunks into the vector store")
    parser.add_argument("--full", action="store_true", help="Re-embed and upsert all chunks (default: incremental)")
    args = parser.parse_args()

    total = ingest(full=args.full)
    print(f"Collection now has {total} chunks")
