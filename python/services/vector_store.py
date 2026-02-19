"""
向量存储服务 — 支持 ChromaDB / PGVector 双后端

职责:
  1. 文档块向量化 (Embedding)
  2. 向量存储 & 检索
  3. 按 doc_id 删除（支持增量更新）
  4. 批量操作优化
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, List, Tuple

from langchain_openai import OpenAIEmbeddings

from agents.doc_parser_agent import DocumentChunk
from config import settings
from utils import get_logger, retry_on_failure

logger = get_logger(__name__)


class VectorStoreService:
    """向量库统一接口，底层可切换 ChromaDB / PGVector"""

    def __init__(self) -> None:
        self.embeddings = OpenAIEmbeddings(
            model=settings.embedding_model,
            api_key=settings.openai_api_key,
            base_url=str(settings.openai_base_url),
            request_timeout=settings.llm_timeout,
        )
        self._store: Any = None
        self._backend = settings.vector_store_type.value
        self._collection_name = (
            settings.chroma_collection_name
            if settings.vector_store_type == settings.VectorStoreType.CHROMA
            else settings.pgvector_collection_name
        )
        self._batch_size = 100  # 批量处理大小

    # ── initialization ───────────────────────────────────────

    async def init(self) -> None:
        if self._backend == "chroma":
            await self._init_chroma()
        else:
            await self._init_pgvector()
        logger.info(f"VectorStoreService initialized with {self._backend} backend")

    async def _init_chroma(self) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings
        
        client = chromadb.HttpClient(
            host=settings.chroma_host,
            port=settings.chroma_port,
            settings=ChromaSettings(allow_reset=False),
        )
        self._store = client.get_or_create_collection(
            name=self._collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    async def _init_pgvector(self) -> None:
        from langchain_community.vectorstores import PGVector
        self._store = PGVector(
            connection_string=settings.pgvector_dsn,
            collection_name=self._collection_name,
            embedding_function=self.embeddings,
        )

    # ── CRUD ─────────────────────────────────────────────────

    async def add_chunks(self, chunks: List[DocumentChunk]) -> int:
        """向量化并存储文档块"""
        if not chunks:
            return 0

        start = time.time()
        total_added = 0

        # 分批处理
        for i in range(0, len(chunks), self._batch_size):
            batch = chunks[i : i + self._batch_size]
            added = await self._add_chunks_batch(batch)
            total_added += added

        logger.debug(
            "Added chunks to vector store",
            extra={
                "count": total_added,
                "duration_ms": (time.time() - start) * 1000,
                "batch_size": self._batch_size,
            },
        )
        return total_added

    async def _add_chunks_batch(self, chunks: List[DocumentChunk]) -> int:
        """批量添加文档块（内部方法）"""
        texts = [c.content for c in chunks]
        ids = [c.chunk_id for c in chunks]
        metadatas = [
            {
                "doc_id": c.doc_id,
                "doc_type": c.doc_type.value,
                "source": c.metadata.get("source", ""),
                "chunk_index": c.chunk_index,
                "char_start": c.metadata.get("char_start", 0),
                "char_end": c.metadata.get("char_end", len(c.content)),
            }
            for c in chunks
        ]

        if self._backend == "chroma":
            # 预计算向量（异步）
            vectors = await self.embeddings.aembed_documents(texts)
            self._store.upsert(ids=ids, embeddings=vectors, documents=texts, metadatas=metadatas)
        else:
            await self._store.aadd_texts(texts=texts, metadatas=metadatas, ids=ids)

        return len(chunks)

    @retry_on_failure(max_attempts=3, backoff_factor=1.0)
    async def search(self, query: str, top_k: int = 5) -> List[Tuple[dict, float]]:
        """语义搜索，返回 (文档, 分数) 列表"""
        start = time.time()
        
        if self._backend == "chroma":
            q_vec = await self.embeddings.aembed_query(query)
            results = self._store.query(
                query_embeddings=[q_vec],
                n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            out: List[Tuple[dict, float]] = []
            docs = results.get("documents", [[]])[0]
            metas = results.get("metadatas", [[]])[0]
            dists = results.get("distances", [[]])[0]
            for doc, meta, dist in zip(docs, metas, dists):
                score = 1.0 - dist  # cosine distance → similarity
                out.append(({
                    "content": doc,
                    "source": meta.get("source", ""),
                    "metadata": meta,
                }, score))
        else:
            results = await self._store.asimilarity_search_with_score(query, k=top_k)
            out = [
                ({
                    "content": doc.page_content,
                    "source": doc.metadata.get("source", ""),
                    "metadata": doc.metadata,
                }, score)
                for doc, score in results
            ]
        
        logger.debug(
            "Vector search completed",
            extra={
                "query_length": len(query),
                "results_count": len(out),
                "duration_ms": (time.time() - start) * 1000,
            },
        )
        return out

    async def search_batch(self, queries: List[str], top_k: int = 5) -> List[List[Tuple[dict, float]]]:
        """
        批量语义搜索 — 优化性能
        """
        if not queries:
            return []

        start = time.time()
        
        # 并行执行多个查询
        tasks = [self.search(query, top_k) for query in queries]
        results = await asyncio.gather(*tasks)

        logger.debug(
            "Batch vector search completed",
            extra={
                "queries_count": len(queries),
                "duration_ms": (time.time() - start) * 1000,
            },
        )
        return results

    async def delete_by_doc_id(self, doc_id: str) -> int:
        """按 doc_id 删除所有相关向量"""
        start = time.time()
        
        if self._backend == "chroma":
            existing = self._store.get(where={"doc_id": doc_id}, include=[])
            ids = existing.get("ids", [])
            if ids:
                self._store.delete(ids=ids)
            count = len(ids)
        else:
            # PGVector 删除需要遍历
            count = 0
            # TODO: 实现 PGVector 的批量删除
        
        logger.debug(
            "Deleted vectors by doc_id",
            extra={
                "doc_id": doc_id,
                "count": count,
                "duration_ms": (time.time() - start) * 1000,
            },
        )
        return count

    async def delete_by_ids(self, ids: List[str]) -> int:
        """按 ID 批量删除向量"""
        if not ids:
            return 0

        start = time.time()
        
        if self._backend == "chroma":
            self._store.delete(ids=ids)
            count = len(ids)
        else:
            count = 0
            # TODO: 实现 PGVector 的批量删除
        
        logger.debug(
            "Deleted vectors by ids",
            extra={
                "count": count,
                "duration_ms": (time.time() - start) * 1000,
            },
        )
        return count

    # ── stats ────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        """获取向量库统计信息"""
        if self._backend == "chroma":
            count = self._store.count()
            return {
                "backend": "chroma",
                "total_vectors": count,
                "collection": self._collection_name,
            }
        return {
            "backend": "pgvector",
            "collection": self._collection_name,
        }

    # ── advanced ─────────────────────────────────────────────

    async def get_by_ids(self, ids: List[str]) -> List[dict]:
        """按 ID 获取向量文档"""
        if self._backend == "chroma":
            results = self._store.get(ids=ids, include=["documents", "metadatas"])
            docs = results.get("documents", [])
            metas = results.get("metadatas", [])
            return [
                {"content": doc, "metadata": meta}
                for doc, meta in zip(docs, metas)
            ]
        return []

    async def update_chunk(self, chunk: DocumentChunk) -> bool:
        """更新单个文档块"""
        try:
            await self.delete_by_ids([chunk.chunk_id])
            await self.add_chunks([chunk])
            return True
        except Exception as e:
            logger.error(f"Failed to update chunk {chunk.chunk_id}", exc_info=e)
            return False
