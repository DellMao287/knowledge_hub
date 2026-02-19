"""
知识图谱服务 — Neo4j 图数据库操作

职责:
  1. 实体 (Node) CRUD — 带版本号和时间戳
  2. 关系 (Relationship) CRUD
  3. Cypher 查询执行
  4. 子图检索（多跳遍历）
  5. 按来源删除（支持增量更新）
  6. 批量操作优化（性能关键）
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, List

from agents.knowledge_extract_agent import Entity, Relation
from config import settings
from utils import get_logger, retry_on_failure

logger = get_logger(__name__)


class KnowledgeGraphService:
    """Neo4j 知识图谱服务"""

    def __init__(self) -> None:
        self._driver: Any = None
        self._session_pool_size = settings.neo4j_max_connection_pool_size

    # ── lifecycle ────────────────────────────────────────────

    async def init(self) -> None:
        from neo4j import AsyncGraphDatabase
        
        self._driver = AsyncGraphDatabase.driver(
            str(settings.neo4j_uri),
            auth=(settings.neo4j_user, settings.neo4j_password),
            max_connection_pool_size=self._session_pool_size,
            connection_timeout=settings.neo4j_connection_timeout,
        )
        await self._ensure_indexes()
        logger.info("KnowledgeGraphService initialized", extra={"pool_size": self._session_pool_size})

    async def close(self) -> None:
        if self._driver:
            await self._driver.close()
            logger.info("KnowledgeGraphService closed")

    async def _ensure_indexes(self) -> None:
        """创建常用索引以加速查询"""
        index_queries = [
            "CREATE INDEX IF NOT EXISTS FOR (n:Entity) ON (n.name)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Entity) ON (n.type)",
            "CREATE INDEX IF NOT EXISTS FOR (n:Entity) ON (n.source)",
            "CREATE INDEX IF NOT EXISTS FOR ()-[r]->() ON (r.source)",
            "CREATE FULLTEXT INDEX IF NOT EXISTS entity_search FOR (n:Entity) ON EACH [n.name, n.description]",
        ]
        async with self._driver.session() as session:
            for q in index_queries:
                await session.run(q)
        logger.debug("Indexes ensured")

    # ── entity operations ────────────────────────────────────

    @retry_on_failure(max_attempts=3, backoff_factor=1.0)
    async def upsert_entity(self, entity: Entity, version: int = 1, source: str = "") -> None:
        """
        创建或更新实体节点 — MERGE 语义
        带版本号和时间戳，支持增量更新追踪
        """
        cypher = """
        MERGE (e:Entity {name: $name})
        ON CREATE SET
            e.type = $type,
            e.description = $description,
            e.version = $version,
            e.source = $source,
            e.created_at = $now,
            e.updated_at = $now
        ON MATCH SET
            e.description = CASE WHEN $description <> '' THEN $description ELSE e.description END,
            e.version = $version,
            e.updated_at = $now
        """
        async with self._driver.session() as session:
            await session.run(cypher, {
                "name": entity.name,
                "type": entity.type,
                "description": entity.description,
                "version": version,
                "source": source,
                "now": int(time.time()),
            })

    async def upsert_entities_batch(self, entities: List[Entity], version: int = 1, source: str = "") -> int:
        """
        批量插入或更新实体 — 优化性能
        """
        if not entities:
            return 0
        
        start = time.time()
        cypher = """
        UNWIND $entities AS entity
        MERGE (e:Entity {name: entity.name})
        ON CREATE SET
            e.type = entity.type,
            e.description = entity.description,
            e.version = $version,
            e.source = $source,
            e.created_at = $now,
            e.updated_at = $now
        ON MATCH SET
            e.description = CASE WHEN entity.description <> '' THEN entity.description ELSE e.description END,
            e.version = $version,
            e.updated_at = $now
        RETURN count(e) AS count
        """
        
        entities_data = [
            {"name": e.name, "type": e.type, "description": e.description}
            for e in entities
        ]
        
        async with self._driver.session() as session:
            result = await session.run(cypher, {
                "entities": entities_data,
                "version": version,
                "source": source,
                "now": int(time.time()),
            })
            record = await result.single()
            count = record["count"] if record else 0
        
        logger.debug(
            "Batch upsert entities completed",
            extra={"count": count, "duration_ms": (time.time() - start) * 1000}
        )
        return count

    @retry_on_failure(max_attempts=3, backoff_factor=1.0)
    async def add_relation(self, relation: Relation, source: str = "") -> None:
        """创建实体间关系"""
        rel_type = relation.relation.upper().replace(" ", "_")
        cypher = f"""
        MATCH (h:Entity {{name: $head}})
        MATCH (t:Entity {{name: $tail}})
        MERGE (h)-[r:{rel_type}]->(t)
        SET r.confidence = $confidence, r.source = $source, r.updated_at = $now
        """
        async with self._driver.session() as session:
            await session.run(cypher, {
                "head": relation.head,
                "tail": relation.tail,
                "confidence": relation.confidence,
                "source": source,
                "now": int(time.time()),
            })

    async def add_relations_batch(self, relations: List[Relation], source: str = "") -> int:
        """
        批量添加关系 — 优化性能
        """
        if not relations:
            return 0
        
        start = time.time()
        success_count = 0
        
        # 按关系类型分组处理
        rel_groups: dict[str, List[Relation]] = {}
        for rel in relations:
            rel_type = rel.relation.upper().replace(" ", "_")
            if rel_type not in rel_groups:
                rel_groups[rel_type] = []
            rel_groups[rel_type].append(rel)
        
        for rel_type, rels in rel_groups.items():
            cypher = f"""
            UNWIND $relations AS rel
            MATCH (h:Entity {{name: rel.head}})
            MATCH (t:Entity {{name: rel.tail}})
            MERGE (h)-[r:{rel_type}]->(t)
            SET r.confidence = rel.confidence, r.source = $source, r.updated_at = $now
            RETURN count(r) AS count
            """
            
            rels_data = [
                {"head": r.head, "tail": r.tail, "confidence": r.confidence}
                for r in rels
            ]
            
            async with self._driver.session() as session:
                result = await session.run(cypher, {
                    "relations": rels_data,
                    "source": source,
                    "now": int(time.time()),
                })
                record = await result.single()
                success_count += record["count"] if record else 0
        
        logger.debug(
            "Batch add relations completed",
            extra={"count": success_count, "duration_ms": (time.time() - start) * 1000}
        )
        return success_count

    # ── query operations ─────────────────────────────────────

    async def execute_cypher(self, cypher: str, params: dict | None = None) -> list[dict]:
        """执行任意 Cypher 查询"""
        async with self._driver.session() as session:
            result = await session.run(cypher, params or {})
            records = await result.data()
            return records

    async def get_entity(self, name: str) -> dict | None:
        """查询单个实体"""
        cypher = "MATCH (e:Entity {name: $name}) RETURN e"
        records = await self.execute_cypher(cypher, {"name": name})
        return records[0] if records else None

    async def get_entities_by_type(self, entity_type: str, limit: int = 100) -> list[dict]:
        """按类型查询实体"""
        cypher = """
        MATCH (e:Entity {type: $type})
        RETURN e.name AS name, e.type AS type, e.description AS description
        LIMIT $limit
        """
        return await self.execute_cypher(cypher, {"type": entity_type, "limit": limit})

    async def get_neighbors(self, entity_name: str, hops: int = 2) -> list[dict]:
        """
        多跳子图检索 — GraphRAG 的核心能力
        从指定实体出发，遍历 N 跳内的所有关联实体和关系
        """
        cypher = f"""
        MATCH path = (start:Entity {{name: $name}})-[*1..{hops}]-(neighbor)
        RETURN
            start.name AS source,
            [r IN relationships(path) | type(r)] AS relations,
            neighbor.name AS target,
            neighbor.type AS target_type,
            neighbor.description AS target_desc
        LIMIT 50
        """
        return await self.execute_cypher(cypher, {"name": entity_name})

    async def search_entities(self, keyword: str, limit: int = 20) -> list[dict]:
        """模糊搜索实体（使用全文索引）"""
        cypher = """
        CALL db.index.fulltext.queryNodes('entity_search', $keyword) YIELD node, score
        RETURN node.name AS name, node.type AS type, node.description AS description, score
        ORDER BY score DESC
        LIMIT $limit
        """
        return await self.execute_cypher(cypher, {"keyword": keyword, "limit": limit})

    async def find_shortest_path(self, from_entity: str, to_entity: str, max_hops: int = 5) -> list[dict]:
        """查找两个实体之间的最短路径"""
        cypher = """
        MATCH path = shortestPath(
            (a:Entity {name: $from})-[*..$max_hops]-(b:Entity {name: $to})
        )
        RETURN
            [n IN nodes(path) | n.name] AS nodes,
            [r IN relationships(path) | type(r)] AS relations
        LIMIT 5
        """
        return await self.execute_cypher(cypher, {
            "from": from_entity,
            "to": to_entity,
            "max_hops": max_hops,
        })

    # ── delete operations ────────────────────────────────────

    @retry_on_failure(max_attempts=3, backoff_factor=1.0)
    async def delete_by_source(self, source: str) -> int:
        """按来源删除所有实体和关系（增量更新时先删再建）"""
        cypher = """
        MATCH (e:Entity {source: $source})
        DETACH DELETE e
        RETURN count(e) AS deleted
        """
        records = await self.execute_cypher(cypher, {"source": source})
        return records[0].get("deleted", 0) if records else 0

    async def delete_entities_batch(self, entity_names: List[str]) -> int:
        """批量删除实体"""
        if not entity_names:
            return 0
        
        cypher = """
        UNWIND $names AS name
        MATCH (e:Entity {name: name})
        DETACH DELETE e
        RETURN count(e) AS deleted
        """
        records = await self.execute_cypher(cypher, {"names": entity_names})
        return records[0].get("deleted", 0) if records else 0

    # ── stats ────────────────────────────────────────────────

    async def get_stats(self) -> dict:
        """获取图谱统计信息"""
        entity_count = await self.execute_cypher("MATCH (e:Entity) RETURN count(e) AS cnt")
        rel_count = await self.execute_cypher("MATCH ()-[r]->() RETURN count(r) AS cnt")
        type_stats = await self.execute_cypher("""
            MATCH (e:Entity)
            RETURN e.type AS type, count(e) AS count
            ORDER BY count DESC
        """)
        
        return {
            "total_entities": entity_count[0]["cnt"] if entity_count else 0,
            "total_relations": rel_count[0]["cnt"] if rel_count else 0,
            "entities_by_type": {stat["type"]: stat["count"] for stat in type_stats},
        }
