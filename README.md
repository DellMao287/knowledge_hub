# 多Agent知识管理系统

## 快速运行

```bash
pip install -r requirements.txt

# 启动依赖服务（Neo4j / ChromaDB / Kafka）
docker-compose up -d

# 启动API服务
python -m api.main
```

## 技术栈

- **LangGraph**（Agent编排）
- **LangChain**（LLM调用）
- **FastAPI**（API服务）
- **ChromaDB / PGVector**（向量数据库）
- **Neo4j**（知识图谱）
- **Kafka**（事件流处理）
- **Docker Compose**（环境部署）

## 模块说明

| 目录              | 说明                 |
| --------------- | ------------------ |
| `agents/`       | 4个核心Agent          |
| `orchestrator/` | LangGraph流程编排      |
| `services/`     | 向量库 / 图数据库 / RAG服务 |
| `api/`          | FastAPI接口          |
| `config/`       | 配置管理               |

## 项目能力总结

该系统能够：

- 处理多格式企业文档（PDF/图片/Excel）
- 自动构建知识图谱
- 支持复杂多跳问答
- 支持文档更新自动同步
- 支持端到端Agent自动化流程
