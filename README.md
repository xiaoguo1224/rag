# Web Hybrid RAG Agent

一个基于最新 FastAPI、LangChain、Ollama 与 Qdrant 的网页抓取混合检索 RAG 智能体系统，内置前端页面。

## 功能

- 网页抓取与文档切分
- Qdrant 稠密检索 + BM25 稀疏检索 + Ensemble 混合检索
- 通过 Ollama 调用重排模型进行文档打分
- 基于最新 LangChain 生态的 ReAct Agent
- SQLite 持久化多用户多会话聊天记录
- FastAPI 接口：`/ingest/web`、`/chat`、`/health`
- 内置单页前端：`/`

## 安装

```bash
.venv\Scripts\python.exe -m pip install -e .[dev]
```

将 `.env.example` 复制为 `.env` 后按本机服务修改配置。

## 运行

```bash
.venv\Scripts\python.exe -m uvicorn app.main:app --reload
```

## 接口示例

### 抓取网页

```bash
curl -X POST http://127.0.0.1:8000/ingest/web \
  -H "Content-Type: application/json" \
  -d "{\"url\": \"https://example.com\", \"collection_name\": \"default_knowledge_base\"}"
```

### 多轮对话

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H "Content-Type: application/json" \
  -d "{\"user_id\": \"alice\", \"session_id\": \"demo\", \"message\": \"总结一下刚刚抓取的网页\"}"
```

浏览器访问 `http://127.0.0.1:8000/` 可直接使用前端页面进行网页抓取和多轮聊天。

## 说明

- 依赖版本已更新到当前最新稳定版。
- 由于 Ollama 目前没有原生 rerank API，本项目通过 Ollama chat 调用重排模型，让模型输出结构化相关性分数并完成排序。

## 测试

```bash
.venv\Scripts\python.exe -m pytest
```
