# 网页爬取与混合检索 RAG 智能体系统 (Web-Scraping Hybrid RAG Agent System)

## 1. 项目概述
本项目旨在构建一个基于本地 Ollama 模型的检索增强生成 (RAG) 智能体系统。系统能够自主抓取网页、进行混合检索（稠密+稀疏）与重排。同时，系统支持**多人并发访问**、**多轮上下文对话**，并将聊天记录**持久化存储**到数据库中。

## 2. 技术栈与依赖规范
- **开发语言**: Python 3.12+
- **核心框架**: LangChain (严格使用最新 LCEL 声明式语法)
- **大模型 (LLM/Embedding)**: `qwen3:8b` / `bge-m3:latest` (基于 `langchain_ollama`)
- **Reranker**: `bbjson/bge-reranker-base:latest` (本地 HTTP 调用)
- **向量数据库**: Qdrant (持久化)
- **记忆持久化**: `SQLAlchemy` + `langchain_community.chat_message_histories.SQLChatMessageHistory` (使用 SQLite 进行本地持久化)
- **其他**: `BeautifulSoup4`, `rank_bm25`

## 3. 核心模块设计与编码要求

### 模块 A: 数据采集与处理 (Data Ingestion)
- **要求**: 使用 `WebBaseLoader` 和 `RecursiveCharacterTextSplitter`（`chunk_size=800`, `chunk_overlap=100`），返回 `List[Document]`。

### 模块 B: 混合检索器 (Hybrid Retriever)
- **要求**: 初始化 `QdrantVectorStore` 和 `BM25Retriever`，使用 `EnsembleRetriever` 融合（权重 0.4 Sparse : 0.6 Dense）。

### 模块 C: 本地重排器 (Local Reranker)
- **要求**: 继承 `BaseDocumentCompressor` 构建自定义 Reranker。通过本地 API 调用 `bge-reranker-base` 打分并截断 Top-K。

### 模块 D: 工具与智能体定义 (Agent Definition)
- **要求**: 
  - 将模块 A-C 的 RAG 流程封装为 LangChain `Tool`。
  - **核心准则**: 必须使用 `langchain.agents.create_react_agent` 构建 Agent，绝对禁止使用已废弃的 `langgraph.prebuilt` 中的 `create_react_agent`。
  - 初始化 `AgentExecutor`，不要在这里直接执行 invoke。

### 模块 E: 记忆持久化与多用户会话管理 (Memory & Session Management)
- **目标**: 支持多人（User ID）、多会话（Session ID）和多轮对话，且数据落盘。
- **要求**:
  - 编写一个 `get_session_history(session_id: str)` 函数。
  - 在函数内部，实例化并返回 `SQLChatMessageHistory`，将数据保存在本地 `chat_history.db` 中。
  - 会话 ID 设计：`session_id` 应支持包含用户信息（例如格式为 `user_{user_id}_session_{session_id}`），以实现多用户的物理隔离。
  - 使用 LangChain 的 `RunnableWithMessageHistory` 包装模块 D 中的 `AgentExecutor`。
  - 配置 `history_messages_key="chat_history"`，确保历史消息能正确注入 Agent 的 Prompt 中。

## 4. 异常处理与日志记录 (Logging & Error Handling)
- 需捕获爬虫 HTTP 异常及 API 超时异常。
- 日志规范：禁止使用 `print`。使用 `logging` 模块，日志字符串须包含时间戳、级别以及当前执行的 `session_id`（便于多用户并发时排查问题）。

## 5. AI 代码生成规范 (AI Coding Standards)
1. **类型提示**: 所有函数/类必须使用 Python Type Hints (`typing` 模块)。
2. **Docstrings**: 使用 Google 风格文档字符串。
3. **架构合规**: 严格遵守 LCEL 管道符 (`|`) 语法。
4. **面向对象/函数式设计**: 解耦彻底，例如将 `get_session_history` 独立为一个纯函数。