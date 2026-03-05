# 🎓 RAG  — 从零理解检索增强生成系统

> 将复杂的工业级 RAG 系统精简为一个可运行、易理解的教学项目。
> 每个模块都有独立示例，无需 GPU 即可运行。

---

## 📖 这个项目教什么？

本项目是一个 **RAG (Retrieval-Augmented Generation)** 检索增强生成系统。

**RAG 的核心思想很简单**：先从知识库中检索相关文档，再让 LLM 基于文档回答问题。

```
用户问题 → 向量检索 → 找到相关文档 → LLM 基于文档回答 → 用户获得准确答案
```

本项目完整展示了从数据结构设计到系统部署的全流程，重点教授以下工程设计能力：

| 模块 | 你能学到的 |
|------|-----------|
| **协议层** | Pydantic 数据建模、类型安全、序列化 |
| **引擎层** | 抽象工厂模式、策略模式、模板方法 |
| **服务层** | FastAPI 微服务、C/S 架构、API 设计 |
| **提示词层** | 提示词工程、XML 结构化输出、正则解析 |
| **RAG 流水线** | 向量检索、文档分块、知识库构建 |

---

## 🚀 快速开始

### 安装

```bash
# 克隆项目
cd rag-tutorial

# 安装依赖（只需要 5 个包）
pip install -r requirements.txt
```

### 运行示例

**所有示例都可以直接运行，无需 GPU 或真实模型！**

```bash
cd rag-tutorial

# 示例 1: 数据结构 — 理解 Pydantic 协议设计
python -m examples.01_protocols_demo

# 示例 2: LLM 引擎 — 理解抽象工厂模式
python -m examples.02_llm_demo

# 示例 3: Embedding — 理解文本向量化
python -m examples.03_embedding_demo

# 示例 4: 向量存储 — 理解语义检索原理
python -m examples.04_vector_store_demo

# 示例 5: Prompter — 理解提示词工程
python -m examples.05_prompter_demo

# 示例 6: 微服务 — 理解 C/S 架构
python -m examples.06_service_demo

# 示例 7: 完整 RAG — 串联所有模块
python -m examples.07_rag_pipeline
```

---

## 🏗️ 项目结构

```
rag-tutorial/
├── src/                          # 核心源码
│   ├── protocols/                # 📦 数据协议层
│   │   ├── base.py               #   Protocol 基类 (Pydantic)
│   │   ├── content.py            #   Content 多模态内容
│   │   ├── message.py            #   Message / ChatPrompt / ChatResponse
│   │   ├── embedding.py          #   Embedding 向量嵌入
│   │   └── storage.py            #   VectorStorageDocument / KVStorageDocument
│   ├── engines/                  # ⚙️ 引擎层
│   │   ├── llm.py                #   LLM 引擎 (Mock + OpenAI 兼容)
│   │   ├── embedder.py           #   Embedding 引擎 (Mock + OpenAI 兼容)
│   │   ├── vector_store.py       #   向量存储 (内存实现)
│   │   └── kv_store.py           #   KV 存储 (内存实现)
│   ├── services/                 # 🌐 服务层
│   │   ├── base.py               #   Server/Client 基类
│   │   ├── llm_service.py        #   LLM 微服务
│   │   └── embedding_service.py  #   Embedding 微服务
│   └── prompters/                # 📝 提示词层
│       ├── base.py               #   Prompter 基类
│       ├── rag.py                #   RAG 问答模板
│       ├── entity.py             #   实体抽取模板
│       ├── relationship.py       #   关系抽取模板
│       └── summary.py            #   摘要生成模板
├── examples/                     # 🎯 示例脚本
│   ├── 01_protocols_demo.py      #   协议层演示
│   ├── 02_llm_demo.py            #   LLM 引擎演示
│   ├── 03_embedding_demo.py      #   Embedding 演示
│   ├── 04_vector_store_demo.py   #   向量存储演示
│   ├── 05_prompter_demo.py       #   提示词演示
│   ├── 06_service_demo.py        #   微服务演示
│   ├── 07_rag_pipeline.py        #   完整 RAG 流水线
│   └── sample_data/
│       └── sample.txt            #   示例知识文档
└── requirements.txt              # 依赖 (仅 5 个包)
```

---

## 🧠 核心架构

```
┌─────────────────────────────────────────────────────────┐
│                    应用层 (examples/)                     │
│   prepare_app.py — 问答 API / RAG Pipeline               │
├─────────────────────────────────────────────────────────┤
│                    服务层 (services/)                     │
│   LLMServer/Client    EmbeddingServer/Client             │
├─────────────────────────────────────────────────────────┤
│                   提示词层 (prompters/)                   │
│   RAG / EntityExtraction / Relationship / Summary        │
├──────────────────────┬──────────────────────────────────┤
│   推理引擎 (engines/)│    存储引擎 (engines/)             │
│   LLM 引擎           │    向量存储 (VectorStore)          │
│   Embedding 引擎     │    KV 缓存 (KVStore)              │
├──────────────────────┴──────────────────────────────────┤
│                   协议层 (protocols/)                     │
│   Content / Message / Embedding / StorageDocument        │
└─────────────────────────────────────────────────────────┘
```

---

## 📚 各模块详解

### 1. 协议层 (protocols/) — 数据的"身份证"

**核心设计**：所有数据都用 Pydantic BaseModel 定义，确保类型安全和可序列化。

```python
# 创建文本内容
content = Content.from_text("变压器是一种电力设备")

# 创建对话消息
message = Message(role=MessageRole.USER, content=content)

# 构建对话提示（可直接发给 LLM）
prompt = ChatPrompt(messages=[message])

# 序列化为 JSON（可网络传输）
json_str = prompt.model_dump_json()
```

### 2. 引擎层 (engines/) — "抽象基类 + 多实现" 模式

**核心设计**：每种引擎定义一个抽象基类（ABC），子类实现具体逻辑。切换后端只需替换实现类。

```python
# 抽象基类定义接口
class LLMInferenceEngine(ABC):
    def chat(self, prompts) -> ChatResponse: ...

# 具体实现
class OpenAICompatibleLLM(LLMInferenceEngine):  # 对接 OpenAI/Ollama/vLLM
    def _chat(self, prompts) -> List[ChatResponse]: ...

class MockLLM(LLMInferenceEngine):               # 测试用 Mock
    def _chat(self, prompts) -> List[ChatResponse]: ...
```

### 3. 服务层 (services/) — Client/Server 微服务

**核心设计**：模型部署为独立 HTTP 服务，应用通过 Client 远程调用。

```python
# GPU 服务器：启动模型服务
server = LLMServer(engine=OpenAICompatibleLLM(config))
server.run(host="0.0.0.0", port=30001)

# 应用服务器：通过 Client 调用
client = LLMClient(host="http://gpu-server:30001")
response = client.chat(prompt)
```

### 4. 提示词层 (prompters/) — to_prompt / from_response 模式

**核心设计**：每个 Prompter 定义两个方法，将"提示词工程"标准化。

```python
# 1. 构建提示
prompter = EntityExtractionPrompter()
prompt = prompter.to_prompt(text="变压器是...")

# 2. 调用 LLM
response = llm.chat(prompt)

# 3. 解析结果（XML → 字典）
result = prompter.from_response(response.message.content)
# {"entities": [{"mention": "变压器", "description": "..."}]}
```

---

## 🔧 接入真实模型

替换 Mock 为真实模型非常简单，只需修改配置：

### 使用 Ollama (本地部署)

```bash
# 安装 Ollama
# https://ollama.ai

# 拉取模型
ollama pull qwen2.5:7b
ollama pull nomic-embed-text
```

```python
# 代码中修改配置即可
from src.engines.llm import OpenAICompatibleLLM, LLMConfig
from src.engines.embedder import OpenAICompatibleEmbedder, EmbeddingConfig

llm = OpenAICompatibleLLM(config=LLMConfig(
    api_base="http://localhost:11434/v1",
    model_name="qwen2.5:7b",
))

embedder = OpenAICompatibleEmbedder(config=EmbeddingConfig(
    api_base="http://localhost:11434/v1",
    model_name="nomic-embed-text",
))
```

### 使用 OpenAI API

```python
llm = OpenAICompatibleLLM(config=LLMConfig(
    api_base="https://api.openai.com/v1",
    api_key="sk-your-key-here",
    model_name="gpt-4o-mini",
))
```

---

## 🎯 学习路线建议

```
第1天: 运行 01-03 示例，理解数据结构和引擎模式
       ↓
第2天: 运行 04-05 示例，理解向量检索和提示词工程
       ↓
第3天: 运行 06 示例，理解微服务架构
       ↓
第4天: 运行 07 示例，理解完整 RAG 流水线
       ↓
第5天: 替换 Mock 为真实模型，用自己的文档构建知识库
```



