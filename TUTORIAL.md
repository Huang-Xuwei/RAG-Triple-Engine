# 📘 RAG 系统完整串讲教程

> 本教程从零开始，逐步讲解如何用本项目的代码构建一个完整的 RAG（检索增强生成）系统。
> 每一步都有完整可运行的代码示例。

---

## 第 0 章：RAG 是什么？为什么需要 RAG？

### 问题

大语言模型（LLM）有一个致命缺陷：**它的知识是固定的**。

- 训练截止日期之后的信息，它不知道
- 你公司内部的文档，它不知道
- 特定行业的专业知识库，它可能回答不准确
- 更重要的是，它可能**编造**看似合理但错误的答案（幻觉）

### 解决方案：RAG

**RAG = Retrieval-Augmented Generation = 检索增强生成**

核心思想非常简单：

```
1. 先把你的文档存到一个"知识库"里
2. 用户提问时，先从知识库中检索相关文档
3. 把检索到的文档和问题一起交给 LLM
4. LLM 基于文档内容来回答，而不是凭空编造
```

这样 LLM 就有了"开卷考试"的能力——不需要记住所有知识，只需要会"查资料 + 回答问题"。

### RAG 系统的两个阶段

```
┌─────────────────────────────────────┐
│          阶段一：知识库构建            │
│                                     │
│   文档 → 分块 → 向量化 → 存入向量库   │
│              └→ 实体抽取 → KV 缓存   │
└─────────────────────────────────────┘

┌─────────────────────────────────────┐
│          阶段二：在线问答             │
│                                     │
│   问题 → 向量检索 → 召回文档          │
│       → RAG Prompter 拼接提示        │
│       → LLM 生成回答                 │
└─────────────────────────────────────┘
```

---

## 第 1 章：协议层 — 一切数据的基础

> 对应文件：`src/protocols/`
> 对应示例：`examples/01_protocols_demo.py`

### 为什么需要协议层？

一个系统中有大量数据在模块之间传递。如果每个模块都用自己的数据格式，很快就会混乱不堪。

**协议层的作用**：定义统一的数据结构，所有模块都使用这些标准结构通信。

我们使用 Pydantic BaseModel 来定义协议，它提供了：
- ✅ 类型校验（传错类型直接报错）
- ✅ 自动序列化（一行代码转 JSON）
- ✅ 自文档化（每个字段都有描述）

### 核心数据结构一览

```python
# === 1. Content：统一的内容表示 ===
from src.protocols import Content

# 创建文本内容
content = Content.from_text("变压器是一种电力设备")
print(content.to_text())     # → "变压器是一种电力设备"
print(content.modality)      # → ContentModality.TEXT
print(content.model_dump())  # → {"data": "变压器是...", "modality": "text"}


# === 2. Message：对话消息 ===
from src.protocols import Message, MessageRole

msg = Message(
    role=MessageRole.USER,
    content=Content.from_text("什么是变压器？")
)
# 一条消息 = "谁说的"(role) + "说了什么"(content)


# === 3. ChatPrompt：发给 LLM 的输入 ===
from src.protocols import ChatPrompt

prompt = ChatPrompt(messages=[
    Message(role=MessageRole.SYSTEM, content=Content.from_text("你是电力专家")),
    Message(role=MessageRole.USER,   content=Content.from_text("什么是变压器？")),
])
# 一个完整的对话 = 一系列有序的消息


# === 4. ChatResponse：LLM 返回的输出 ===
from src.protocols import ChatResponse, Usage

response = ChatResponse(
    message=Message(
        role=MessageRole.ASSISTANT,
        content=Content.from_text("变压器是利用电磁感应改变电压的设备。")
    ),
    usage=Usage(input_tokens=20, output_tokens=15),
)


# === 5. Embedding：向量嵌入 ===
from src.protocols import Embedding, ContentModality

emb1 = Embedding(dense=[1.0, 0.0, 0.0], modality=ContentModality.TEXT)
emb2 = Embedding(dense=[0.8, 0.6, 0.0], modality=ContentModality.TEXT)
print(emb1.cosine_similarity(emb2))  # → 0.8 (越接近1越相似)


# === 6. VectorStorageDocument：向量库中的文档 ===
from src.protocols import VectorStorageDocument

doc = VectorStorageDocument(
    content=Content.from_text("变压器由铁芯和绕组组成"),
    # id 自动生成, embedding 存入时自动计算, score 检索时自动填充
)
```

### 数据流向图

```
Content.from_text("文本")
    │
    ├──→ Message(role, content)
    │       │
    │       └──→ ChatPrompt(messages=[...])  ──→ LLM引擎 ──→ ChatResponse
    │
    ├──→ EmbeddingEngine.encode(content)     ──→ Embedding(dense=[...])
    │
    └──→ VectorStorageDocument(content=...)   ──→ 向量库存储/检索
```

> 📌 **记住**：`Content` 是一切的起点。文本先包装成 `Content`，再流向各个模块。

---

## 第 2 章：LLM 引擎 — 调用大语言模型

> 对应文件：`src/engines/llm.py`
> 对应示例：`examples/02_llm_demo.py`

### 设计模式：抽象基类 + 多实现

这是整个项目中**最重要的设计模式**。

```
                ┌─────────────────────┐
                │ LLMInferenceEngine  │  ← 抽象基类（定义接口）
                │    (ABC)            │
                │  + chat()           │  ← 公共方法（带验证和批处理）
                │  + _chat()          │  ← 抽象方法（子类实现）
                │  + model            │
                └──────────┬──────────┘
                           │
           ┌───────────────┼───────────────┐
           │               │               │
    ┌──────▼──────┐ ┌──────▼──────┐ ┌──────▼──────┐
    │OpenAI       │ │  MockLLM    │ │  (未来扩展)  │
    │Compatible   │ │  测试用      │ │  任意后端    │
    │LLM          │ │             │ │             │
    └─────────────┘ └─────────────┘ └─────────────┘
```

**好处**：应用层代码完全不需要修改，只要换一个实现类就能切换后端。

### 代码演示

```python
from src.protocols import Content, Message, ChatPrompt, MessageRole
from src.engines.llm import LLMConfig, MockLLM, OpenAICompatibleLLM

# ===== 方式一：使用 MockLLM（不需要任何模型）=====
llm = MockLLM(config=LLMConfig())

prompt = ChatPrompt(messages=[
    Message(role=MessageRole.SYSTEM, content=Content.from_text("你是一个助手。")),
    Message(role=MessageRole.USER,   content=Content.from_text("什么是变压器？")),
])

response = llm.chat(prompt)
print(response.message.content.to_text())
# → "[MockLLM] 收到消息: 什么是变压器？"


# ===== 方式二：使用真实模型（需要 Ollama 或 OpenAI）=====
config = LLMConfig(
    api_base="http://localhost:11434/v1",   # Ollama
    model_name="qwen2.5:7b",
)
llm = OpenAICompatibleLLM(config=config)
response = llm.chat(prompt)
# → 真实的模型回答
```

### 关键源码解读

```python
class LLMInferenceEngine(ABC):
    """抽象基类 — 定义 LLM 引擎的标准接口"""

    def chat(self, prompts, **kwargs):
        """公共方法 — 做输入标准化后调用 _chat"""
        is_single = isinstance(prompts, ChatPrompt)
        if is_single:
            prompts = [prompts]         # 统一为列表
        responses = self._chat(prompts) # 调用子类实现
        return responses[0] if is_single else responses

    @abstractmethod
    def _chat(self, prompts, **kwargs):
        """子类必须实现的核心方法"""
        pass
```

> 📌 **这种 `chat()` 调用 `_chat()` 的模式叫"模板方法"**。
> 公共方法处理通用逻辑（校验、批处理），私有方法处理核心逻辑。
> 整个项目中 Embedding/VectorStore/KVStore 都用了这个模式。

---

## 第 3 章：Embedding 引擎 — 把文本变成向量

> 对应文件：`src/engines/embedder.py`
> 对应示例：`examples/03_embedding_demo.py`

### 什么是 Embedding？

Embedding 就是把文本映射到一个高维向量空间中：

```
"变压器是电力设备"  →  [0.12, -0.34, 0.56, ..., 0.78]  (128维或更高)
"电力变压器原理"    →  [0.15, -0.30, 0.52, ..., 0.75]  (相似的文本，向量也接近)
"今天天气真好"      →  [0.89, 0.45, -0.67, ..., 0.12]  (不相关的文本，向量差距大)
```

**为什么需要 Embedding？** 因为计算机不理解文本的"含义"，但可以计算向量之间的距离。

### 代码演示

```python
from src.protocols import Content
from src.engines.embedder import MockEmbedder

embedder = MockEmbedder(dim=128)
print(f"向量维度: {embedder.dimension}")  # → 128

# 编码单个文本
emb = embedder.encode(Content.from_text("变压器"))
print(f"向量长度: {len(emb.dense)}")  # → 128
print(f"前5维: {emb.dense[:5]}")       # → [0.12, -0.34, ...]

# 批量编码
embs = embedder.encode([
    Content.from_text("变压器"),
    Content.from_text("断路器"),
])
print(f"编码了 {len(embs)} 个文本")

# 计算相似度
sim = embs[0].cosine_similarity(embs[1])
print(f"相似度: {sim:.4f}")
```

### 余弦相似度原理

```
             cos(θ) = A·B / (||A|| × ||B||)

             值域: [-1, 1]
             1.0  = 完全相同方向（语义一致）
             0.0  = 正交（语义无关）
            -1.0  = 完全相反方向（语义对立）
```

---

## 第 4 章：向量存储 — 语义搜索引擎

> 对应文件：`src/engines/vector_store.py`
> 对应示例：`examples/04_vector_store_demo.py`

### 核心原理

向量存储 = 一个专门用来存向量和做相似性搜索的数据库。

```
存入: 文本 → Embedding引擎编码 → 向量 → 存入数据库
检索: 查询 → Embedding引擎编码 → 向量 → 计算与所有文档的相似度 → 返回 Top-K
```

### 完整代码演示

```python
from src.protocols import Content, VectorStorageDocument
from src.engines.embedder import MockEmbedder
from src.engines.vector_store import InMemoryVectorStore

# 1. 初始化：向量存储需要一个 Embedding 引擎
embedder = MockEmbedder(dim=128)
store = InMemoryVectorStore(embedder=embedder)

# 2. 存入文档（自动完成向量化！）
docs = [
    VectorStorageDocument(content=Content.from_text("变压器利用电磁感应改变交流电压")),
    VectorStorageDocument(content=Content.from_text("断路器在短路时自动切断电路")),
    VectorStorageDocument(content=Content.from_text("绝缘子用于支撑和固定导线")),
]
store.set(docs)  # ← 内部自动调用 embedder.encode() 生成向量
print(f"存入 {store.count()} 个文档")

# 3. 语义检索
query = Content.from_text("什么是变压器")
results = store.search(query, limit=2)  # 返回最相似的2个文档

for i, doc in enumerate(results, 1):
    print(f"Top {i}: (score={doc.score:.3f}) {doc.content.to_text()}")
```

### 内存实现的核心逻辑

```python
# InMemoryVectorStore._search() 的核心算法：

# 1. 把所有文档向量组成一个矩阵 (N, dim)
matrix = np.array([vectors[doc_id] for doc_id in doc_ids])

# 2. 归一化（余弦相似度 = 归一化向量的点积）
matrix_normed = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
query_normed  = query_vec / np.linalg.norm(query_vec)

# 3. 一次矩阵乘法算出所有相似度！
similarities = matrix_normed @ query_normed  # (N,) 形状

# 4. 排序取 Top-K
top_indices = np.argsort(similarities)[::-1][:limit]
```

> 📌 **生产环境替换**：把 `InMemoryVectorStore` 替换为 Milvus/Chroma/Qdrant 等，
> 接口完全一样，只是底层换成专业的向量数据库，支持亿级数据。

---

## 第 5 章：Prompter — 提示词工程的标准化

> 对应文件：`src/prompters/`
> 对应示例：`examples/05_prompter_demo.py`

### 核心模式：to_prompt / from_response

Prompter 是本项目最优雅的设计之一：

```
  ┌──────────────┐     ┌─────────┐     ┌───────────────┐
  │   Prompter   │     │   LLM   │     │   Prompter    │
  │  .to_prompt()│────▶│ .chat() │────▶│ .from_response│
  │  构建提示    │     │  推理    │     │  解析结果      │
  └──────────────┘     └─────────┘     └───────────────┘
       输入参数            ↕                结构化字典
    (text, question)   ChatPrompt      {"entities": [...]}
                       ChatResponse
```

**不同的 Prompter = 不同的任务，但调用方式完全一样。**

### 四种 Prompter 详解

#### 1️⃣ RAG Prompter — 基于文档的问答

```python
from src.prompters import RAGPrompter

prompter = RAGPrompter()

# 构建提示：把检索到的文档和问题拼起来
prompt = prompter.to_prompt(
    documents="[文档1] 变压器利用电磁感应改变交流电压...",
    question="变压器的工作原理是什么？"
)
# prompt 会包含一个系统提示（要求LLM只根据文档回答）和用户消息

# 调用 LLM
response = llm.chat(prompt)

# 解析回答
result = prompter.from_response(response.message.content)
print(result["answer"])
```

#### 2️⃣ Entity Extraction Prompter — 实体抽取

```python
from src.prompters import EntityExtractionPrompter

prompter = EntityExtractionPrompter()

# 构建提示
prompt = prompter.to_prompt(text="变压器主要由铁芯和绕组组成...")

# 调用 LLM → LLM 返回 XML 格式文本：
# <entity><mention>变压器</mention><description>一种电力设备</description></entity>
# <entity><mention>铁芯</mention><description>变压器核心部件</description></entity>

response = llm.chat(prompt)

# 解析 XML → 结构化字典
result = prompter.from_response(response.message.content)
print(result)
# {"entities": [
#     {"mention": "变压器", "description": "一种电力设备"},
#     {"mention": "铁芯",   "description": "变压器核心部件"}
# ]}
```

#### 3️⃣ Relationship Extraction Prompter — 关系三元组抽取

```python
from src.prompters import RelationshipExtractionPrompter

prompter = RelationshipExtractionPrompter()
prompt = prompter.to_prompt(text="变压器由铁芯和绕组组成")

# LLM 返回:
# <relationship>
#   <subject>变压器</subject>
#   <description>由...组成</description>
#   <object>铁芯</object>
# </relationship>

result = prompter.from_response(response.message.content)
# {"relationships": [{"subject": "变压器", "predicate": "由...组成", "object": "铁芯"}]}
```

#### 4️⃣ Summary Extraction Prompter — 摘要

```python
from src.prompters import SummaryExtractionPrompter

prompter = SummaryExtractionPrompter()
prompt = prompter.to_prompt(text="一大段文本...")
# LLM 返回: <summary>摘要内容</summary>
result = prompter.from_response(response.message.content)
# {"summary": "摘要内容"}
```

> 📌 **为什么用 XML 而不是 JSON？** 因为 LLM 生成 JSON 时经常格式错误（漏引号、多逗号），
> 而 XML 标签的容错性更好，用正则提取更稳定。这是实际工程中的经验。

---

## 第 6 章：微服务架构 — 模型与应用的解耦

> 对应文件：`src/services/`
> 对应示例：`examples/06_service_demo.py`

### 为什么需要微服务？

```
问题场景：
  - LLM 需要 GPU 运行（昂贵！）
  - 你的应用可能部署在普通服务器上
  - 多个应用可能需要共享同一个 LLM

解决方案：
  GPU 服务器 ─── 运行 LLMServer ──── 提供 HTTP API
       ↑
  普通服务器 ─── 运行 LLMClient ──── 发 HTTP 请求调用
  普通服务器 ─── 运行 LLMClient ──── 发 HTTP 请求调用
  ...（多个应用共享同一个模型服务）
```

### Server/Client 完整示例

**Server 端**（部署在 GPU 机器上）:

```python
from src.engines.llm import OpenAICompatibleLLM, LLMConfig
from src.services import LLMServer

# 1. 创建引擎
engine = OpenAICompatibleLLM(config=LLMConfig(
    api_base="http://localhost:11434/v1",
    model_name="qwen2.5:7b"
))

# 2. 包装为服务
server = LLMServer(engine=engine)

# 3. 启动（监听 30001 端口）
server.run(host="0.0.0.0", port=30001)
# → 自动生成 API 文档: http://localhost:30001/docs
```

**Client 端**（任意机器上）:

```python
from src.protocols import Content, Message, ChatPrompt, MessageRole
from src.services import LLMClient

# 1. 连接远程服务
client = LLMClient(host="http://gpu-server:30001")

# 2. 像调用本地函数一样调用远程 LLM
prompt = ChatPrompt(messages=[
    Message(role=MessageRole.USER, content=Content.from_text("你好"))
])
response = client.chat(prompt)
print(response.message.content.to_text())
```

### 底层原理

```python
# Client.chat() 内部做了什么？
def chat(self, prompts, **gen_kwargs):
    # 1. 把 ChatPrompt 序列化为 JSON
    request = LLMServiceRequest(prompts=[prompts], gen_kwargs=gen_kwargs)
    json_data = request.model_dump_json()

    # 2. 发 HTTP POST 请求
    resp = requests.post(f"{self.host}/chat", data=json_data)

    # 3. 把 JSON 响应反序列化为 ChatResponse
    return LLMServiceResponse(**resp.json()).responses[0]
```

> 📌 **这就是协议层的价值**：因为所有数据都是 Pydantic 模型，
> `.model_dump_json()` 和 `**resp.json()` 就能完成序列化/反序列化，
> Client 和 Server 之间的通信变得极其简单。

---

## 第 7 章：完整 RAG 流水线 — 串联一切

> 对应文件：`examples/07_rag_pipeline.py`

这是最终的大图。前面 6 章的所有模块在这里汇聚成一个完整的 RAG 系统。

### 阶段一：知识库构建

```python
from src.protocols import Content, VectorStorageDocument
from src.engines.llm import MockLLM, LLMConfig
from src.engines.embedder import MockEmbedder
from src.engines.vector_store import InMemoryVectorStore
from src.engines.kv_store import InMemoryKVStore
from src.prompters import EntityExtractionPrompter

# ==== 初始化所有组件 ====
llm      = MockLLM(config=LLMConfig())       # LLM 引擎
embedder = MockEmbedder(dim=128)              # Embedding 引擎
vector_store = InMemoryVectorStore(embedder)  # 向量存储
kv_store     = InMemoryKVStore()              # KV 缓存

# ==== Step 1: 读取文档 ====
with open("examples/sample_data/sample.txt", "r", encoding="utf-8") as f:
    full_text = f.read()

# ==== Step 2: 文档分块 ====
chunks = [p.strip() for p in full_text.split("\n\n") if p.strip()]
print(f"分成 {len(chunks)} 个块")

# ==== Step 3: 向量化存入 ====
documents = []
for i, chunk in enumerate(chunks):
    doc = VectorStorageDocument(
        id=f"chunk_{i}",
        content=Content.from_text(chunk),
    )
    documents.append(doc)

vector_store.set(documents)  # 自动编码 + 存储
print(f"向量库中有 {vector_store.count()} 个文档")

# ==== Step 4: 实体抽取 + KV 缓存 ====
entity_prompter = EntityExtractionPrompter()

for chunk in chunks:
    prompt = entity_prompter.to_prompt(text=chunk)
    response = llm.chat(prompt)
    # 真实场景中解析实体并存入 KV
    # result = entity_prompter.from_response(response.message.content)
    # for entity in result["entities"]:
    #     kv_store.set((entity["mention"], entity["description"]))

# 教学演示：手动存入
kv_store.set(("变压器", "利用电磁感应改变交流电压的电力设备"))
kv_store.set(("断路器", "在短路时自动切断电路的保护设备"))
print(f"KV 缓存中有 {kv_store.count()} 个实体")
```

### 阶段二：在线问答

```python
from src.prompters import RAGPrompter

rag_prompter = RAGPrompter()

def ask(question: str):
    """完整的 RAG 问答流程"""
    print(f"\n🔍 问题: {question}")

    # Step 1: 向量检索 — 找到最相关的文档
    results = vector_store.search(
        Content.from_text(question),
        limit=3
    )
    print(f"   检索到 {len(results)} 个文档")

    # Step 2: 拼接文档上下文
    docs_text = "\n\n".join([
        f"[文档{i+1}] {doc.content.to_text()}"
        for i, doc in enumerate(results)
    ])

    # Step 3: RAG Prompter 构建提示
    rag_prompt = rag_prompter.to_prompt(
        documents=docs_text,
        question=question
    )

    # Step 4: 调用 LLM 生成回答
    response = llm.chat(rag_prompt)

    # Step 5: 解析回答
    answer = rag_prompter.from_response(response.message.content)
    print(f"   💬 回答: {answer['answer']}")

# 提问！
ask("什么是变压器？")
ask("断路器有哪些类型？")
ask("绝缘子有什么作用？")
```

### 完整数据流

```
用户: "什么是变压器？"
  │
  │  ① Embedding 编码
  ▼
[0.12, -0.34, 0.56, ...]  (查询向量)
  │
  │  ② 在向量库中搜索相似向量
  ▼
Top 3 文档:
  [doc_0] score=0.892 "变压器是利用电磁感应原理改变交流电压..."
  [doc_3] score=0.756 "配电变压器将高压电降低为用户使用的低压电..."
  [doc_1] score=0.623 "断路器是一种电力保护设备..."
  │
  │  ③ RAG Prompter 拼接
  ▼
ChatPrompt:
  [SYSTEM] "你是专业问答助手，根据文档回答..."
  [USER]   "## 参考文档\n[文档1] 变压器是...\n[文档2] 配电变压器...\n\n## 问题\n什么是变压器？"
  │
  │  ④ LLM 推理
  ▼
ChatResponse:
  [ASSISTANT] "根据文档1，变压器是一种利用电磁感应原理改变交流电压的电力设备..."
  │
  │  ⑤ 返回用户
  ▼
"根据文档1，变压器是一种利用电磁感应原理改变交流电压的电力设备..."
```

---

## 第 8 章：从 Mock 到生产 — 替换为真实模型

前面所有示例都使用 Mock，现在来看如何切换到真实模型。

### 只需要改 2 行代码

```python
# ===== 教学版（Mock）=====
from src.engines.llm import MockLLM, LLMConfig
from src.engines.embedder import MockEmbedder

llm      = MockLLM(config=LLMConfig())
embedder = MockEmbedder(dim=128)


# ===== 生产版（真实模型）=====
from src.engines.llm import OpenAICompatibleLLM, LLMConfig
from src.engines.embedder import OpenAICompatibleEmbedder, EmbeddingConfig

llm = OpenAICompatibleLLM(config=LLMConfig(
    api_base="http://localhost:11434/v1",   # Ollama
    model_name="qwen2.5:7b",
))
embedder = OpenAICompatibleEmbedder(config=EmbeddingConfig(
    api_base="http://localhost:11434/v1",
    model_name="nomic-embed-text",
))
```

**其余代码完全不变！** 这就是抽象基类的力量——上层代码只依赖接口，不依赖实现。

### 部署 Ollama（最简单的本地模型方案）

```bash
# 1. 安装 Ollama
# Windows: 下载 https://ollama.ai
# Linux: curl -fsSL https://ollama.ai/install.sh | sh

# 2. 拉取模型
ollama pull qwen2.5:7b          # ~4.7GB, 中文对话
ollama pull nomic-embed-text     # ~274MB, 文本嵌入

# 3. Ollama 默认监听 http://localhost:11434
# 它自带 OpenAI 兼容 API: http://localhost:11434/v1
```

---

## 第 9 章：设计模式总结

本项目涉及的核心设计模式，这些在面试和考试中都是高频考点：

### 1. 抽象工厂 / 策略模式

```
┌─────────────────┐
│  抽象基类 (ABC)  │  ← 定义统一接口
└───────┬─────────┘
        │ 继承
   ┌────┴────┐
   │ 实现A   │ 实现B │ 实现C │  ← 不同后端
   └─────────┘

使用处: LLMEngine / EmbeddingEngine / VectorStore / KVStore
好处: 切换后端只需改一行（实例化时选不同子类）
```

### 2. 模板方法

```python
class Engine(ABC):
    def process(self, input):      # 公共方法（固定流程）
        validated = self.validate(input)
        result = self._process(validated)  # ← 调用子类实现
        return self.format(result)

    @abstractmethod
    def _process(self, input):     # 抽象方法（子类实现具体逻辑）
        pass

使用处: chat()/_chat(), encode()/_encode(), search()/_search()
好处: 公共逻辑（校验、批处理）只写一次
```

### 3. 微服务 (Client/Server)

```
使用处: services/ 模块
好处: 计算资源解耦、多应用共享、独立扩缩容
```

### 4. Prompter 模式 (to_prompt / from_response)

```
使用处: prompters/ 模块
好处: 提示词工程标准化、任务可插拔、LLM 可替换
```

---

## 附录：项目文件清单

| 文件 | 行数 | 模块 | 功能 |
|------|------|------|------|
| `src/protocols/base.py` | 30 | 协议 | Protocol 基类 |
| `src/protocols/content.py` | 78 | 协议 | Content 内容表示 |
| `src/protocols/message.py` | 100 | 协议 | Message / ChatPrompt / ChatResponse |
| `src/protocols/embedding.py` | 63 | 协议 | Embedding 向量嵌入 |
| `src/protocols/storage.py` | 68 | 协议 | VectorStorageDocument / KVStorageDocument |
| `src/engines/llm.py` | 210 | 引擎 | LLM 基类 + OpenAI兼容 + Mock |
| `src/engines/embedder.py` | 175 | 引擎 | Embedding 基类 + OpenAI兼容 + Mock |
| `src/engines/vector_store.py` | 175 | 引擎 | 向量存储 基类 + 内存实现 |
| `src/engines/kv_store.py` | 110 | 引擎 | KV存储 基类 + 内存实现 |
| `src/services/base.py` | 95 | 服务 | Server/Client 基类 |
| `src/services/llm_service.py` | 120 | 服务 | LLM 微服务 |
| `src/services/embedding_service.py` | 100 | 服务 | Embedding 微服务 |
| `src/prompters/base.py` | 55 | 提示词 | Prompter 基类 |
| `src/prompters/rag.py` | 65 | 提示词 | RAG 问答 |
| `src/prompters/entity.py` | 95 | 提示词 | 实体抽取 |
| `src/prompters/relationship.py` | 80 | 提示词 | 关系抽取 |
| `src/prompters/summary.py` | 60 | 提示词 | 文档摘要 |
