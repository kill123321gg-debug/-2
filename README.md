# 学业预警知识问答系统

基于LangChain和RAG（检索增强生成）的学业预警知识问答系统。

## 技术栈

| 组件 | 技术选型 |
|------|----------|
| 文档加载 | PyPDFLoader |
| 文档切分 | RecursiveCharacterTextSplitter |
| 向量数据库 | Chroma |
| Embedding模型 | BAAI/bge-small-zh-v1.5 |
| 重排序模型 | BAAI/bge-reranker-base |
| LLM模型 | Ollama + qwen3 |
| 检索策略 | 混合检索（向量检索 + BM25） |
| Web框架 | Gradio |

## 项目结构

```
.
├── config.py              # 配置文件
├── document_loader.py    # 文档加载模块
├── text_splitter.py      # 文档切分模块
├── vector_retriever.py   # 向量检索器
├── bm25_retriever.py     # BM25检索器
├── ensemble_retriever.py # 混合检索器
├── reranker.py          # 重排序模块
├── llm.py               # 大语言模型模块
├── rag_chain.py        # RAG处理链
├── app.py              # Web界面
├── main.py             # 命令行入口
├── requirements.txt    # 依赖文件
└── README.md           # 说明文档
```

## 环境配置

1. 安装依赖：
```bash
pip install -r requirements.txt
```

2. 安装Ollama并下载qwen3模型：
```bash
# 安装Ollama
# 参考: https://ollama.com/download

# 下载qwen3模型
ollama pull qwen3
```

3. 确保PDF文件存在：
将`软件与人工智能学院本科生学业预警实施办法.pdf`放在项目根目录。

## 使用方法

### 命令行模式

```bash
python main.py
```

### Web界面模式

```bash
python app.py
```

启动后访问 `http://localhost:7860`

## 检索流程

1. **文档加载**: 使用PyPDFLoader加载PDF文档
2. **文档切分**: 使用RecursiveCharacterTextSplitter将文档切分为小块
3. **向量检索**: 使用Embedding模型将文本转为向量，在Chroma中检索
4. **BM25检索**: 使用关键词匹配进行检索
5. **混合检索**: 结合向量检索和BM25检索的结果（权重分配：向量40%，BM25%60）
6. **重排序**: 使用Cross-Encoder模型对检索结果进行精排
7. **生成回答**: 将重排序后的结果和提示词发送给LLM生成最终回答

## 提示词工程

系统使用严格的提示词约束：
- 只能使用参考资料中的信息
- 禁止编造或捏造信息
- 超出范围时明确告知无法回答

## 示例问题

- 学业预警工作由谁负责？
- 什么情况下会被黄色预警？
- 红色预警的条件是什么？绩点低于多少算红色预警？
- 绩点1.7，2门必修不及格会收到什么预警？
- 如果一学期挂了4门必修课，会收到什么预警？会有哪些措施？
- 我有3门选修课没过，会预警吗？
