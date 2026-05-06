"""
配置文件
"""
import os

# PDF文档路径
PDF_PATH = "软件与人工智能学院本科生学业预警实施办法.pdf"

# 向量数据库路径
CHROMA_PATH = "./chroma_db"

# Embedding模型
EMBEDDING_MODEL = "BAAI/bge-small-zh-v1.5"

# 重排序模型
RERANKER_MODEL = "BAAI/bge-reranker-base"

# LLM模型配置
LLM_MODEL = "qwen3:8b"
LLM_BASE_URL = "http://localhost:11434"

# 检索参数
VECTOR_TOP_K = 10
BM25_TOP_K = 10
ENSEMBLE_TOP_K = 5
RERANKER_TOP_K = 3

# 混合检索权重
VECTOR_WEIGHT = 0.4
BM25_WEIGHT = 0.6

# 文档切分参数
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50
