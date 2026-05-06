"""
向量检索器模块
使用Embedding模型和Chroma向量库构建向量检索器
"""
import os
from typing import List, Optional
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_core.documents import Document
from config import CHROMA_PATH, EMBEDDING_MODEL, VECTOR_TOP_K


def create_embedding_model():
    """
    创建Embedding模型

    返回:
        HuggingFaceEmbeddings实例
    """
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={'device': 'cpu'},
        encode_kwargs={'normalize_embeddings': True}
    )


def create_vector_store(chunks: List[Document], persist_directory: str = None):
    """
    创建向量数据库

    参数:
        chunks: 文档块列表
        persist_directory: 持久化目录

    返回:
        Chroma向量数据库实例
    """
    if persist_directory is None:
        persist_directory = CHROMA_PATH

    embedding_model = create_embedding_model()

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
        persist_directory=persist_directory,
        collection_name="academic_warning"
    )

    return vector_store


def load_vector_store(persist_directory: str = None):
    """
    加载已存在的向量数据库

    参数:
        persist_directory: 持久化目录

    返回:
        Chroma向量数据库实例
    """
    if persist_directory is None:
        persist_directory = CHROMA_PATH

    if not os.path.exists(persist_directory):
        raise FileNotFoundError(f"向量数据库不存在: {persist_directory}")

    embedding_model = create_embedding_model()

    vector_store = Chroma(
        persist_directory=persist_directory,
        embedding_function=embedding_model,
        collection_name="academic_warning"
    )

    return vector_store


def get_vector_retriever(vector_store, top_k: int = None):
    """
    获取向量检索器

    参数:
        vector_store: Chroma向量数据库
        top_k: 返回结果数量

    返回:
        检索器实例
    """
    if top_k is None:
        top_k = VECTOR_TOP_K

    return vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": top_k}
    )


def search_by_vector(vector_store, query: str, top_k: int = None):
    """
    向量检索

    参数:
        vector_store: Chroma向量数据库
        query: 查询文本
        top_k: 返回结果数量

    返回:
        检索结果列表
    """
    if top_k is None:
        top_k = VECTOR_TOP_K

    return vector_store.similarity_search(query, k=top_k)
