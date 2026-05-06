"""
混合检索器模块
实现EnsembleRetriever，结合向量检索和BM25检索
"""
from typing import List, Optional
from langchain_core.documents import Document
from config import VECTOR_WEIGHT, BM25_WEIGHT, ENSEMBLE_TOP_K


class EnsembleRetrieverCustom:
    """
    自定义混合检索器实现
    """

    def __init__(
        self,
        vector_retriever,
        bm25_retriever,
        vector_weight: float = None,
        bm25_weight: float = None
    ):
        """
        初始化混合检索器

        参数:
            vector_retriever: 向量检索器
            bm25_retriever: BM25检索器
            vector_weight: 向量检索权重
            bm25_weight: BM25检索权重
        """
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.vector_weight = vector_weight if vector_weight else VECTOR_WEIGHT
        self.bm25_weight = bm25_weight if bm25_weight else BM25_WEIGHT

    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        获取相关文档

        参数:
            query: 查询文本

        返回:
            文档列表
        """
        vector_results = self.vector_retriever.invoke(query)
        bm25_results = self.bm25_retriever.invoke(query)

        all_results = []
        seen_contents = set()

        for doc in vector_results:
            if doc.page_content not in seen_contents:
                all_results.append(doc)
                seen_contents.add(doc.page_content)

        for doc in bm25_results:
            if doc.page_content not in seen_contents:
                all_results.append(doc)
                seen_contents.add(doc.page_content)

        return all_results

    def invoke(self, query: str) -> List[Document]:
        """
        检索接口

        参数:
            query: 查询文本

        返回:
            文档列表
        """
        return self.get_relevant_documents(query)


def create_ensemble_retriever(
    vector_retriever,
    bm25_retriever,
    vector_weight: float = None,
    bm25_weight: float = None,
    top_k: int = None
):
    """
    创建混合检索器

    参数:
        vector_retriever: 向量检索器
        bm25_retriever: BM25检索器
        vector_weight: 向量检索权重
        bm25_weight: BM25检索权重
        top_k: 返回结果数量

    返回:
        EnsembleRetrieverCustom实例
    """
    return EnsembleRetrieverCustom(
        vector_retriever,
        bm25_retriever,
        vector_weight,
        bm25_weight
    )


def search_by_ensemble(retriever, query: str, top_k: int = None):
    """
    混合检索

    参数:
        retriever: EnsembleRetrieverCustom
        query: 查询文本
        top_k: 返回结果数量

    返回:
        检索结果列表
    """
    if top_k is None:
        top_k = ENSEMBLE_TOP_K

    results = retriever.invoke(query)

    return results[:top_k]
