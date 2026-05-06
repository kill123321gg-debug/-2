"""
重排序模块
使用Cross-Encoder模型对检索结果进行精排
"""
from typing import List
from langchain_core.documents import Document
from config import RERANKER_MODEL, RERANKER_TOP_K


class CrossEncoderReranker:
    """
    Cross-Encoder重排序器
    """

    def __init__(self, model_name: str = None, top_k: int = None):
        """
        初始化重排序器

        参数:
            model_name: 重排序模型名称
            top_k: 返回结果数量
        """
        self.model_name = model_name if model_name else RERANKER_MODEL
        self.top_k = top_k if top_k else RERANKER_TOP_K
        self.model = None
        self._load_model()

    def _load_model(self):
        """
        加载Cross-Encoder模型
        """
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)
        except ImportError:
            raise ImportError("请安装sentence-transformers库: pip install sentence-transformers")

    def rerank(self, query: str, documents: List[Document], top_k: int = None) -> List[Document]:
        """
        对文档进行重排序

        参数:
            query: 查询文本
            documents: 待排序的文档列表
            top_k: 返回结果数量

        返回:
            重排序后的文档列表
        """
        if not documents:
            return []

        if top_k is None:
            top_k = self.top_k

        doc_contents = [doc.page_content for doc in documents]
        pairs = [[query, doc] for doc in doc_contents]

        scores = self.model.predict(pairs)

        scored_docs = list(zip(documents, scores))
        scored_docs.sort(key=lambda x: x[1], reverse=True)

        return [doc for doc, score in scored_docs[:top_k]]


def create_reranker(model_name: str = None, top_k: int = None):
    """
    创建重排序器

    参数:
        model_name: 重排序模型名称
        top_k: 返回结果数量

    返回:
        CrossEncoderReranker实例
    """
    return CrossEncoderReranker(model_name=model_name, top_k=top_k)


def rerank_documents(reranker, query: str, documents: List[Document], top_k: int = None) -> List[Document]:
    """
    对文档进行重排序

    参数:
        reranker: 重排序器
        query: 查询文本
        documents: 待排序的文档列表
        top_k: 返回结果数量

    返回:
        重排序后的文档列表
    """
    return reranker.rerank(query, documents, top_k)
