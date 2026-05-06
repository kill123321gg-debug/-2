"""
BM25检索器模块
使用关键词匹配进行检索
"""
from typing import List
from langchain_core.documents import Document
from config import BM25_TOP_K


class BM25RetrieverCustom:
    """
    自定义BM25检索器实现
    """

    def __init__(self, chunks: List[Document], top_k: int = None):
        """
        初始化BM25检索器

        参数:
            chunks: 文档块列表
            top_k: 返回结果数量
        """
        self.chunks = chunks
        self.top_k = top_k if top_k else BM25_TOP_K
        self._build_index()

    def _build_index(self):
        """
        构建BM25索引
        """
        try:
            from rank_bm25 import BM25Okapi
            import jieba

            self.tokenized_corpus = [jieba.lcut(chunk.page_content) for chunk in self.chunks]
            self.bm25 = BM25Okapi(self.tokenized_corpus)
        except ImportError:
            raise ImportError("请安装rank_bm25和jieba库: pip install rank-bm25 jieba")

    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        获取相关文档

        参数:
            query: 查询文本

        返回:
            文档列表
        """
        import jieba

        tokenized_query = jieba.lcut(query)
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:self.top_k]

        return [self.chunks[i] for i in top_indices]

    def invoke(self, query: str) -> List[Document]:
        """
        检索接口

        参数:
            query: 查询文本

        返回:
            文档列表
        """
        return self.get_relevant_documents(query)


def create_bm25_retriever(chunks: List[Document], top_k: int = None):
    """
    创建BM25检索器

    参数:
        chunks: 文档块列表
        top_k: 返回结果数量

    返回:
        BM25检索器实例
    """
    return BM25RetrieverCustom(chunks, top_k)


def search_by_bm25(retriever, query: str):
    """
    BM25检索

    参数:
        retriever: BM25检索器
        query: 查询文本

    返回:
        检索结果列表
    """
    return retriever.invoke(query)
