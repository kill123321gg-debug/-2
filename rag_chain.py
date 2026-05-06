"""
RAG处理链模块
整合检索、重排序和LLM生成
"""
from typing import List, Tuple, Optional
from langchain_core.documents import Document

from vector_retriever import (
    create_vector_store,
    load_vector_store,
    get_vector_retriever,
    create_embedding_model
)
from bm25_retriever import create_bm25_retriever
from ensemble_retriever import create_ensemble_retriever
from reranker import create_reranker, CrossEncoderReranker
from llm import create_llm, build_rag_prompt, generate_response, AcademicWarningPrompt
from document_loader import load_documents
from text_splitter import split_documents
from config import (
    CHROMA_PATH,
    VECTOR_TOP_K,
    BM25_TOP_K,
    ENSEMBLE_TOP_K,
    RERANKER_TOP_K,
    VECTOR_WEIGHT,
    BM25_WEIGHT
)


class AcademicWarningRAG:
    """
    学业预警RAG系统
    """

    def __init__(
        self,
        vector_store=None,
        vector_retriever=None,
        bm25_retriever=None,
        ensemble_retriever=None,
        reranker=None,
        llm=None,
        recreate_db: bool = False
    ):
        """
        初始化RAG系统

        参数:
            vector_store: 向量数据库
            vector_retriever: 向量检索器
            bm25_retriever: BM25检索器
            ensemble_retriever: 混合检索器
            reranker: 重排序器
            llm: 大语言模型
            recreate_db: 是否重建向量数据库
        """
        self.vector_store = vector_store
        self.vector_retriever = vector_retriever
        self.bm25_retriever = bm25_retriever
        self.ensemble_retriever = ensemble_retriever
        self.reranker = reranker
        self.llm = llm

        if recreate_db or vector_store is None:
            self._initialize_components()

    def _initialize_components(self):
        """
        初始化各个组件
        """
        print("正在加载文档...")
        documents = load_documents()

        print("正在切分文档...")
        chunks = split_documents(documents)
        print(f"文档已切分为 {len(chunks)} 个块")

        print("正在创建向量数据库...")
        self.vector_store = create_vector_store(chunks, CHROMA_PATH)

        print("正在创建检索器...")
        self.vector_retriever = get_vector_retriever(self.vector_store, VECTOR_TOP_K)
        self.bm25_retriever = create_bm25_retriever(chunks, BM25_TOP_K)

        print("正在创建混合检索器...")
        self.ensemble_retriever = create_ensemble_retriever(
            self.vector_retriever,
            self.bm25_retriever,
            VECTOR_WEIGHT,
            BM25_WEIGHT,
            ENSEMBLE_TOP_K
        )

        print("正在创建重排序器...")
        self.reranker = create_reranker(top_k=RERANKER_TOP_K)

        print("正在创建LLM...")
        self.llm = create_llm()

        print("初始化完成！")

    def retrieve(self, query: str, use_reranker: bool = True) -> List[Document]:
        """
        检索相关文档

        参数:
            query: 用户问题
            use_reranker: 是否使用重排序

        返回:
            文档列表
        """
        initial_results = self.ensemble_retriever.invoke(query)

        if use_reranker and self.reranker:
            return self.reranker.rerank(query, initial_results, RERANKER_TOP_K)

        return initial_results[:RERANKER_TOP_K]

    def generate(self, query: str, context_docs: List[Document] = None) -> str:
        """
        生成回答

        参数:
            query: 用户问题
            context_docs: 上下文文档

        返回:
            生成的回答
        """
        if context_docs is None:
            context_docs = self.retrieve(query)

        prompt = build_rag_prompt(query, context_docs)
        response = generate_response(self.llm, prompt)

        return response

    def answer(self, query: str, return_context: bool = False) -> str:
        """
        回答问题

        参数:
            query: 用户问题
            return_context: 是否返回上下文

        返回:
            回答内容
        """
        context_docs = self.retrieve(query)
        answer = self.generate(query, context_docs)

        if return_context:
            return answer, context_docs

        return answer

    def ask(self, query: str) -> Tuple[str, List[Document]]:
        """
        问答接口

        参数:
            query: 用户问题

        返回:
            (回答, 上下文文档)元组
        """
        return self.answer(query, return_context=True)


def initialize_rag_system(recreate_db: bool = False) -> AcademicWarningRAG:
    """
    初始化RAG系统

    参数:
        recreate_db: 是否重建向量数据库

    返回:
        AcademicWarningRAG实例
    """
    return AcademicWarningRAG(recreate_db=recreate_db)


def ask_question(rag_system: AcademicWarningRAG, query: str) -> str:
    """
    提问

    参数:
        rag_system: RAG系统实例
        query: 问题

    返回:
        回答
    """
    return rag_system.answer(query)
