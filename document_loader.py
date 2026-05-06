"""
文档加载模块
使用PyPDFLoader加载PDF格式的文档
"""
from langchain_community.document_loaders import PyPDFLoader
from typing import List
from langchain_core.documents import Document


def load_pdf(pdf_path: str) -> List[Document]:
    """
    加载PDF文档

    参数:
        pdf_path: PDF文件路径

    返回:
        文档列表
    """
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    return documents


def load_documents() -> List[Document]:
    """
    加载知识库文档

    返回:
        文档列表
    """
    from config import PDF_PATH
    return load_pdf(PDF_PATH)
