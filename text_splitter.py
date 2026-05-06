"""
文档智能切分模块
使用RecursiveCharacterTextSplitter进行文档切分
"""
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from typing import List
from config import CHUNK_SIZE, CHUNK_OVERLAP


def create_text_splitter():
    """
    创建文本切分器

    返回:
        RecursiveCharacterTextSplitter实例
    """
    return RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", "。", "！", "？", ".", "!", "?", " ", ""],
        keep_separator=False
    )


def split_documents(documents: List[Document]) -> List[Document]:
    """
    切分文档

    参数:
        documents: 原始文档列表

    返回:
        切分后的文档列表
    """
    text_splitter = create_text_splitter()
    chunks = text_splitter.split_documents(documents)
    return chunks


def get_chunks_with_metadata(chunks: List[Document]) -> List[dict]:
    """
    获取带元数据的文本块

    参数:
        chunks: 切分后的文档列表

    返回:
        包含文本和元数据的字典列表
    """
    return [
        {
            "content": chunk.page_content,
            "metadata": chunk.metadata
        }
        for chunk in chunks
    ]
