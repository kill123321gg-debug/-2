"""
大语言模型模块
使用Ollama调用本地qwen3模型
"""
from typing import Optional, List, Dict, Any
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from config import LLM_MODEL, LLM_BASE_URL


def create_llm(
    model: str = None,
    base_url: str = None,
    temperature: float = 0.1,
    max_tokens: int = 2048
):
    """
    创建LLM实例

    参数:
        model: 模型名称
        base_url: Ollama服务地址
        temperature: 温度参数
        max_tokens: 最大token数

    返回:
        ChatOllama实例
    """
    if model is None:
        model = LLM_MODEL
    if base_url is None:
        base_url = LLM_BASE_URL

    llm = ChatOllama(
        model=model,
        base_url=base_url,
        temperature=temperature,
        num_predict=max_tokens
    )

    return llm


def generate_response(llm, prompt: str) -> str:
    """
    生成响应

    参数:
        llm: 大语言模型实例
        prompt: 提示词

    返回:
        模型生成的响应
    """
    response = llm.invoke(prompt)
    return response.content


class AcademicWarningPrompt:
    """
    学业预警问答提示词模板
    """

    @staticmethod
    def get_system_prompt() -> str:
        """
        获取系统提示词

        返回:
            系统提示词
        """
        return """你是一个专门回答学生关于学业预警问题的智能助手。

你的职责是：
1. 只根据提供的参考资料回答问题
2. 如果问题超出参考资料范围，明确告知学生无法回答
3. 使用友好、耐心的语气回答问题
4. 引用相关的具体条款和内容

重要规则：
- 禁止编造或捏造任何信息
- 只能使用参考资料中的信息进行回答
- 如果参考资料中没有相关信息，请直接说明"根据提供的资料，我无法回答这个问题"
- 回答要准确、简洁、清晰

参考资料：
{context}

请根据以上参考资料回答学生的问题。如果问题与学业预警无关，请告知学生你只能回答与学业预警相关的问题。"""

    @staticmethod
    def get_user_prompt(query: str) -> str:
        """
        获取用户提示词

        参数:
            query: 用户问题

        返回:
            用户提示词
        """
        return f"""学生问题：{query}

请根据上述参考资料回答学生的问题。"""

    @staticmethod
    def create_prompt_template():
        """
        创建提示词模板

        返回:
            ChatPromptTemplate实例
        """
        return ChatPromptTemplate.from_messages([
            ("system", AcademicWarningPrompt.get_system_prompt()),
            ("human", AcademicWarningPrompt.get_user_prompt("{query}"))
        ])


def build_rag_prompt(query: str, context_docs: List) -> str:
    """
    构建RAG提示词

    参数:
        query: 用户问题
        context_docs: 上下文文档列表

    返回:
        完整的提示词
    """
    context = "\n\n".join([
        f"【参考内容 {i+1}】\n{doc.page_content}"
        for i, doc in enumerate(context_docs)
    ])

    system_prompt = AcademicWarningPrompt.get_system_prompt().format(context=context)
    user_prompt = AcademicWarningPrompt.get_user_prompt(query)

    return f"{system_prompt}\n\n{user_prompt}"
