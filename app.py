"""
Web交互界面
使用Gradio构建交互式问答界面
"""
import gradio as gr
from rag_chain import initialize_rag_system, ask_question


def create_web_ui(rag_system=None, port: int = 7860):
    """
    创建Web界面
    """
    if rag_system is None:
        rag_system = initialize_rag_system(recreate_db=False)

    example_questions = [
        "学业预警工作由谁负责？",
        "什么情况下会被黄色预警？",
        "红色预警的条件是什么？绩点低于多少算红色预警？",
        "绩点1.7，2门必修不及格会收到什么预警？",
        "如果一学期挂了4门必修课，会收到什么预警？会有哪些措施？",
        "我有3门选修课没过，会预警吗？"
    ]

    with gr.Blocks(title="学业预警知识问答系统", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🎓 学业预警知识问答系统")
        gr.Markdown("### 基于RAG的智能问答系统")

        chatbot = gr.Chatbot(height=400)
        msg = gr.Textbox(label="输入您的问题", placeholder="请输入关于学业预警的问题...", lines=2)

        with gr.Row():
            submit_btn = gr.Button("提交问题", variant="primary")
            clear_btn = gr.Button("清空对话")

        gr.Examples(examples=example_questions, inputs=msg, label="示例问题")

        def respond(message, history):
            if not message:
                return "", gr.Chatbot(value=[])
            try:
                answer = ask_question(rag_system, message)
                if history is None:
                    history = []
                new_history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": answer}]
                return "", gr.Chatbot(value=new_history)
            except Exception as e:
                if history is None:
                    history = []
                new_history = history + [{"role": "user", "content": message}, {"role": "assistant", "content": f"错误: {str(e)}"}]
                return "", gr.Chatbot(value=new_history)

        submit_btn.click(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
        msg.submit(fn=respond, inputs=[msg, chatbot], outputs=[msg, chatbot])
        clear_btn.click(fn=lambda: ("", gr.Chatbot(value=[])), outputs=[msg, chatbot])

    demo.launch(server_port=port, share=False)


if __name__ == "__main__":
    create_web_ui()
