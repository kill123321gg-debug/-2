"""
主程序入口
"""
import os
import sys


def main():
    """
    主函数
    """
    print("=" * 50)
    print("学业预警知识问答系统")
    print("=" * 50)

    print("\n初始化RAG系统...")
    from rag_chain import initialize_rag_system, ask_question

    try:
        rag_system = initialize_rag_system(recreate_db=False)
    except FileNotFoundError:
        print("向量数据库不存在，将重新构建...")
        rag_system = initialize_rag_system(recreate_db=True)

    print("\n" + "=" * 50)
    print("系统已就绪！")
    print("=" * 50)

    print("\n示例问题：")
    example_questions = [
        "学业预警工作由谁负责？",
        "什么情况下会被黄色预警？",
        "红色预警的条件是什么？绩点低于多少算红色预警？",
        "绩点1.7，2门必修不及格会收到什么预警？",
        "如果一学期挂了4门必修课，会收到什么预警？会有哪些措施？",
        "我有3门选修课没过，会预警吗？"
    ]

    for i, q in enumerate(example_questions, 1):
        print(f"{i}. {q}")

    print("\n" + "-" * 50)

    while True:
        try:
            query = input("\n请输入您的问题（输入'quit'退出）: ").strip()

            if not query:
                print("问题不能为空，请重新输入！")
                continue

            if query.lower() in ['quit', 'exit', 'q']:
                print("感谢使用，再见！")
                break

            print("\n正在检索和生成回答...")
            answer = ask_question(rag_system, query)

            print("\n" + "=" * 50)
            print("回答：")
            print("=" * 50)
            print(answer)
            print("=" * 50)

        except KeyboardInterrupt:
            print("\n\n程序被用户中断，感谢使用！")
            break
        except Exception as e:
            print(f"\n处理问题时出错: {str(e)}")
            print("请重新输入您的问题。")


if __name__ == "__main__":
    main()
