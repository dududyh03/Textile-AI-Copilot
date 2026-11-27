# ⑧.⑤，为测试⑧的某个环节，单独创建一个测试文件


from rag import retrieve_knowledge


questions = [
    "真丝四件套为什么利润率可能比较低？",
    "普通纤维枕利润率低应该如何分析？",
    "如何判断不同零售渠道哪个更值得投入？"
]


for question in questions:
    print("\n" + "=" * 60)
    print("问题：" + question)
    print("-" * 60)

    results = retrieve_knowledge(question, top_k=3)

    for index, item in enumerate(results, start=1):
        print(
            f"{index}. {item['title']} "
            f"| distance={item['distance']:.4f}"
        )
