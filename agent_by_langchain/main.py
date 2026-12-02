import os

from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.callbacks import get_openai_callback
from langchain_community.document_loaders import TextLoader, PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from agent_by_langchain.commen.depends import BGEEmbeddings
from config import LLM_MODEL, LLM_API_KEY, LLM_BASE_URL

llm = ChatOpenAI(model=LLM_MODEL,api_key=LLM_API_KEY,
                 base_url=LLM_BASE_URL,temperature=0)
embeddings = BGEEmbeddings(model_name="BAAI/bge-small-zh-v1.5")

if not os.path.exists("./chroma_lc"):
    #导入内容
    docs = TextLoader("./commen/公司制度.md",encoding="utf-8").load()
    pdf = PyPDFLoader("./commen/云启科技发展史.pdf").load()

    #切分
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=75,
        separators=["\n\n", "\n", "。", "！", "？", "；", "，", " ", ""]
    )
    chunks_dock = splitter.split_documents(docs)
    chunks_pdf = splitter.split_documents(pdf)

    # ③ 入库（= 第 14 课建库 + embed + add，三合一）
    for d in chunks_dock:
        d.metadata["source_type"] = "docs"
    for d in chunks_pdf:
        d.metadata["source_type"] = "pdf"
    vectorstore = Chroma.from_documents(
        documents=chunks_dock + chunks_pdf,
        embedding=embeddings,
        persist_directory="./chroma_lc",
        collection_name="my_collection"
    )
else:
    vectorstore = Chroma(
        persist_directory="./chroma_lc",
        embedding_function=embeddings,
        collection_name="my_collection",
    )

# ④ Retriever（= collection.query + Top-K；search_kwargs 就是查询参数）
retriever_docs = vectorstore.as_retriever(
    search_kwargs={"filter": {"source_type": "docs"},"k": 3})
retriever_pdf = vectorstore.as_retriever(
    search_kwargs={"filter": {"source_type": "pdf"}, "k": 3})

ensemble = EnsembleRetriever(
    retrievers=[retriever_docs, retriever_pdf],
    weights=[0.5, 0.5],   # 按需调
)

def format_docs(hits):   # = build_context：带编号拼资料区
    return "\n---\n".join(
        f"[{i}] {d.page_content}" for i, d in enumerate(hits))

template = """你是企业知识库助手。仅根据以下资料回答问题：
1. 资料里有答案 → 准确回答，句末用 [编号] 标注引用；
2. 资料里没有 → 只回答"资料中未提及"，绝不编造。

资料：
{context}

问题：{question}"""

prompt = ChatPromptTemplate.from_template(template)

# ⑤ LCEL 管道（= answer() 的五步）
chain = (
    {"context": ensemble | format_docs, "question": RunnablePassthrough()}
    | prompt | llm | StrOutputParser()
)

if __name__ == "__main__":
    while True:
        q = input("\n🙋 提问（exit 退出）：").strip()
        if q.lower() == "exit":
            break
        with get_openai_callback() as cb:
            print("🤖", chain.invoke(q))

        print(f"总 tokens: {cb.total_tokens}")
        print(f"输入 tokens: {cb.prompt_tokens}")
        print(f"输出 tokens: {cb.completion_tokens}")
        print(f"总成本 (USD): ${cb.total_cost}")