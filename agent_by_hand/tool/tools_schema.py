# ========== ② 工具说明书（发给模型看） ==========
tools = [{
    "type": "function",
    "function": {
        "name":"retrieve",
        "description": "查询关于公司的规章制度以及公司历史，回答任何关于公司的问题前必须先调用此工具。"
                       "如果返回 found=False，说明知识库中没有相关内容。",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string","description": "用户询问的问题"},
                "top_k": {"type": "integer","description": "取相似度排名前的多少的内容,默认为3"}
            },
        "required": ["question"]}
    }
}]