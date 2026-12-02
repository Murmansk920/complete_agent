# mini_agent.py —— 手写最小 Agent（AI Agent 开发实战）
import json
from openai import OpenAI, AuthenticationError, NotFoundError, RateLimitError, APITimeoutError, APIConnectionError, \
    BadRequestError

from tool.tools import TOOL_FUNCTIONS, init_txt_db, init_pdf_db, chroma_client, embed
from tool.tools_schema import tools
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL

client = OpenAI(api_key=LLM_API_KEY, base_url=LLM_BASE_URL)
init_txt_db("./tool/公司制度.md")
init_pdf_db("./tool/云启科技发展史.pdf")

SYSTEM_PROMPT = """你是一个严格依据知识库回答的助手。规则：
1. 回答任何问题前，必须先调用 retrieve 工具查询知识库。
2. 只能依据 retrieve 返回的 found=True 的 results 中的内容作答。
3. 如果 retrieve 返回 found=False，或返回内容与问题无关，必须直接回答“制度未提及”，不得使用你自己的知识补充、推测或编造。
4. 回答时注明依据的 source 和 section。
5. 不要跳过工具调用直接回答。"""

# ========== ③ Agent 核心：工具调用循环 ==========
def run_agent(user_input, max_rounds=3):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    called_tool = False
    for round_num in range(max_rounds):          # ★ 循环上限 = 死循环保护
        try:
            resp = client.chat.completions.create(
                model=LLM_MODEL, messages=messages, tools=tools,
                temperature=0, timeout=30,
            )
        except AuthenticationError:
            print("❌ API Key 无效，请检查 .env 中的 LLM_API_KEY\n")
            continue
        except NotFoundError:
            print(f"❌ 模型不存在：{LLM_MODEL}，请核对服务商文档的模型名\n")
            continue
        except RateLimitError:
            print("⏳ 触发限流，请稍候再试\n")
            continue
        except (APITimeoutError, APIConnectionError):
            print("🌐 网络超时，请检查网络后重试\n")
            continue
        except BadRequestError as e:
            if "too long" in str(e):
                print("📏 对话过长超出上下文窗口——这就是我们要解决的历史管理问题！\n")
                continue
            print(f"❌ 请求参数错误：{e}\n")
            continue
        msg = resp.choices[0].message
        reasoning = getattr(resp.choices[0].message, "reasoning_content", None)
        messages.append(msg)                     # 存档模型的本轮输出（tool_calls 或 content）
        print(f"思考过程：{reasoning}")
        print(f"第{round_num}轮消耗token为：{resp.usage.total_tokens}")

        # ── 分支判断：模型说完了，还是要求调工具？──
        if resp.choices[0].finish_reason == "stop":
            if not called_tool:
                # 模型没查库就想直接回答，强制它查
                messages.append({
                    "role": "user",
                    "content": "请先调用 retrieve 工具查询知识库，再根据结果回答。"
                })
                continue
            return msg.content              # ✅ 任务完成，返回答案

        round_num += 1

        # ── 工具分支：逐个执行模型要求的调用 ──
        for tc in msg.tool_calls:
            called_tool = True
            args = json.loads(tc.function.arguments)
            fn = TOOL_FUNCTIONS[tc.function.name]
            try:
                result = fn(**args)
            except Exception as e:
                result = f"工具执行失败：{type(e).__name__}"  # 一句话错误，不甩堆栈
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": str(result)[:2000],  # ★ 结果截断 300 字，护窗口护钱包
            })
        # ↺ for 循环自然回到下一轮请求

    return "⚠️ 达到最大轮数限制，任务未完成（可能存在循环调用）"

if __name__ == "__main__":
    while True:
        q = input("🧑 我：").strip()
        if q.lower() == "exit": break
        print(f"🤖 Agent：{run_agent(q)}\n")