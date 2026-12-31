# 串流事件

使用 `akasha.agents(stream=True)` 時，即使提供工具，前端仍可在模型生成文字時更新畫面。
`stream=False` 會回傳完整字串。`thinking` 只控制思考內容，無須開啟就能收到回答片段。

## 保留工具執行前的說明

只要依序附加 `answer_delta` 的文字，就能保留模型的操作說明和回答。
以下範例在收到工具結果時換行。若前端需要保存這段對話，請儲存 `transcript`。

```python
import akasha


def add_numbers(a: int, b: int) -> int:
    return a + b


tool = akasha.create_tool("Add two integers.", add_numbers, "add_numbers")
agent = akasha.agents(
    model="gemini:gemini-2.5-flash",
    tools=[tool],
    stream=True,
    verbose=False,
)


parts = []
for event in agent("請用 add_numbers 計算 20 + 22。"):
    if event["type"] == "answer_delta":
        parts.append(event["data"])
        print(event["data"], end="", flush=True)
    elif event["type"] == "tool" and parts:
        parts.append("\n")
        print()

transcript = "".join(parts)
final_answer = agent.response
```

## 同一個工具呼叫的事件順序

| 事件 | 事件內容範例 | 回答區動作 |
| --- | --- | --- |
| `answer_delta` | 我先算一下。 | 附加文字 |
| `progress` | 我先算一下。 | 已顯示，略過 |
| `tool` | 工具回傳 42 | 換行，保留前文 |
| `answer_delta` | 答案是 | 附加文字 |
| `answer_delta` | 42。 | 附加文字 |
| `answer` | 答案是42。 | 已顯示，略過 |

畫面保留「我先算一下。」和「答案是42。」兩行。`agent.response` 和日誌的 `response` 只保留「答案是42。」。

- 若只需要正式答案，可只讀取 `answer`。
- 若模型直接呼叫工具而未提供前言，`progress` 會提供工具名稱，可顯示在獨立狀態欄。
- `thinking` 是供應商可選的推理內容，和公開的操作說明分開處理。
- 片段大小取決於供應商。Ollama 的 JSON 工具模式需先解析整輪動作，可能一次送出完整回答。

## `ask` 的串流格式

`ask(stream=True, thinking=False)` 直接產生文字片段。若開啟 `thinking=True`，請串接 `answer` 事件的文字，並分開處理 `thinking`。只有 Agent 會送出 `answer_delta`。
