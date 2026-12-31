# With `akasha.agents(stream=True)`, a UI can display text as the model generates it,
even when tools are available. With `stream=False`, the agent returns a string.
Text deltas work independently of `thinking`.

## Keep the explanation before a tool call

Append each `answer_delta` to keep the model's narration and answer in order.
This example inserts a line break after a tool result. Save `transcript` to
keep that conversation in your UI history.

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
for event in agent("Use add_numbers to calculate 20 + 22."):
    if event["type"] == "answer_delta":
        parts.append(event["data"])
        print(event["data"], end="", flush=True)
    elif event["type"] == "tool" and parts:
        parts.append("\n")
        print()

transcript = "".join(parts)
final_answer = agent.response
```

## Example event sequence

| Event | Example content | Transcript action |
| --- | --- | --- |
| `answer_delta` | Let me calculate. | Append text |
| `progress` | Let me calculate. | Already shown, skip |
| `tool` | Tool returns 42 | Insert a line break |
| `answer_delta` | The answer | Append text |
| `answer_delta` |  is 42. | Append text |
| `answer` | The answer is 42. | Already shown, skip |

The transcript keeps “Let me calculate.” and “The answer is 42.” on separate
lines. Both `agent.response` and the logged `response` contain only “The answer is 42.”

- For confirmed answers alone, consume only `answer`.
- When the model calls a tool without narration, `progress` supplies the tool name. You can show it in a separate status area.
- Optional `thinking` events are separate from the public operation description.
- Chunk size depends on the provider. Ollama JSON tool mode parses a complete action first and may send the whole answer at once.

## Streaming with `ask`

`ask(stream=True, thinking=False)` yields text chunks directly. With
`thinking=True`, concatenate the `answer` chunks and handle `thinking` separately.
Only agents emit `answer_delta`.
