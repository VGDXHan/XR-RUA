"""Adapt OpenAI Responses output to the station's ordered chat tool stream."""

import json

from .stream import Deltas, Dropped


def _function(item, index):
    return {
        "index": index,
        "id": item["call_id"],
        "type": "function",
        "function": {"name": item["name"], "arguments": item["arguments"]},
    }


def _feed(parser, **delta):
    parser.feed({"choices": [{"delta": delta}]})


def _complete(data):
    if data["status"] != "completed":
        raise Dropped(f"GPT 回复未完成（{data['status']}）")
    # The completed output is authoritative. Prefixes have already been delivered.
    parser = Deltas()
    for item in data["output"]:
        if item["type"] == "function_call":
            _feed(parser, tool_calls=[_function(item, len(parser.calls))])
        elif item["type"] == "message":
            for part in item["content"]:
                if part["type"] == "output_text":
                    _feed(parser, content=part["text"])
                elif part["type"] == "refusal":
                    _feed(parser, content=part["refusal"])
    parser.done = "tool_calls" if parser.calls else "stop"
    if usage := data.get("usage"):
        parser.usage = {
            key.replace("input_tokens", "prompt_tokens").replace("output_tokens", "completion_tokens"): value
            for key, value in usage.items()
        }
    return parser.response()


async def read_response(client, url, headers, payload, on_prefix):
    async with client.stream("POST", url, headers=headers, json=payload) as response:
        if response.status_code != 200:
            await response.aread()
            return response
        parser = Deltas(on_prefix)
        # Responses counts messages and reasoning items too. NativeBatch counts only calls.
        indices = {}
        try:
            if "text/event-stream" not in response.headers.get("content-type", ""):
                await response.aread()
                return _complete(response.json())
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:])
                kind = event["type"]
                if kind == "response.output_text.delta":
                    _feed(parser, content=event["delta"])
                elif kind == "response.output_item.added" and event["item"]["type"] == "function_call":
                    index = indices[event["output_index"]] = len(indices)
                    _feed(parser, tool_calls=[_function(event["item"], index)])
                elif kind == "response.function_call_arguments.delta":
                    index = indices[event["output_index"]]
                    _feed(parser, tool_calls=[{"index": index, "function": {"arguments": event["delta"]}}])
                elif kind in ("response.completed", "response.failed", "response.incomplete"):
                    return _complete(event["response"])
        except (TypeError, ValueError, AttributeError, KeyError, IndexError, RecursionError):
            pass
        raise Dropped("GPT 回复中断或格式无效")
