import json
import time
import uuid


def completion_events(model_name, content):
    metadata = {"id": f"chatcmpl-{uuid.uuid4()}", "object": "chat.completion.chunk",
                "created": int(time.time()), "model": model_name}

    def event(delta, finish=None):
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        return "data: " + json.dumps({**metadata, "choices": [choice]}) + "\n\n"

    yield event({"role": "assistant"})
    for offset in range(0, len(content), 128):
        yield event({"content": content[offset:offset + 128]})
    yield event({}, "stop")
    yield "data: [DONE]\n\n"
