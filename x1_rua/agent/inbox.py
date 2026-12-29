"""What passes between the user and a running task. The window and the task threads share it."""

from collections import deque

NOBODY = "无人应答，按最像的继续"


def native_question(record):
    """Only a delivered, terminal ask has a question to show or link to a reply."""
    calls = record.get("tool_calls")
    if calls and calls[-1]["name"] == "ask":
        call = calls[-1]
        if call.get("status") == "completed" and call.get("feedback") != NOBODY:
            return call["arguments"]["question"]
    return None


class Inbox:
    """Deliver user remarks to the next decision and interrupt the current turn."""

    def __init__(self):
        self.on_text = lambda: None
        self.texts = deque()

    def send(self, text):
        self.texts.append(text)
        self.on_text()

    def take(self):
        return [self.texts.popleft() for _ in range(len(self.texts))]
