"""Message / Memory — 通信协议与记忆存储"""
from collections import defaultdict
import logging

from pydantic import BaseModel

logger = logging.getLogger("ai_scientist")


# ============================================================
# Message — 通信协议
# ============================================================
class Message(BaseModel):
    """角色间通信的基本单位"""
    content: str = ""
    role: str = "user"                    # user / assistant / system
    cause_by: str = ""                    # 由哪个 Action 触发
    sent_from: str = ""                   # 发送者

    def to_dict(self) -> dict:
        return {"role": self.role, "content": self.content}


# ============================================================
# Memory — 记忆存储
# ============================================================
class Memory:
    """短期记忆：存储消息列表，支持按 Action 类型索引"""

    def __init__(self):
        self.storage: list[Message] = []
        self.index: dict[str, list[Message]] = defaultdict(list)

    def add(self, msg: Message):
        if msg in self.storage:
            return
        self.storage.append(msg)
        if msg.cause_by:
            self.index[msg.cause_by].append(msg)

    def add_batch(self, msgs: list[Message]):
        for m in msgs:
            self.add(m)

    def get(self, k: int = 0) -> list[Message]:
        """返回最近 k 条记忆，k=0 返回全部"""
        return self.storage[-k:] if k > 0 else self.storage[:]

    def get_by_action(self, action_name: str) -> list[Message]:
        """按 Action 名称检索"""
        return self.index.get(action_name, [])

    def clear(self):
        self.storage.clear()
        self.index.clear()
