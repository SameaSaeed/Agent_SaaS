"""LangGraph construction and compilation contracts."""

from typing import Protocol

from modules.graphiti.state import ChatGraphState


class GraphBuilder(Protocol):
    """Build a typed workflow without executing it."""

    def build_chat_graph(self) -> object: ...

    def compile_chat_graph(self, checkpointer: object | None = None) -> object: ...


class ChatGraphStateFactory(Protocol):
    """Validate and create graph input state."""

    def create(self, initial_state: ChatGraphState) -> ChatGraphState: ...
