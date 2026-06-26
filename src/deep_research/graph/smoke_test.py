"""Minimal smoke test — verifies graph compiles and dependencies import."""

from __future__ import annotations

from deep_research.graph.builder import graph


def main() -> None:
    print("LangGraph compiled:", graph)
    print("Nodes:", list(graph.get_graph().nodes))
    print("OK — replace stub nodes with real implementations next.")


if __name__ == "__main__":
    main()
