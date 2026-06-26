"""报告节点 — 从 deep_research.nodes.report 重新导出，供 builder 注册图节点。"""

from deep_research.nodes.report import generate_report, splice_task_info

__all__ = ["generate_report", "splice_task_info"]
