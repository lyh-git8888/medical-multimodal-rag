"""M5 LLM/MCP 客户端入口。

对外只暴露各子模块，业务代码按需 import。
"""

from app.llm import client, prompts

__all__ = ["client", "prompts"]
