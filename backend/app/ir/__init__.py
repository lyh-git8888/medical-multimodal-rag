"""M4 IR 结构化：术语 / 参考区间 / 危急值 三件套。

对外只暴露各模块的 reload() 热更新函数，业务代码直接从各子模块 import。
"""

from app.ir import critical, ref_range, term_dict

__all__ = ["critical", "ref_range", "term_dict"]
