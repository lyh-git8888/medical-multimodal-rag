"""测试公共夹具。

注册表是进程内全局状态，用例之间必须隔离——否则前一个用例注册的模型
会污染后一个用例的 `get_enabled()` 结果。
"""

import pytest

from app.expert_imaging import registry


@pytest.fixture(autouse=True)
def _isolated_registry():
    registry.clear()
    yield
    registry.clear()
