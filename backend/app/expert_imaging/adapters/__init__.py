"""内置适配器集合。真模型接入时在 `main.py` 的 lifespan 里注册并显式打开。"""

from app.expert_imaging.adapters.stub import StubImagingExpert

__all__ = ["StubImagingExpert"]
