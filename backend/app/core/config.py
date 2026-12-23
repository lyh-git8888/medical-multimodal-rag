"""分层配置。

设计原则：
1. 全项目只有这里读环境变量，其他模块一律 `from app.core.config import get_settings`；
2. 所有字段带类型与默认值，默认值即为「离线可跑」；
3. 非法配置在启动时立刻失败，不允许带着错误配置跑进图里；
4. 配置对象可安全打印（密钥类字段自动打码）。

对应的环境变量模板见 backend/.env.example，键名一一对应（大小写不敏感）。
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, ValidationError, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# backend/ 根目录：config.py 位于 backend/app/core/，向上三级
BASE_DIR = Path(__file__).resolve().parents[2]

# 生产环境禁止沿用的占位值
_INSECURE_SECRETS = {
    "",
    "please-change-me-in-prod",
    "dev-only-secret-change-in-prod-0123456789",
    "change-me",
    "secret",
}


class Settings(BaseSettings):
    """运行时配置。字段按用途分区，与环境变量同名（小写 ↔ 大写）。"""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # 允许 .env 中存在未被本类消费的键，避免误伤其他工具
    )

    # ---------- 应用 ----------
    app_name: str = "medical-rag-backend"
    app_env: Literal["dev", "test", "prod"] = "dev"
    debug: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"
    log_json: bool = True

    # ---------- HTTP ----------
    api_host: str = "0.0.0.0"
    api_port: int = Field(8000, ge=1, le=65535)
    api_prefix: str = "/api/v1"
    cors_origins: str = "http://localhost:5173"  # 逗号分隔，见 cors_origin_list

    # ---------- 限流（网关层） ----------
    rate_limit_requests: int = Field(30, ge=1)
    rate_limit_window_s: int = Field(60, ge=1)

    # ---------- 鉴权（① 网关） ----------
    jwt_secret: str = "dev-only-secret-change-in-prod-0123456789"  # 41 字节，满足 HS256 最低建议长度
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = Field(720, gt=0)
    admin_token: str = "dev-admin-token"

    # ---------- 持久化 ----------
    state_db_path: Path = Path("./data/state.sqlite3")
    state_ttl_hours: int = Field(72, gt=0)
    audit_enabled: bool = True
    upload_dir: Path = Path("./data/uploads")
    upload_max_mb: int = Field(10, gt=0, le=50)          # 单文件上限
    upload_max_files: int = Field(9, gt=0, le=20)         # 单次上传张数

    # ---------- 向量库（接口隔离） ----------
    vector_backend: Literal["local", "pgvector"] = "local"
    vector_index_dir: Path = Path("./data/index")
    vector_collection: str = "medical_kb"
    pgvector_dsn: str = ""
    index_version: str = "dev-0001"

    # ---------- LLM ----------
    llm_provider: Literal["stub", "deepseek", "openai_compat"] = "stub"
    llm_base_url: str = "https://api.deepseek.com"
    llm_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_s: int = Field(60, gt=0)
    llm_max_retries: int = Field(3, ge=0, le=10)  # R1 可重试层的退避次数上限
    llm_temperature: float = Field(0.2, ge=0.0, le=2.0)

    # ---------- VLM ----------
    vlm_provider: Literal["stub", "openai_compat"] = "stub"
    vlm_base_url: str = "https://api.siliconflow.cn/v1"
    vlm_api_key: str = ""
    vlm_model: str = "Qwen/Qwen2.5-VL-72B-Instruct"
    vlm_timeout_s: int = Field(90, gt=0)
    vlm_max_images: int = Field(6, ge=1, le=32)

    # ---------- Embedding ----------
    embed_provider: Literal["stub", "openai_compat", "local"] = "stub"
    embed_base_url: str = "https://api.siliconflow.cn/v1"
    embed_api_key: str = ""
    embed_model: str = "BAAI/bge-m3"
    embed_dim: int = Field(1024, gt=0)
    embed_batch_size: int = Field(32, ge=1, le=256)

    # ---------- Rerank ----------
    rerank_provider: Literal["stub", "openai_compat", "local"] = "stub"
    rerank_base_url: str = "https://api.siliconflow.cn/v1"
    rerank_api_key: str = ""
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    rerank_timeout_s: int = Field(20, gt=0)

    # ---------- OCR ----------
    ocr_enabled: bool = False
    ocr_lang: str = "ch"
    ocr_min_conf: float = Field(0.6, ge=0.0, le=1.0)

    # ---------- 影像专家模型通道（默认关闭） ----------
    # 打开后 ③ 才会把 exam_refs 交给已注册（且 enabled）的模型；
    # 注册表默认为空、模型默认关闭，所以打开本身不会产生任何调用。
    expert_imaging_enabled: bool = False
    expert_imaging_timeout_s: int = Field(30, ge=1, le=300)

    # ---------- 共享预算（只由 guardrails 扣减） ----------
    budget_retrieve_left: int = Field(3, ge=0)
    budget_rewrite_left: int = Field(2, ge=0)
    budget_llm_left: int = Field(12, ge=0)
    budget_triage_retry: int = Field(0, ge=0, le=1)
    recursion_limit: int = Field(20, ge=5, le=200)

    # ---------- 检索参数 ----------
    retrieve_top_k: int = Field(20, ge=1, le=200)
    rerank_top_n: int = Field(6, ge=1, le=50)
    rrf_k: int = Field(60, ge=1)
    dense_weight: float = Field(0.6, ge=0.0, le=1.0)
    sparse_weight: float = Field(0.4, ge=0.0, le=1.0)
    min_evidence_score: float = Field(0.2, ge=0.0, le=1.0)

    # ---------- 置信度三因子 ----------
    conf_high: float = Field(0.75, ge=0.0, le=1.0)
    conf_mid: float = Field(0.50, ge=0.0, le=1.0)
    conf_w_extract: float = Field(0.3, ge=0.0, le=1.0)
    conf_w_support: float = Field(0.4, ge=0.0, le=1.0)
    conf_w_verify: float = Field(0.3, ge=0.0, le=1.0)

    # ---------- 抽取自检 ----------
    extract_min_hit_rate: float = Field(0.4, ge=0.0, le=1.0)

    # ---------- 图片质量（① 网关） ----------
    quality_blur_var_min: float = Field(100.0, ge=0.0)
    quality_expo_low: int = Field(40, ge=0, le=255)
    quality_expo_high: int = Field(220, ge=0, le=255)

    # ---------- 脱敏 ----------
    privacy_mask_name: bool = True
    privacy_mask_phone: bool = True
    privacy_mask_id_card: bool = True
    privacy_mask_mrn: bool = True
    privacy_mask_address: bool = True

    # ---------------- 校验 ----------------

    @field_validator("state_db_path", "vector_index_dir", "upload_dir")
    @classmethod
    def _absolutize(cls, value: Path) -> Path:
        """相对路径统一按 backend/ 解析，避免启动目录不同导致数据落错位置。"""
        return value if value.is_absolute() else (BASE_DIR / value).resolve()

    @model_validator(mode="after")
    def _check(self) -> "Settings":
        # 1) 生产环境不能沿用开发占位密钥，否则 JWT 可被伪造
        if self.app_env == "prod":
            if self.jwt_secret in _INSECURE_SECRETS or len(self.jwt_secret) < 32:
                raise ValueError("prod 环境 JWT_SECRET 必须替换为长度 >= 32 的随机值")
            if self.jwt_secret == self.admin_token:
                raise ValueError("JWT_SECRET 与 ADMIN_TOKEN 不能相同")
            if not self.log_json:
                raise ValueError("prod 环境 LOG_JSON 必须为 true")

        # 2) 选了 pgvector 却没给连接串，属于配置矛盾，直接失败
        if self.vector_backend == "pgvector" and not self.pgvector_dsn:
            raise ValueError("VECTOR_BACKEND=pgvector 时必须提供 PGVECTOR_DSN")

        # 3) 选了真实模型却没给 key，同样提前失败，避免图跑到一半才报 401
        for provider_field, key_field in (
            ("llm_provider", "llm_api_key"),
            ("vlm_provider", "vlm_api_key"),
            ("embed_provider", "embed_api_key"),
            ("rerank_provider", "rerank_api_key"),
        ):
            provider = getattr(self, provider_field)
            if provider not in ("stub", "local") and not getattr(self, key_field):
                raise ValueError(f"{provider_field}={provider} 时必须提供 {key_field.upper()}")

        # 4) 融合权重必须归一，否则召回与词法两路分数不可比
        if abs(self.dense_weight + self.sparse_weight - 1.0) > 1e-6:
            raise ValueError("DENSE_WEIGHT 与 SPARSE_WEIGHT 之和必须为 1.0")

        # 5) 三因子权重同理；不归一化的置信度总分没有阈值意义
        total_w = self.conf_w_extract + self.conf_w_support + self.conf_w_verify
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError("CONF_W_EXTRACT/SUPPORT/VERIFY 之和必须为 1.0")

        # 6) 阈值必须单调：MID 高于 HIGH 会让「中低置信」永远不触发
        if self.conf_mid >= self.conf_high:
            raise ValueError("CONF_MID 必须小于 CONF_HIGH")

        # 7) 精排后保留条数不能超过召回候选数
        if self.rerank_top_n > self.retrieve_top_k:
            raise ValueError("RERANK_TOP_N 不能大于 RETRIEVE_TOP_K")

        # 8) 首次启动自动创建数据目录，不让业务代码处理「目录不存在」
        self.state_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.vector_index_dir.mkdir(parents=True, exist_ok=True)
        self.upload_dir.mkdir(parents=True, exist_ok=True)
        return self

    # ---------------- 派生属性 ----------------

    @property
    def cors_origin_list(self) -> list[str]:
        return [item.strip() for item in self.cors_origins.split(",") if item.strip()]

    @property
    def is_offline(self) -> bool:
        """所有模型能力均为 stub，此时全链路不产生任何外网请求。"""
        return (
            self.llm_provider == "stub"
            and self.vlm_provider == "stub"
            and self.embed_provider == "stub"
            and self.rerank_provider == "stub"
        )

    @property
    def budget_defaults(self) -> dict[str, int]:
        """初始预算：每次任务一份，由 gateway 注入 State，guardrails 扣减。"""
        return {
            "retrieve_left": self.budget_retrieve_left,
            "rewrite_left": self.budget_rewrite_left,
            "llm_left": self.budget_llm_left,
            "triage_retry": self.budget_triage_retry,
        }

    @property
    def confidence_weights(self) -> dict[str, float]:
        return {
            "extract": self.conf_w_extract,
            "support": self.conf_w_support,
            "verify": self.conf_w_verify,
        }

    @property
    def index_path(self) -> Path:
        """当前索引版本的目录，切换版本只改 INDEX_VERSION。"""
        return self.vector_index_dir / self.index_version

    def safe_dump(self) -> dict[str, object]:
        """可安全打印的配置快照：密钥、连接串、Token 一律打码。"""
        sensitive = ("key", "secret", "token", "dsn", "password")
        out: dict[str, object] = {}
        for name, value in self.model_dump().items():
            if any(word in name for word in sensitive) and value:
                out[name] = "***"
            else:
                out[name] = value
        return out


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """进程内单例。配置错误时抛出带字段名的 RuntimeError，便于启动日志定位。"""
    try:
        return Settings()
    except ValidationError as exc:
        fields = ", ".join(
            ".".join(str(part) for part in err["loc"]) or "<root>" for err in exc.errors()
        )
        raise RuntimeError(f"配置校验失败，请检查 .env：{fields}") from exc


def reset_settings_cache() -> None:
    """仅供测试：修改环境变量后重新加载。"""
    get_settings.cache_clear()
