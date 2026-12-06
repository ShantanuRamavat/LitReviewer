"""
Application configuration.

All settings are read from environment variables (or a .env file) and
validated at startup via pydantic-settings.  Import `get_settings()` anywhere
in the codebase — the result is cached so the environment is only parsed once.
"""

from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

SUPPORTED_PROVIDERS = ("groq", "anthropic", "gemini", "openai")


class Settings(BaseSettings):
    """Validated application settings loaded from environment variables.

    Pydantic will raise a ``ValidationError`` at process start if any required
    variable is missing or has the wrong type, giving a clear error before any
    request is served.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",  # silently discard unknown env vars
    )

    # -------------------------------------------------------------------------
    # Application
    # -------------------------------------------------------------------------
    app_name: str = Field(default="LitReviewer API", description="Human-readable app name.")
    environment: str = Field(
        default="development",
        description="Runtime environment: development | staging | production.",
    )
    log_level: str = Field(default="INFO", description="Logging level (DEBUG/INFO/WARNING/ERROR).")
    api_version: str = Field(default="v1", description="API version prefix, e.g. 'v1'.")
    cors_origins: list[str] = Field(
        default=["http://localhost:3000"],
        description="List of allowed CORS origins for the frontend.",
    )

    # -------------------------------------------------------------------------
    # LLM — Provider selection
    # -------------------------------------------------------------------------
    llm_provider: str = Field(
        default="groq",
        description=(
            "Active LLM provider. Supported values: 'groq', 'anthropic', 'gemini', 'openai'. "
            "Changing this value requires the corresponding API key to be set."
        ),
    )

    # Per-agent provider overrides.  Empty string means "inherit llm_provider".
    research_llm_provider: str = Field(default="", description="LLM provider for ResearchAgent. Empty = use llm_provider.")
    writer_llm_provider: str = Field(default="", description="LLM provider for WriterAgent. Empty = use llm_provider.")
    critic_llm_provider: str = Field(default="", description="LLM provider for CriticAgent. Empty = use llm_provider.")
    factchecker_llm_provider: str = Field(default="", description="LLM provider for FactCheckerAgent. Empty = use llm_provider.")

    # -------------------------------------------------------------------------
    # LLM — Groq (primary)
    # -------------------------------------------------------------------------
    groq_api_key: SecretStr = Field(default="", description="Groq API key (console.groq.com).")
    groq_model: str = Field(
        default="llama-3.3-70b-versatile",
        description="Groq model identifier.",
    )
    groq_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="LLM sampling temperature (lower = more deterministic).",
    )

    # -------------------------------------------------------------------------
    # LLM — Anthropic Claude (alternative)
    # -------------------------------------------------------------------------
    anthropic_api_key: SecretStr = Field(default="", description="Anthropic API key.")
    anthropic_model: str = Field(
        default="claude-sonnet-4-6",
        description="Anthropic Claude model identifier.",
    )
    anthropic_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="LLM sampling temperature (lower = more deterministic).",
    )

    # -------------------------------------------------------------------------
    # LLM — Google Gemini (alternative)
    # -------------------------------------------------------------------------
    gemini_api_key: SecretStr = Field(default="", description="Google AI Studio / Vertex AI API key.")
    gemini_model: str = Field(
        default="gemini-3.6-flash",
        description="Gemini model identifier.",
    )
    gemini_temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="LLM sampling temperature (lower = more deterministic).",
    )

    # -------------------------------------------------------------------------
    # LLM — OpenAI (alternative)
    # -------------------------------------------------------------------------
    openai_api_key: SecretStr = Field(default="", description="OpenAI API key.")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model identifier.")
    openai_temperature: float = Field(default=0.2, ge=0.0, le=1.0)

    # -------------------------------------------------------------------------
    # LLM — Per-role model routing
    #
    # Each value is a model spec "provider:model" (e.g. "groq:llama-3.1-8b-instant",
    # "anthropic:claude-sonnet-4-6", "openai:gpt-4o-mini").  A bare provider name
    # ("groq") uses that provider's default model.  Empty = fall back to the
    # agent-level provider override, then to LLM_PROVIDER.
    #
    # Roles map to individual LLM jobs, so a cheap model can write search
    # queries while a strong model writes the final report.
    # -------------------------------------------------------------------------
    model_planner: str = Field(default="", description="Writes search queries (ResearchAgent).")
    model_tool_agent: str = Field(default="", description="Decides which tools to call (ResearchAgent).")
    model_synthesizer: str = Field(default="", description="Extracts findings from sources.")
    model_factchecker: str = Field(default="", description="Verifies findings.")
    model_critic: str = Field(default="", description="Scores research quality.")
    model_writer: str = Field(default="", description="Writes the report sections.")
    model_citation_judge: str = Field(default="", description="Checks claim ↔ source support.")
    model_compressor: str = Field(default="", description="Summarises earlier findings.")
    model_qa: str = Field(default="", description="Answers follow-up questions over memory.")
    model_eval_judge: str = Field(default="", description="Independent judge used by eval scripts.")

    # -------------------------------------------------------------------------
    # Web Search — Tavily
    # -------------------------------------------------------------------------
    tavily_api_key: SecretStr = Field(default="", description="Tavily Search API key.")
    tavily_max_results: int = Field(
        default=20,
        ge=1,
        le=20,
        description="Maximum number of search results per Tavily query.",
    )

    # -------------------------------------------------------------------------
    # Database — PostgreSQL
    # -------------------------------------------------------------------------
    postgres_url: SecretStr = Field(
        default="postgresql+asyncpg://research_user:research_pass@localhost:5432/research",
        description="Async SQLAlchemy connection URL (must use asyncpg driver).",
    )
    postgres_pool_size: int = Field(default=10, ge=1, description="SQLAlchemy connection pool size.")
    postgres_max_overflow: int = Field(
        default=20,
        ge=0,
        description="Maximum connections above pool_size allowed during peak load.",
    )
    postgres_pool_recycle: int = Field(
        default=1800,
        ge=60,
        description="Seconds before idle connections are recycled (prevents stale connections).",
    )

    # -------------------------------------------------------------------------
    # Database — Qdrant
    # -------------------------------------------------------------------------
    qdrant_url: str = Field(
        default="http://localhost:6333",
        description="Qdrant REST API base URL.",
    )
    qdrant_timeout_seconds: float = Field(
        default=30.0,
        gt=0.0,
        description=(
            "HTTP timeout for Qdrant requests. The client library defaults to 5s, which a "
            "cold sparse index or a hybrid query with a large prefetch can exceed — the "
            "server completes the query and the client has already given up."
        ),
    )
    qdrant_collection_name: str = Field(
        default="litreviewer_kb",
        description=(
            "Name of the Qdrant collection used as the knowledge base.  The collection "
            "uses named vectors: 'dense' (bge, cosine) and 'bm25' (sparse, IDF modifier)."
        ),
    )

    # -------------------------------------------------------------------------
    # Database — Redis
    # -------------------------------------------------------------------------
    redis_url: str = Field(
        default="redis://localhost:6379",
        description="Redis connection URL.",
    )

    # -------------------------------------------------------------------------
    # Research tuning
    # -------------------------------------------------------------------------
    max_iterations: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Maximum number of research→fact-check→critique loop iterations.",
    )
    min_quality_score: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum CriticAgent quality score before proceeding to WriterAgent.",
    )
    rag_top_k: int = Field(
        default=8,
        ge=1,
        le=20,
        description="Number of chunks to retrieve from Qdrant per query.",
    )

    # -------------------------------------------------------------------------
    # RAG — Embedding model
    # -------------------------------------------------------------------------
    embedding_model: str = Field(
        default="BAAI/bge-large-en-v1.5",
        description=(
            "HuggingFace sentence-transformers model for document and query embedding. "
            "Must produce 1024-dimensional vectors to match the Qdrant collection schema. "
            "Model is downloaded to the HuggingFace cache on first use."
        ),
    )
    rag_chunk_size: int = Field(
        default=1200,
        ge=100,
        le=4000,
        description=(
            "Maximum chunk length in characters. 1200 chars ≈ 300 tokens, safely under "
            "the bge-large-en-v1.5 512-token context limit."
        ),
    )
    rag_chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=500,
        description="Character overlap between consecutive chunks for cross-boundary context.",
    )
    rag_min_chunk_length: int = Field(
        default=50,
        ge=1,
        description="Chunks shorter than this are discarded after splitting.",
    )
    rag_embedding_batch_size: int = Field(
        default=32,
        ge=1,
        le=256,
        description=(
            "Number of text chunks embedded in a single sentence-transformers forward pass. "
            "Larger values are faster but require more RAM/VRAM."
        ),
    )
    rag_max_document_size_mb: float = Field(
        default=50.0,
        gt=0.0,
        description=(
            "Maximum file size in megabytes accepted by the document ingestion pipeline. "
            "Files larger than this are rejected before loading to prevent OOM errors."
        ),
    )

    # -------------------------------------------------------------------------
    # RAG — Hybrid retrieval + reranking
    # -------------------------------------------------------------------------
    retrieval_mode: str = Field(
        default="hybrid",
        description="'dense' (vector only), 'sparse' (BM25 only) or 'hybrid' (RRF fusion of both).",
    )
    retrieval_prefetch_k: int = Field(
        default=30, ge=1, le=200,
        description="Candidates fetched from each retriever before fusion / reranking.",
    )
    rerank_enabled: bool = Field(default=True, description="Rerank fused candidates with a cross-encoder.")
    reranker_model: str = Field(
        default="BAAI/bge-reranker-base",
        description="sentence-transformers CrossEncoder used for reranking.",
    )

    # -------------------------------------------------------------------------
    # Memory — persistent knowledge base across sessions
    # -------------------------------------------------------------------------
    memory_enabled: bool = Field(
        default=True,
        description="Store fetched sources + finished reports in Qdrant and search them before the web.",
    )
    memory_min_rerank_score: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description=(
            "A plan query counts as 'already known' when at least memory_min_hits "
            "memory chunks score above this (reranker sigmoid score)."
        ),
    )
    memory_min_hits: int = Field(default=3, ge=1, le=20)

    # -------------------------------------------------------------------------
    # Agents — behaviour toggles
    # -------------------------------------------------------------------------
    research_tool_calling: bool = Field(
        default=True,
        description=(
            "ResearchAgent gathers sources through a native tool-calling loop (the model "
            "decides when to call search_knowledge_base / web_search).  False = fixed pipeline."
        ),
    )
    research_max_tool_rounds: int = Field(default=4, ge=1, le=10)
    enable_factchecker: bool = Field(default=True, description="Run the FactChecker agent.")
    drop_disputed_findings: bool = Field(
        default=True,
        description="Exclude findings the FactChecker marked verified=False before writing.",
    )

    # -------------------------------------------------------------------------
    # Guardrails
    # -------------------------------------------------------------------------
    sanitize_web_content: bool = Field(
        default=True, description="Strip instruction-like text from fetched pages (prompt-injection defence)."
    )
    citation_check_enabled: bool = Field(default=True, description="Check every cited claim against its source.")
    citation_check_method: str = Field(default="llm", description="'llm' (judge model) or 'nli' (local NLI model).")
    nli_model: str = Field(default="cross-encoder/nli-deberta-v3-base")
    citation_guardrail_action: str = Field(
        default="flag",
        description="'flag' = report unsupported claims; 'remove' = also strip them from the report.",
    )

    # -------------------------------------------------------------------------
    # Context engineering
    # -------------------------------------------------------------------------
    context_compression: str = Field(
        default="extractive",
        description=(
            "How earlier-iteration findings are passed forward: 'off' (raw text), "
            "'extractive' (first sentence + source, no LLM call) or 'llm' (summary by model_compressor)."
        ),
    )
    prompt_versions: dict[str, str] = Field(
        default_factory=dict,
        description='Pin prompt versions, e.g. {"research/synthesizer": "v2"}. Unpinned = registry default.',
    )

    # -------------------------------------------------------------------------
    # Caching
    # -------------------------------------------------------------------------
    cache_enabled: bool = Field(default=True, description="Cache web searches and embeddings.")
    cache_search_ttl_seconds: int = Field(default=7 * 24 * 3600, ge=60)
    cache_embedding_ttl_seconds: int = Field(default=30 * 24 * 3600, ge=60)

    # -------------------------------------------------------------------------
    # Rate limiting
    # -------------------------------------------------------------------------
    rate_limit_per_minute: int = Field(
        default=10,
        ge=1,
        description="Maximum research-start requests per minute per IP address.",
    )

    # -------------------------------------------------------------------------
    # Validators
    # -------------------------------------------------------------------------
    @field_validator("environment")
    @classmethod
    def validate_environment(cls, value: str) -> str:
        """Ensure environment is one of the known values."""
        allowed = {"development", "staging", "production"}
        if value not in allowed:
            raise ValueError(f"environment must be one of {allowed}, got '{value}'")
        return value

    @field_validator("llm_provider")
    @classmethod
    def validate_llm_provider(cls, value: str) -> str:
        """Normalise provider name to lowercase and validate against known values."""
        lower = value.lower()
        allowed = set(SUPPORTED_PROVIDERS)
        if lower not in allowed:
            raise ValueError(
                f"llm_provider must be one of {allowed}, got '{value}'."
            )
        return lower

    @field_validator("research_llm_provider", "writer_llm_provider", "critic_llm_provider", "factchecker_llm_provider")
    @classmethod
    def validate_agent_llm_provider(cls, value: str) -> str:
        """Allow empty string (inherit global) or a valid provider name."""
        if not value:
            return value
        lower = value.lower()
        allowed = set(SUPPORTED_PROVIDERS)
        if lower not in allowed:
            raise ValueError(f"agent LLM provider must be one of {allowed} or empty, got {value!r}")
        return lower

    @field_validator("retrieval_mode")
    @classmethod
    def validate_retrieval_mode(cls, value: str) -> str:
        lower = value.lower()
        if lower not in {"dense", "sparse", "hybrid"}:
            raise ValueError(f"retrieval_mode must be dense|sparse|hybrid, got {value!r}")
        return lower

    @field_validator("citation_check_method")
    @classmethod
    def validate_citation_method(cls, value: str) -> str:
        lower = value.lower()
        if lower not in {"llm", "nli"}:
            raise ValueError(f"citation_check_method must be llm|nli, got {value!r}")
        return lower

    @field_validator("citation_guardrail_action")
    @classmethod
    def validate_guardrail_action(cls, value: str) -> str:
        lower = value.lower()
        if lower not in {"flag", "remove"}:
            raise ValueError(f"citation_guardrail_action must be flag|remove, got {value!r}")
        return lower

    @field_validator("context_compression")
    @classmethod
    def validate_compression(cls, value: str) -> str:
        lower = value.lower()
        if lower not in {"off", "extractive", "llm"}:
            raise ValueError(f"context_compression must be off|extractive|llm, got {value!r}")
        return lower

    @field_validator(
        "model_planner", "model_tool_agent", "model_synthesizer", "model_factchecker",
        "model_critic", "model_writer", "model_citation_judge", "model_compressor",
        "model_qa", "model_eval_judge",
    )
    @classmethod
    def validate_model_spec(cls, value: str) -> str:
        """Accept '', 'provider' or 'provider:model'."""
        if not value:
            return value
        provider = value.split(":", 1)[0].lower()
        if provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"model spec {value!r} must start with one of {SUPPORTED_PROVIDERS} (format provider:model)"
            )
        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalise log level to uppercase and validate."""
        upper = value.upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if upper not in allowed:
            raise ValueError(f"log_level must be one of {allowed}, got '{value}'")
        return upper

    # -------------------------------------------------------------------------
    # Computed helpers
    # -------------------------------------------------------------------------
    @property
    def is_development(self) -> bool:
        """Return True when running in the development environment."""
        return self.environment == "development"

    @property
    def is_production(self) -> bool:
        """Return True when running in the production environment."""
        return self.environment == "production"

    @property
    def docs_enabled(self) -> bool:
        """Swagger UI and ReDoc are only exposed outside production."""
        return not self.is_production


@lru_cache
def get_settings() -> Settings:
    """Return the cached application settings singleton.

    Uses ``@lru_cache`` so the environment is parsed and validated exactly once
    per process.  In tests, call ``get_settings.cache_clear()`` between cases
    that need different settings, or use ``app.dependency_overrides``.
    """
    return Settings()
