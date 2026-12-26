from collections.abc import AsyncIterator

from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from tomato_shared.config import get_settings
from tomato_shared.models import Base

_engine: AsyncEngine | None = None
_session_factory: async_sessionmaker[AsyncSession] | None = None


def get_engine() -> AsyncEngine:
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_async_engine(
            settings.database_url,
            pool_size=20,
            max_overflow=30,
            pool_timeout=5.0,
            pool_pre_ping=True,
            connect_args={"timeout": 5.0, "command_timeout": 15.0},
            echo=False,
        )
    return _engine


def get_session_factory() -> async_sessionmaker[AsyncSession]:
    global _session_factory
    if _session_factory is None:
        _session_factory = async_sessionmaker(
            bind=get_engine(),
            class_=AsyncSession,
            expire_on_commit=False,
        )
    return _session_factory


async def get_db_session() -> AsyncIterator[AsyncSession]:
    factory = get_session_factory()
    async with factory() as session:
        yield session


async def init_db() -> None:
    """Create pgvector extension, all ORM tables, and vector HNSW index."""
    engine = get_engine()
    async with engine.begin() as conn:
        await conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS ix_semantic_cache_embedding_hnsw
                ON semantic_cache
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
                """
            )
        )
        # Idempotent schema upgrades for existing databases (A/B routing columns on traces)
        await conn.execute(
            text("ALTER TABLE traces ADD COLUMN IF NOT EXISTS ab_experiment_id VARCHAR(64)")
        )
        await conn.execute(
            text("ALTER TABLE traces ADD COLUMN IF NOT EXISTS ab_variant VARCHAR(32)")
        )
        await conn.execute(
            text(
                "CREATE INDEX IF NOT EXISTS ix_traces_ab_experiment_id "
                "ON traces (ab_experiment_id)"
            )
        )


async def close_db() -> None:
    global _engine, _session_factory
    if _engine is not None:
        await _engine.dispose()
        _engine = None
        _session_factory = None
