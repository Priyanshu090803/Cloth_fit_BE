"""
ClothFit Database Configuration
SQLAlchemy async engine setup for Neon Postgres.
"""

import ssl
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine, async_sessionmaker
from sqlalchemy.orm import DeclarativeBase
from typing import AsyncGenerator
from urllib.parse import urlparse

from app.config import get_settings


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy models."""
    pass


def get_async_database_url() -> str:
    """
    Convert Neon postgres URL to asyncpg-compatible format.
    Strips query parameters as they are handled via connect_args.
    """
    settings = get_settings()
    url = settings.database_url
    
    # Parse the URL
    parsed = urlparse(url)
    
    # Convert scheme to asyncpg
    scheme = "postgresql+asyncpg"
    
    # Rebuild URL without query parameters
    # asyncpg doesn't support sslmode, channel_binding, etc. in URL
    new_url = f"{scheme}://{parsed.username}:{parsed.password}@{parsed.hostname}"
    if parsed.port:
        new_url += f":{parsed.port}"
    new_url += parsed.path
    
    return new_url


# Create SSL context for Neon (requires SSL)
ssl_context = ssl.create_default_context()
ssl_context.check_hostname = False
ssl_context.verify_mode = ssl.CERT_NONE


engine = create_async_engine(
    get_async_database_url(),
    echo=False,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=10,
    connect_args={
        "ssl": ssl_context,
    },
)

AsyncSessionLocal = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autocommit=False,
    autoflush=False,
)


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    """Dependency that provides async database session."""
    async with AsyncSessionLocal() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db() -> None:
    """Initialize database tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
