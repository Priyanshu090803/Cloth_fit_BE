"""
TryonJob Model - SQLAlchemy model for tryon_jobs table.
"""

import enum
from datetime import datetime
from sqlalchemy import String, DateTime, Integer, ForeignKey, Enum
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship
from typing import TYPE_CHECKING, Optional

from app.db import Base

if TYPE_CHECKING:
    from app.models.user import User


class JobStatus(str, enum.Enum):
    """Status enum for try-on jobs."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TryonJob(Base):
    """Try-on job table for storing generation requests."""
    
    __tablename__ = "tryon_jobs"
    
    id: Mapped[int] = mapped_column(primary_key=True, autoincrement=True)
    user_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True
    )
    model_url: Mapped[str] = mapped_column(String(512), nullable=False)
    cloth_url: Mapped[str] = mapped_column(String(512), nullable=False)
    result_urls: Mapped[Optional[list]] = mapped_column(JSONB, nullable=True, default=list)
    resolution: Mapped[str] = mapped_column(String(10), nullable=False)
    aspect_ratio: Mapped[str] = mapped_column(String(10), nullable=False)
    image_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus),
        nullable=False,
        default=JobStatus.PENDING
    )
    error_message: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=datetime.utcnow,
        nullable=False
    )
    
    # Relationships
    user: Mapped["User"] = relationship("User", back_populates="jobs")
    
    def __repr__(self) -> str:
        return f"<TryonJob(id={self.id}, status={self.status})>"
