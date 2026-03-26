"""
Tryon Schemas - Pydantic models for try-on generation.
"""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field
from enum import Enum


class AspectRatio(str, Enum):
    """Supported aspect ratios."""
    SQUARE = "1:1"
    PORTRAIT_3_4 = "3:4"
    PORTRAIT_4_5 = "4:5"
    PORTRAIT_9_16 = "9:16"


class Resolution(str, Enum):
    """Supported resolutions."""
    RES_1K = "1K"
    RES_2K = "2K"
    RES_4K = "4K"


class JobStatus(str, Enum):
    """Job status enum."""
    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class TryonGenerateRequest(BaseModel):
    """Schema for try-on generation form data."""
    aspect_ratio: AspectRatio = Field(default=AspectRatio.PORTRAIT_3_4)
    resolution: Resolution = Field(default=Resolution.RES_1K)
    image_count: int = Field(default=1, ge=1, le=4)
    prompt: Optional[str] = Field(default=None, max_length=500)


class TryonJobResponse(BaseModel):
    """Schema for try-on job response."""
    id: int
    user_id: int
    model_url: str
    cloth_url: str
    result_urls: list[str]
    resolution: str
    aspect_ratio: str
    image_count: int
    status: JobStatus
    error_message: Optional[str] = None
    created_at: datetime
    
    model_config = {"from_attributes": True}


class TryonHistoryResponse(BaseModel):
    """Schema for try-on history response."""
    jobs: list[TryonJobResponse]
    total: int


class BatchResultItem(BaseModel):
    """Individual result within a batch generation."""
    index: int
    url: Optional[str] = None
    status: str = "pending"  # pending, completed, failed
    error: Optional[str] = None


class BatchTryonJobResponse(BaseModel):
    """Schema for batch try-on job response."""
    id: int
    user_id: int
    cloth_url: str
    model_urls: list[str]
    results: list[BatchResultItem]
    total_models: int
    completed_count: int
    failed_count: int
    resolution: str
    aspect_ratio: str
    status: JobStatus
    error_message: Optional[str] = None
    created_at: datetime

    model_config = {"from_attributes": True}
