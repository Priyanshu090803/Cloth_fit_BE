"""
ClothFit Backend Configuration
Loads environment variables with validation using Pydantic settings.
"""

from functools import lru_cache
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# Get the Backend directory (parent of app/)
BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    # Database
    database_url: str = Field(..., description="Neon Postgres connection URL")
    
    # JWT Authentication
    jwt_secret_key: str = Field(..., description="Secret key for JWT signing")
    jwt_algorithm: str = Field(default="HS256", description="JWT algorithm")
    access_token_expire_minutes: int = Field(default=30, description="Access token expiration in minutes")
    refresh_token_expire_days: int = Field(default=15, description="Refresh token expiration in days")
    
    # Cookie settings for refresh token
    cookie_secure: bool = Field(default=False, description="Use secure cookies (HTTPS only)")
    cookie_domain: str = Field(default="", description="Cookie domain (empty for current domain)")
    
    # Cloudinary
    cloudinary_cloud_name: str = Field(..., description="Cloudinary cloud name")
    cloudinary_api_key: str = Field(..., description="Cloudinary API key")
    cloudinary_api_secret: str = Field(..., description="Cloudinary API secret")
    
    # Nano Banana AI Image Generation
    nano_banana_api_key: str = Field(..., description="Nano Banana API key")
    
    # Rate Limiting
    rate_limit_requests: int = Field(default=100, description="Max requests per window")
    rate_limit_window_seconds: int = Field(default=60, description="Rate limit window in seconds")
    
    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()

