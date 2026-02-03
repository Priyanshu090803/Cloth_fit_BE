"""
ClothFit Backend - Main FastAPI Application

AI-powered virtual try-on application with Cloudinary storage,
Neon Postgres database, and Nano Banana AI image generation.
"""

import logging
import time
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Callable
from collections import defaultdict

from fastapi import FastAPI, Request, Response, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import get_settings
from app.db import init_db
from app.services.cloudinary_service import init_cloudinary
from app.routes import auth, tryon, health


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


# Simple in-memory rate limiter
class RateLimiter:
    """Simple rate limiter using token bucket algorithm."""
    
    def __init__(self, requests_per_window: int, window_seconds: int):
        self.requests_per_window = requests_per_window
        self.window_seconds = window_seconds
        self.requests: dict[str, list[float]] = defaultdict(list)
    
    def is_allowed(self, client_id: str) -> bool:
        """Check if the client is allowed to make a request."""
        now = time.time()
        window_start = now - self.window_seconds
        
        # Clean old requests
        self.requests[client_id] = [
            req_time for req_time in self.requests[client_id]
            if req_time > window_start
        ]
        
        # Check if under limit
        if len(self.requests[client_id]) < self.requests_per_window:
            self.requests[client_id].append(now)
            return True
        
        return False


# Rate limiter instance
rate_limiter: RateLimiter | None = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan handler for startup and shutdown."""
    global rate_limiter
    
    # Startup
    logger.info("Starting ClothFit Backend...")
    
    # Validate settings
    settings = get_settings()
    logger.info("Configuration validated successfully")
    
    # Initialize Cloudinary
    init_cloudinary()
    
    # Initialize database
    await init_db()
    logger.info("Database initialized")
    
    # Initialize rate limiter
    rate_limiter = RateLimiter(
        requests_per_window=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    logger.info("Rate limiter initialized")
    
    logger.info("ClothFit Backend started successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down ClothFit Backend...")


# Create FastAPI application
app = FastAPI(
    title="ClothFit API",
    description="AI-powered virtual try-on image generation service",
    version="1.0.0",
    lifespan=lifespan,
)


# Configure CORS - must be added before other middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:3001",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,  # Cache preflight for 10 minutes
)


@app.middleware("http")
async def rate_limit_middleware(request: Request, call_next: Callable) -> Response:
    """Apply rate limiting to API requests."""
    # Skip rate limiting for health checks
    if request.url.path == "/health":
        return await call_next(request)
    
    # Get client identifier
    client_ip = request.client.host if request.client else "unknown"
    
    # Check rate limit
    if rate_limiter and not rate_limiter.is_allowed(client_ip):
        logger.warning(f"Rate limit exceeded for client: {client_ip}")
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"error": "Rate limit exceeded", "code": "RATE_LIMIT_EXCEEDED"},
        )
    
    return await call_next(request)


@app.middleware("http")
async def logging_middleware(request: Request, call_next: Callable) -> Response:
    """Log all requests with timing."""
    start_time = time.time()
    
    response = await call_next(request)
    
    duration = time.time() - start_time
    logger.info(
        f"{request.method} {request.url.path} - "
        f"Status: {response.status_code} - "
        f"Duration: {duration:.3f}s"
    )
    
    return response


# Exception handlers
@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    """Handle HTTP exceptions with structured error format."""
    detail = exc.detail
    
    # Ensure structured format
    if isinstance(detail, str):
        detail = {"error": detail, "code": "ERROR"}
    elif isinstance(detail, dict) and "error" not in detail:
        detail = {"error": str(detail), "code": "ERROR"}
    
    return JSONResponse(
        status_code=exc.status_code,
        content=detail,
    )


@app.exception_handler(Exception)
async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Handle unexpected exceptions without exposing internals."""
    logger.error(f"Unexpected error: {exc}", exc_info=True)
    
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error", "code": "INTERNAL_ERROR"},
    )


# Include routers
app.include_router(health.router)
app.include_router(auth.router)
app.include_router(tryon.router)


# Root endpoint
@app.get("/")
async def root() -> dict:
    """Root endpoint with API information."""
    return {
        "name": "ClothFit API",
        "version": "1.0.0",
        "description": "AI-powered virtual try-on image generation",
    }
