"""
Health Routes - Service health check endpoints.
"""

from fastapi import APIRouter


router = APIRouter(tags=["Health"])


@router.get("/health")
async def health_check() -> dict:
    """
    Health check endpoint.
    
    Returns the service status.
    """
    return {"status": "healthy"}
