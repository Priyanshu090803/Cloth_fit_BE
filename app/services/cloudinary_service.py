"""
Cloudinary Storage Service - Upload and manage images in Cloudinary.
"""

import logging
from typing import Optional
import cloudinary
import cloudinary.uploader
from cloudinary.utils import cloudinary_url

from app.config import get_settings


logger = logging.getLogger(__name__)


def init_cloudinary() -> None:
    """Initialize Cloudinary configuration."""
    settings = get_settings()
    cloudinary.config(
        cloud_name=settings.cloudinary_cloud_name,
        api_key=settings.cloudinary_api_key,
        api_secret=settings.cloudinary_api_secret,
        secure=True,
    )
    logger.info("Cloudinary initialized successfully")


async def upload_image(
    image_bytes: bytes,
    user_id: int,
    job_id: int,
    image_type: str,
    index: Optional[int] = None,
) -> str:
    """
    Upload an image to Cloudinary.
    
    Args:
        image_bytes: The image data as bytes
        user_id: The user ID
        job_id: The job ID
        image_type: Type of image ('model', 'cloth', or 'result')
        index: Optional index for multiple result images
        
    Returns:
        The secure URL of the uploaded image
    """
    # Build folder path: tryon/{user_id}/{job_id}/model|cloth|results
    if image_type == "result" and index is not None:
        folder = f"tryon/{user_id}/{job_id}/results"
        public_id = f"result_{index}"
    else:
        folder = f"tryon/{user_id}/{job_id}/{image_type}"
        public_id = image_type
    
    try:
        result = cloudinary.uploader.upload(
            image_bytes,
            folder=folder,
            public_id=public_id,
            resource_type="image",
            overwrite=True,
            transformation=[
                {"quality": "auto:best"},
                {"fetch_format": "auto"},
            ],
        )
        
        secure_url = result.get("secure_url", "")
        logger.info(f"Uploaded image to Cloudinary: {folder}/{public_id}")
        return secure_url
        
    except Exception as e:
        logger.error(f"Cloudinary upload error: {e}")
        raise RuntimeError(f"Failed to upload image to Cloudinary: {str(e)}")


async def upload_image_from_url(
    image_url: str,
    user_id: int,
    job_id: int,
    image_type: str,
    index: Optional[int] = None,
) -> str:
    """
    Upload an image to Cloudinary from a URL.
    
    Args:
        image_url: The URL of the image to upload
        user_id: The user ID
        job_id: The job ID
        image_type: Type of image ('model', 'cloth', or 'result')
        index: Optional index for multiple result images
        
    Returns:
        The secure URL of the uploaded image
    """
    if image_type == "result" and index is not None:
        folder = f"tryon/{user_id}/{job_id}/results"
        public_id = f"result_{index}"
    else:
        folder = f"tryon/{user_id}/{job_id}/{image_type}"
        public_id = image_type
    
    try:
        result = cloudinary.uploader.upload(
            image_url,
            folder=folder,
            public_id=public_id,
            resource_type="image",
            overwrite=True,
            transformation=[
                {"quality": "auto:best"},
                {"fetch_format": "auto"},
            ],
        )
        
        secure_url = result.get("secure_url", "")
        logger.info(f"Uploaded image from URL to Cloudinary: {folder}/{public_id}")
        return secure_url
        
    except Exception as e:
        logger.error(f"Cloudinary upload from URL error: {e}")
        raise RuntimeError(f"Failed to upload image to Cloudinary: {str(e)}")


def get_optimized_url(public_id: str, width: Optional[int] = None, height: Optional[int] = None) -> str:
    """
    Get an optimized Cloudinary URL with transformations.
    
    Args:
        public_id: The Cloudinary public ID
        width: Optional width for resizing
        height: Optional height for resizing
        
    Returns:
        The optimized secure URL
    """
    transformations = [
        {"quality": "auto"},
        {"fetch_format": "auto"},
    ]
    
    if width and height:
        transformations.insert(0, {"width": width, "height": height, "crop": "fill"})
    
    url, _ = cloudinary_url(public_id, transformation=transformations, secure=True)
    return url
