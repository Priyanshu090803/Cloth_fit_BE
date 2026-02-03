"""
Image Validation Utilities - Validate uploaded images.
"""

import io
import logging
from typing import Tuple
from PIL import Image
from fastapi import UploadFile, HTTPException, status


logger = logging.getLogger(__name__)

# Allowed MIME types
ALLOWED_MIME_TYPES = {
    "image/jpeg",
    "image/jpg", 
    "image/png",
    "image/webp",
}

# Allowed file extensions
ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

# Maximum file size in bytes (15MB)
MAX_FILE_SIZE = 15 * 1024 * 1024

# Minimum image dimension
MIN_DIMENSION = 256


class ImageValidationError(Exception):
    """Custom exception for image validation errors."""
    
    def __init__(self, message: str, code: str):
        self.message = message
        self.code = code
        super().__init__(message)


async def validate_image(file: UploadFile) -> Tuple[bytes, str]:
    """
    Validate an uploaded image file.
    
    Args:
        file: The uploaded file to validate
        
    Returns:
        Tuple of (file_bytes, content_type)
        
    Raises:
        HTTPException: If validation fails
    """
    # Check content type
    content_type = file.content_type or ""
    if content_type.lower() not in ALLOWED_MIME_TYPES:
        logger.warning(f"Invalid MIME type: {content_type}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid image type. Allowed: jpg, jpeg, png, webp", "code": "INVALID_IMAGE_TYPE"},
        )
    
    # Check file extension
    filename = file.filename or ""
    extension = "." + filename.split(".")[-1].lower() if "." in filename else ""
    if extension not in ALLOWED_EXTENSIONS:
        logger.warning(f"Invalid file extension: {extension}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid file extension. Allowed: jpg, jpeg, png, webp", "code": "INVALID_EXTENSION"},
        )
    
    # Read file content
    try:
        content = await file.read()
    except Exception as e:
        logger.error(f"Error reading file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Failed to read uploaded file", "code": "FILE_READ_ERROR"},
        )
    
    # Check file size
    if len(content) > MAX_FILE_SIZE:
        logger.warning(f"File too large: {len(content)} bytes")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"File too large. Maximum size: 15MB", "code": "FILE_TOO_LARGE"},
        )
    
    # Validate with Pillow
    try:
        image = Image.open(io.BytesIO(content))
        image.verify()  # Verify it's a valid image
        
        # Reopen to get dimensions (verify() closes the file)
        image = Image.open(io.BytesIO(content))
        width, height = image.size
        
        if width < MIN_DIMENSION or height < MIN_DIMENSION:
            logger.warning(f"Image too small: {width}x{height}")
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail={"error": f"Image too small. Minimum dimension: {MIN_DIMENSION}px", "code": "IMAGE_TOO_SMALL"},
            )
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Invalid image file: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Invalid or corrupted image file", "code": "INVALID_IMAGE"},
        )
    
    # Reset file position
    await file.seek(0)
    
    return content, content_type


def get_image_dimensions(image_bytes: bytes) -> Tuple[int, int]:
    """Get the dimensions of an image from bytes."""
    image = Image.open(io.BytesIO(image_bytes))
    return image.size
