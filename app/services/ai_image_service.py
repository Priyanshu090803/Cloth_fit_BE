"""
Nano Banana AI Image Generation Service.

Handles interaction with the Nano Banana API for virtual try-on generation.
Includes robust error handling, polling with timeouts, and strict type checking.
"""

import asyncio
import logging
import time
from typing import List, Optional, Dict, Any, Union
import httpx

from app.config import get_settings

logger = logging.getLogger(__name__)

# Constants
API_BASE_URL = "https://api.nanobananaapi.ai/api/v1/nanobanana"
GENERATE_ENDPOINT = f"{API_BASE_URL}/generate"
STATUS_ENDPOINT = f"{API_BASE_URL}/record-info"

DEFAULT_MODEL = "nano-banana-pro"
# NOTE: The API uses a non-standard spelling for the type enum
IMAGE_TO_IMAGE_TYPE = "IMAGETOIAMGE"

# Timeouts (seconds)
REQUEST_TIMEOUT = 30.0
GENERATION_TIMEOUT = 180.0
POLL_INTERVAL = 3.0


class NanoBananaError(Exception):
    """Base exception for Nano Banana service errors."""
    def __init__(self, message: str, code: str = "AI_ERROR"):
        self.message = message
        self.code = code
        super().__init__(message)


# Backward compatibility alias
GeminiError = NanoBananaError


async def generate_tryon_images(
    model_image_bytes: bytes,
    cloth_image_bytes: bytes,
    resolution: str = "1K",
    aspect_ratio: str = "3:4",
    image_count: int = 1,
    user_prompt: Optional[str] = None,
    model_type: str = "pro",
) -> List[bytes]:
    """
    Generate try-on images using Nano Banana API.
    
    Orchestrates the full flow:
    1. Upload images to Cloudinary (to get URLs).
    2. Call Generate API.
    3. Poll for completion.
    4. Download resulting images.
    """
    settings = get_settings()
    api_key = settings.nano_banana_api_key
    
    if not api_key:
        raise NanoBananaError("Nano Banana API key not configured", "MISSING_API_KEY")

    start_time = time.time()
    
    try:
        # 1. Upload images to Cloudinary
        # We handle this import locally to keep module dependencies clean if service unused
        import cloudinary.uploader
        
        logger.info("Uploading input images to Cloudinary...")
        model_url = _upload_to_cloudinary(model_image_bytes, "model")
        cloth_url = _upload_to_cloudinary(cloth_image_bytes, "cloth")
        
        # 2. Prepare Payload
        prompt = _build_prompt(user_prompt)
        model_name = "nano-banana" if model_type in ["flash", "nano-banana"] else DEFAULT_MODEL
        
        payload = {
            "prompt": prompt,
            "type": IMAGE_TO_IMAGE_TYPE,
            "model": model_name,
            "numImages": 1,
            "imageUrls": [model_url, cloth_url],
            # "aspect_ratio": aspect_ratio, # API docs vary on this, omitting if not strict requirement
        }
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }

        # 3. Call Generate API
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT) as client:
            logger.info(f"Submitting task to {GENERATE_ENDPOINT}")
            logger.info(f"Using Model: {model_name} (Requested type: {model_type})")
            logger.debug(f"Full Payload: {payload}")
            
            response = await client.post(GENERATE_ENDPOINT, json=payload, headers=headers)
            
            if response.status_code == 401:
                raise NanoBananaError("Invalid API Key", "AUTH_FAILED")
            
            if response.status_code != 200:
                logger.error(f"Generation request failed: {response.text}")
                raise NanoBananaError(f"API Request Failed: {response.status_code}", "API_ERROR")
            
            result = response.json()
            code = result.get("code")
            msg = result.get("msg")
            data = result.get("data")
            
            # API uses 200 or 0 for success
            if code not in [200, 0, None]:
                raise NanoBananaError(f"API Error ({code}): {msg}", "API_ERROR")
            
            # Extract Task ID
            task_id = _extract_task_id(data) or _extract_task_id(result)
            
            if not task_id:
                # Fallback: check if images are returned immediately
                images = await _extract_images(client, data) or await _extract_images(client, result)
                if images:
                    logger.info(f"Images returned immediately. Count: {len(images)}")
                    return images[:image_count]
                
                logger.error(f"No task ID or images in response: {result}")
                raise NanoBananaError("Failed to start generation task", "TASK_CREATION_FAILED")
            
            logger.info(f"Task started. ID: {task_id}")
            
            # 4. Poll for Completion
            return await _poll_task(client, task_id, headers, start_time)

    except NanoBananaError:
        raise
    except Exception as e:
        logger.exception("Unexpected error in generate_tryon_images")
        raise NanoBananaError(f"System Error: {str(e)}", "INTERNAL_ERROR")


async def _poll_task(
    client: httpx.AsyncClient, 
    task_id: str, 
    headers: Dict[str, str], 
    start_time: float
) -> List[bytes]:
    """Poll the status endpoint until success, failure, or timeout."""
    
    url = f"{STATUS_ENDPOINT}?taskId={task_id}"
    
    while (time.time() - start_time) < GENERATION_TIMEOUT:
        await asyncio.sleep(POLL_INTERVAL)
        
        try:
            response = await client.get(url, headers=headers)
            
            if response.status_code != 200:
                logger.warning(f"Poll request failed: {response.status_code}")
                continue
                
            json_body = response.json()
            data = json_body.get("data", {})
            
            # Handle case where data might be null/None
            if not isinstance(data, dict):
                data = {}

            # Status Logic based on logs:
            # successFlag: 0 (Generating), 1 (Success)
            # Result is in: data['response']['resultImageUrl']
            
            success_flag = data.get("successFlag")
            
            # Additional check for error message
            error_message = data.get("errorMessage")
            if error_message:
                raise NanoBananaError(f"Task failed: {error_message}", "GENERATION_FAILED")

            if success_flag == 1:
                logger.info(f"Task {task_id} successful!")
                
                # Extract image URL from nested response object
                resp_data = data.get("response", {})
                if resp_data and isinstance(resp_data, dict):
                    image_urls = resp_data.get("resultImageUrl")
                else:
                    # Fallback to direct key if schema changes
                    image_urls = data.get("resultImageUrl")
                
                if not image_urls:
                     raise NanoBananaError("Task succeeded but no images found", "EMPTY_RESULT")
                
                # Download images
                return await _download_images(client, image_urls)
                
            elif success_flag == 0:
                # Still generating
                continue
                
            elif success_flag is not None:
                # Unknown flag value (e.g. 2 for failure?)
                if data.get("errorCode"):
                     raise NanoBananaError(f"Task failed (code {data.get('errorCode')}): {data.get('errorMessage')}", "GENERATION_FAILED")
                
                # If we have a successFlag that is not 0 or 1, and no specific error, assume failure
                raise NanoBananaError(f"Task failed with unknown flag: {success_flag}", "GENERATION_FAILED")
            
            else:
                # Fallback: successFlag is missing entirely
                logger.debug(f"Missing successFlag. Full body: {json_body}")
                # Try to see if we have results anyway
                if data.get("resultImageUrl"):
                     return await _download_images(client, data.get("resultImageUrl"))
                
                # If neither successFlag nor results, continue polling (maybe partial update)
                continue
                
        except httpx.RequestError as e:
            logger.warning(f"Network error during polling: {e}")
            continue
            
    raise NanoBananaError("Generation timed out", "TIMEOUT")


async def _download_images(client: httpx.AsyncClient, urls: Union[List[str], str]) -> List[bytes]:
    """Download images from a list of URLs."""
    if isinstance(urls, str):
        urls = [urls]
        
    images = []
    for url in urls:
        if not url: 
            continue
        try:
            resp = await client.get(url)
            if resp.status_code == 200:
                images.append(resp.content)
            else:
                logger.warning(f"Failed to download image {url}: {resp.status_code}")
        except Exception as e:
            logger.warning(f"Error downloading {url}: {e}")
            
    if not images:
        raise NanoBananaError("Failed to download generated images", "DOWNLOAD_FAILED")
        
    return images


def _upload_to_cloudinary(image_bytes: bytes, tag: str) -> str:
    """Helper to upload bytes to Cloudinary and return URL."""
    import cloudinary.uploader
    result = cloudinary.uploader.upload(
        image_bytes,
        folder="nano_temp",
        resource_type="image"
    )
    return result.get("secure_url", "")


def _build_prompt(user_prompt: Optional[str]) -> str:
    prompt = (
        "Create a photorealistic virtual try-on image. "
        "The first image is a human model and the second image is a clothing item. "
        "Dress the model in the provided clothing with accurate fit and proportions. "
        "Adapt naturally to the model’s body shape (slim, muscular, or regular) without distortion. "
        "Preserve the exact garment color, logo, texture, and design details. "
        "Ensure realistic fabric behavior including natural folds, creases, shadows, and lighting. "
        "Maintain original face, pose, and background. "
        "Output a clean studio-quality image with no extra objects or text."
    )
    if user_prompt:
        prompt += f" {user_prompt}"
    return prompt


def _extract_task_id(data: Any) -> Optional[str]:
    """Extremely defensive task ID extraction."""
    if isinstance(data, dict):
        return data.get("taskId") or data.get("task_id") or data.get("id")
    if isinstance(data, str) and len(data) > 10:
        return data
    return None


async def _extract_images(client: httpx.AsyncClient, data: Any) -> List[bytes]:
    """Try to extract images from a response payload directly."""
    if not isinstance(data, dict):
        return []
    
    # Try common keys
    for key in ["images", "imageUrls", "resultImageUrl"]:
        val = data.get(key)
        if val:
            if isinstance(val, list) and isinstance(val[0], str) and val[0].startswith("http"):
                 return await _download_images(client, val)
            # Add base64 handling if needed...
    return []


# Debug/Test Function
async def test_nano_banana_credentials() -> Dict[str, Any]:
    """Check connectivity to Nano Banana API."""
    settings = get_settings()
    api_key = settings.nano_banana_api_key
    
    if not api_key:
        return {"status": "error", "message": "API key missing"}
        
    # We can try to hit the record-info endpoint with a dummy ID to check auth
    url = f"{STATUS_ENDPOINT}?taskId=dummy"
    headers = {"Authorization": f"Bearer {api_key}"}
    
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            resp = await client.get(url, headers=headers)
            # 401 means auth failed. 200 (even with "not found" body) means auth worked.
            if resp.status_code == 401:
                return {"status": "error", "message": "Invalid API Key"}
            elif resp.status_code == 200:
                return {"status": "connected", "provider": "Nano Banana"}
            else:
                 return {"status": "warning", "message": f"Unexpected status {resp.status_code}"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

# Alias for route compatibility
test_gemini_credentials = test_nano_banana_credentials
