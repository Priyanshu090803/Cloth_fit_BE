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
        # Stage 1 prompt: prioritize accurate fit/drape on body.
        prompt = _build_prompt(user_prompt, stage="fit")
        model_name = "nano-banana" if model_type in ["flash", "nano-banana"] else DEFAULT_MODEL
        
        payload = {
            "prompt": prompt,
            "type": IMAGE_TO_IMAGE_TYPE,
            "model": model_name,
            "numImages": 1,
            # IMPORTANT: Provide URLs in a consistent order and describe that order in the prompt.
            # We want: image 1 = garment reference, image 2 = body reference for fit/drape.
            "imageUrls": [cloth_url, model_url],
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
            fitted_images = await _poll_task(client, task_id, headers, start_time)

            # Stage 2: extract garment-only while preserving fitted drape.
            extracted: list[bytes] = []
            for img in fitted_images[:image_count]:
                extracted.append(
                    await _extract_garment_only_from_fitted(
                        client=client,
                        fitted_image_bytes=img,
                        model_type=model_type,
                        user_prompt=user_prompt,
                        headers=headers,
                    )
                )
            return extracted

    except NanoBananaError:
        raise
    except Exception as e:
        logger.exception("Unexpected error in generate_tryon_images")
        raise NanoBananaError(f"System Error: {str(e)}", "INTERNAL_ERROR")


async def generate_batch_tryon_images(
    cloth_image_bytes: bytes,
    model_images: list[bytes],
    resolution: str = "1K",
    aspect_ratio: str = "3:4",
    user_prompt: Optional[str] = None,
    model_type: str = "pro",
    max_concurrent: int = 3,
    max_retries: int = 2,
) -> list[dict]:
    """
    Generate garment images for multiple body models with a single garment.

    Processes each body through the 2-stage pipeline (fit → extract) concurrently,
    limited by a semaphore to prevent API rate-limit errors.
    Failed models are automatically retried up to max_retries times.
    
    NOTE: Retries cost extra credits only if the original call went through to 
    Nano Banana. If it failed due to a network or timeout error before reaching 
    the API, no credit is consumed for that failed attempt.

    Returns a list of dicts: [{"index": int, "image_bytes": bytes|None, "error": str|None}]
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def _process_single(index: int, model_bytes: bytes) -> dict:
        last_error = None
        for attempt in range(1, max_retries + 2):  # +2 because range is exclusive and we count from 1
            async with semaphore:
                try:
                    attempt_label = f"(attempt {attempt})" if attempt > 1 else ""
                    logger.info(f"[Batch] Processing body {index + 1}/{len(model_images)} {attempt_label}")
                    images = await generate_tryon_images(
                        model_image_bytes=model_bytes,
                        cloth_image_bytes=cloth_image_bytes,
                        resolution=resolution,
                        aspect_ratio=aspect_ratio,
                        image_count=1,
                        user_prompt=user_prompt,
                        model_type=model_type,
                    )
                    logger.info(f"[Batch] Body {index + 1}/{len(model_images)} completed successfully {attempt_label}")
                    return {"index": index, "image_bytes": images[0], "error": None}
                except Exception as e:
                    last_error = str(e)
                    logger.warning(f"[Batch] Body {index + 1}/{len(model_images)} failed {attempt_label}: {e}")
                    if attempt <= max_retries:
                        logger.info(f"[Batch] Retrying body {index + 1} in 5 seconds...")
                        await asyncio.sleep(5)

        logger.error(f"[Batch] Body {index + 1}/{len(model_images)} failed after {max_retries + 1} attempts: {last_error}")
        return {"index": index, "image_bytes": None, "error": last_error}

    tasks = [
        _process_single(i, model_bytes)
        for i, model_bytes in enumerate(model_images)
    ]

    results = await asyncio.gather(*tasks)
    # Sort by index to maintain order
    results = sorted(results, key=lambda r: r["index"])

    success_count = sum(1 for r in results if r["image_bytes"] is not None)
    logger.info(f"[Batch] Completed: {success_count}/{len(model_images)} succeeded")

    return results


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


async def _extract_garment_only_from_fitted(
    client: httpx.AsyncClient,
    fitted_image_bytes: bytes,
    model_type: str,
    user_prompt: Optional[str],
    headers: Dict[str, str],
) -> bytes:
    """
    Second pass: given a fitted try-on image, output ONLY the garment, preserving
    the same wrinkles/drape/silhouette.
    """
    fitted_url = _upload_to_cloudinary(fitted_image_bytes, "fitted")
    prompt = _build_prompt(user_prompt, stage="extract")
    model_name = "nano-banana" if model_type in ["flash", "nano-banana"] else DEFAULT_MODEL

    payload = {
        "prompt": prompt,
        "type": IMAGE_TO_IMAGE_TYPE,
        "model": model_name,
        "numImages": 1,
        "imageUrls": [fitted_url],
    }

    start_time = time.time()
    response = await client.post(GENERATE_ENDPOINT, json=payload, headers=headers)
    if response.status_code != 200:
        logger.error(f"Extraction request failed: {response.text}")
        raise NanoBananaError(f"API Request Failed: {response.status_code}", "API_ERROR")

    result = response.json()
    code = result.get("code")
    msg = result.get("msg")
    data = result.get("data")
    if code not in [200, 0, None]:
        raise NanoBananaError(f"API Error ({code}): {msg}", "API_ERROR")

    task_id = _extract_task_id(data) or _extract_task_id(result)
    if not task_id:
        images = await _extract_images(client, data) or await _extract_images(client, result)
        if images:
            return images[0]
        raise NanoBananaError("Failed to start extraction task", "TASK_CREATION_FAILED")

    images = await _poll_task(client, task_id, headers, start_time)
    return images[0]


def _build_prompt(user_prompt: Optional[str], stage: str) -> str:
    if stage == "fit":
        prompt = (
            "INPUTS (VERY IMPORTANT): Image 1 is the GARMENT reference. Image 2 is the BODY reference. "
            "TASK: Generate a photorealistic try-on by dressing the body (Image 2) with the garment (Image 1). "
            "STRICT RULES: "
            "1) Fit/drape must match that specific body: correct sizing, tension, folds, wrinkles, and natural drape. "
            "2) The garment must be EXACTLY as shown in Image 1 — same design, same color, same fabric texture, same seams, same neckline shape, same sleeve length. "
            "3) Do NOT modify the garment in any way: no extra patches, no elbow patches, no undershirt layers, no added trim, no color changes, no pattern changes. "
            "4) Do NOT add any extra clothing items. If Image 1 is a t-shirt, show ONLY the t-shirt on the body — no pants, no shorts, no accessories. "
            "5) The garment should be a SINGLE LAYER — do not create layered looks, do not show any fabric underneath. "
            "6) No text, no watermark, no logos that weren't in the original garment."
        )
        prompt += (
            " --no text --no watermark --no logo-change --no pattern-change --no extra-clothing "
            "--no pants --no shorts --no added-garments --no patches --no elbow-patches "
            "--no undershirt --no layering --no color-change --no design-modification"
        )
    else:
        # stage == "extract"
        prompt = (
            "INPUTS: Image 1 is a fitted try-on image showing a single garment on a body. "
            "TASK: Extract ONLY the garment from Image 1. Output the garment EXACTLY as it appears — "
            "preserve the exact wrinkles, folds, drape, silhouette, color, and fabric texture. "
            "CRITICAL RULES: "
            "1) Completely remove the human body — the result should look like an invisible/ghost mannequin photo. "
            "2) Do NOT add anything new to the garment: no patches, no elbow patches, no extra layers, no undershirt, no trim, no new design elements. "
            "3) Do NOT change the garment's color, pattern, or design in any way. "
            "4) The garment must remain a SINGLE LAYER — do not show any fabric underneath it. "
            "5) Where the body was removed, the background should show through cleanly — do NOT fill gaps with fabric or patches. "
            "6) Remove ALL bottom-wear (pants, shorts, trousers) — they are not part of the garment. "
            "7) No human pixels at all: no head, face, hair, skin, arms, hands, legs, feet, neck, torso. "
            "8) No mannequin, no dummy, no hanger, no stand, no text, no watermark."
        )
        prompt += (
            " --no human --no person --no face --no head --no hair --no skin --no arms --no hands "
            "--no legs --no feet --no neck --no torso --no body --no silhouette "
            "--no mannequin --no dummy --no hanger --no stand --no text --no watermark "
            "--no pants --no shorts --no trousers --no skirt --no bottom-wear "
            "--no patches --no elbow-patches --no undershirt --no layering --no added-details "
            "--no color-change --no design-modification --no extra-fabric"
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
