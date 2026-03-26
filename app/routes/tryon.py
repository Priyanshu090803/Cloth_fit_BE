"""
Tryon Routes - Image generation and history endpoints.
"""

import logging
from typing import Optional, List
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status, BackgroundTasks
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, desc

from app.db import get_db
from app.models.user import User
from app.models.job import TryonJob, JobStatus
from app.schemas.tryon import (
    AspectRatio,
    Resolution,
    TryonJobResponse,
    TryonHistoryResponse,
    BatchTryonJobResponse,
    BatchResultItem,
)
from app.utils.security import get_current_user
from app.utils.image_validation import validate_image
from app.services.cloudinary_service import upload_image, upload_image_from_url
from app.services.ai_image_service import (
    generate_tryon_images,
    generate_batch_tryon_images,
    test_gemini_credentials,
    GeminiError,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tryon", tags=["Try-On Generation"])


async def process_generation(
    job_id: int,
    user_id: int,
    model_bytes: bytes,
    cloth_bytes: bytes,
    resolution: str,
    aspect_ratio: str,
    image_count: int,
    model_type: str,
    prompt: Optional[str],
    db_url: str,
) -> None:
    """
    Background task to process image generation.
    
    This runs asynchronously to avoid blocking the request.
    """
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
    from app.db import get_async_database_url
    
    engine = create_async_engine(get_async_database_url())
    async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    
    async with async_session() as db:
        try:
            # Get the job
            result = await db.execute(select(TryonJob).where(TryonJob.id == job_id))
            job = result.scalar_one_or_none()
            
            if not job:
                logger.error(f"Job {job_id} not found for processing")
                return
            
            # Update status to processing
            job.status = JobStatus.PROCESSING
            await db.commit()
            
            # Generate images
            generated_images = await generate_tryon_images(
                model_image_bytes=model_bytes,
                cloth_image_bytes=cloth_bytes,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                image_count=image_count,
                user_prompt=prompt,
                model_type=model_type,
            )
            
            # Upload generated images to Cloudinary
            
            result_urls: list[str] = []
            for i, img_bytes in enumerate(generated_images):
                url = await upload_image(img_bytes, user_id, job_id, "result", index=i)
                result_urls.append(url)
            
            # Update job with results
            job.result_urls = result_urls
            job.status = JobStatus.COMPLETED
            await db.commit()
            
            logger.info(f"Job {job_id} completed with {len(result_urls)} images")
            
        except GeminiError as e:
            logger.error(f"Job {job_id} failed: {e.message}")
            job.status = JobStatus.FAILED
            job.error_message = e.message
            await db.commit()
            
        except Exception as e:
            logger.error(f"Job {job_id} failed with unexpected error: {e}")
            job.status = JobStatus.FAILED
            job.error_message = "Image generation failed"
            await db.commit()
        
        finally:
            await engine.dispose()


@router.post("/generate", response_model=TryonJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def generate_tryon(
    background_tasks: BackgroundTasks,
    model_photo: UploadFile = File(..., description="Model photo to use"),
    cloth_photo: UploadFile = File(..., description="Clothing photo to apply"),
    aspect_ratio: str = Form(default="3:4", description="Output aspect ratio"),
    resolution: str = Form(default="1K", description="Output resolution"),
    image_count: int = Form(default=1, ge=1, le=4, description="Number of images"),
    model_type: str = Form(default="nano-banana-pro", description="Model type (pro or nano-banana)"),
    prompt: Optional[str] = Form(default=None, description="Optional custom prompt"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TryonJobResponse:
    """
    Generate virtual try-on images.
    
    Uploads model and clothing photos, then generates try-on images
    using the Gemini AI service.
    """
    # Validate aspect ratio
    try:
        AspectRatio(aspect_ratio)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid aspect ratio: {aspect_ratio}", "code": "INVALID_ASPECT_RATIO"},
        )
    
    # Validate resolution
    try:
        Resolution(resolution)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid resolution: {resolution}", "code": "INVALID_RESOLUTION"},
        )
    
    # Validate images
    model_bytes, _ = await validate_image(model_photo)
    cloth_bytes, _ = await validate_image(cloth_photo)
    
    # Create job record first to get the job ID
    job = TryonJob(
        user_id=current_user.id,
        model_url="pending",
        cloth_url="pending",
        result_urls=[],
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        image_count=image_count,
        status=JobStatus.PENDING,
    )
    
    db.add(job)
    await db.commit()
    await db.refresh(job)
    
    logger.info(f"Created job {job.id} for user {current_user.id}")
    
    try:
        # Upload original images to Cloudinary
        model_url = await upload_image(model_bytes, current_user.id, job.id, "model")
        cloth_url = await upload_image(cloth_bytes, current_user.id, job.id, "cloth")
        
        # Update job with URLs
        job.model_url = model_url
        job.cloth_url = cloth_url
        await db.commit()
        
    except Exception as e:
        logger.error(f"Failed to upload images for job {job.id}: {e}")
        job.status = JobStatus.FAILED
        job.error_message = "Failed to upload images"
        await db.commit()
        
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Failed to upload images", "code": "UPLOAD_FAILED"},
        )
    
    # Start background generation task
    from app.db import get_async_database_url
    db_url = get_async_database_url()
    
    background_tasks.add_task(
        process_generation,
        job.id,
        current_user.id,
        model_bytes,
        cloth_bytes,
        resolution,
        aspect_ratio,
        image_count,
        model_type,
        prompt,
        db_url,
    )
    
    return TryonJobResponse(
        id=job.id,
        user_id=job.user_id,
        model_url=job.model_url,
        cloth_url=job.cloth_url,
        result_urls=job.result_urls or [],
        resolution=job.resolution,
        aspect_ratio=job.aspect_ratio,
        image_count=job.image_count,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
    )


async def process_batch_generation(
    job_id: int,
    user_id: int,
    cloth_bytes: bytes,
    model_images_bytes: list[bytes],
    resolution: str,
    aspect_ratio: str,
    model_type: str,
    prompt: Optional[str],
    db_url: str,
) -> None:
    """
    Background task to process batch image generation for multiple bodies.
    """
    from sqlalchemy.ext.asyncio import create_async_engine, async_sessionmaker, AsyncSession
    from app.db import get_async_database_url

    engine = create_async_engine(get_async_database_url())
    async_session = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with async_session() as db:
        try:
            result = await db.execute(select(TryonJob).where(TryonJob.id == job_id))
            job = result.scalar_one_or_none()

            if not job:
                logger.error(f"Batch job {job_id} not found")
                return

            job.status = JobStatus.PROCESSING
            await db.commit()

            # Run batch generation
            batch_results = await generate_batch_tryon_images(
                cloth_image_bytes=cloth_bytes,
                model_images=model_images_bytes,
                resolution=resolution,
                aspect_ratio=aspect_ratio,
                user_prompt=prompt,
                model_type=model_type,
            )

            # Upload successful results to Cloudinary
            result_urls: list[str] = []
            batch_details: list[dict] = []

            for r in batch_results:
                if r["image_bytes"] is not None:
                    url = await upload_image(
                        r["image_bytes"], user_id, job_id, "result", index=r["index"]
                    )
                    result_urls.append(url)
                    batch_details.append({
                        "index": r["index"],
                        "url": url,
                        "status": "completed",
                        "error": None,
                    })
                else:
                    result_urls.append("")  # placeholder to maintain index alignment
                    batch_details.append({
                        "index": r["index"],
                        "url": None,
                        "status": "failed",
                        "error": r["error"],
                    })

            success_count = sum(1 for d in batch_details if d["status"] == "completed")
            job.result_urls = [url for url in result_urls if url]  # store only valid URLs

            if success_count == 0:
                job.status = JobStatus.FAILED
                job.error_message = "All body models failed to generate"
            elif success_count < len(model_images_bytes):
                job.status = JobStatus.COMPLETED
                job.error_message = f"{success_count}/{len(model_images_bytes)} models succeeded"
            else:
                job.status = JobStatus.COMPLETED

            await db.commit()
            logger.info(f"Batch job {job_id} completed: {success_count}/{len(model_images_bytes)} succeeded")

        except GeminiError as e:
            logger.error(f"Batch job {job_id} failed: {e.message}")
            job.status = JobStatus.FAILED
            job.error_message = e.message
            await db.commit()

        except Exception as e:
            logger.error(f"Batch job {job_id} failed with unexpected error: {e}")
            job.status = JobStatus.FAILED
            job.error_message = "Batch generation failed"
            await db.commit()

        finally:
            await engine.dispose()


@router.post("/generate-batch", response_model=TryonJobResponse, status_code=status.HTTP_202_ACCEPTED)
async def generate_batch_tryon_endpoint(
    background_tasks: BackgroundTasks,
    model_photos: List[UploadFile] = File(..., description="Body model photos (4-8)"),
    cloth_photo: UploadFile = File(..., description="Clothing photo to apply"),
    aspect_ratio: str = Form(default="3:4", description="Output aspect ratio"),
    resolution: str = Form(default="1K", description="Output resolution"),
    model_type: str = Form(default="nano-banana-pro", description="AI model type"),
    prompt: Optional[str] = Form(default=None, description="Optional custom prompt"),
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TryonJobResponse:
    """
    Generate virtual try-on images for multiple body models with one garment.

    Accepts 1-8 model photos and 1 clothing photo. Processes all models
    concurrently in the background.
    """
    # Validate count
    if len(model_photos) < 1 or len(model_photos) > 8:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Please provide 1-8 model photos", "code": "INVALID_MODEL_COUNT"},
        )

    # Validate aspect ratio
    try:
        AspectRatio(aspect_ratio)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid aspect ratio: {aspect_ratio}", "code": "INVALID_ASPECT_RATIO"},
        )

    # Validate resolution
    try:
        Resolution(resolution)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": f"Invalid resolution: {resolution}", "code": "INVALID_RESOLUTION"},
        )

    # Validate all images
    cloth_bytes, _ = await validate_image(cloth_photo)
    model_images_bytes = []
    for photo in model_photos:
        img_bytes, _ = await validate_image(photo)
        model_images_bytes.append(img_bytes)

    # Create job record
    job = TryonJob(
        user_id=current_user.id,
        model_url="batch",
        cloth_url="pending",
        result_urls=[],
        resolution=resolution,
        aspect_ratio=aspect_ratio,
        image_count=len(model_photos),
        status=JobStatus.PENDING,
    )

    db.add(job)
    await db.commit()
    await db.refresh(job)

    logger.info(f"Created batch job {job.id} for user {current_user.id} with {len(model_photos)} models")

    try:
        # Upload cloth image to Cloudinary
        cloth_url = await upload_image(cloth_bytes, current_user.id, job.id, "cloth")
        job.cloth_url = cloth_url
        await db.commit()
    except Exception as e:
        logger.error(f"Failed to upload cloth image for batch job {job.id}: {e}")
        job.status = JobStatus.FAILED
        job.error_message = "Failed to upload images"
        await db.commit()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={"error": "Failed to upload images", "code": "UPLOAD_FAILED"},
        )

    # Start background batch generation
    from app.db import get_async_database_url
    db_url = get_async_database_url()

    background_tasks.add_task(
        process_batch_generation,
        job.id,
        current_user.id,
        cloth_bytes,
        model_images_bytes,
        resolution,
        aspect_ratio,
        model_type,
        prompt,
        db_url,
    )

    return TryonJobResponse(
        id=job.id,
        user_id=job.user_id,
        model_url=job.model_url,
        cloth_url=job.cloth_url,
        result_urls=job.result_urls or [],
        resolution=job.resolution,
        aspect_ratio=job.aspect_ratio,
        image_count=job.image_count,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
    )


@router.get("/job/{job_id}", response_model=TryonJobResponse)
async def get_job(
    job_id: int,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TryonJobResponse:
    """
    Get a specific job by ID.
    """
    result = await db.execute(
        select(TryonJob).where(
            TryonJob.id == job_id,
            TryonJob.user_id == current_user.id,
        )
    )
    job = result.scalar_one_or_none()
    
    if not job:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"error": "Job not found", "code": "JOB_NOT_FOUND"},
        )
    
    return TryonJobResponse(
        id=job.id,
        user_id=job.user_id,
        model_url=job.model_url,
        cloth_url=job.cloth_url,
        result_urls=job.result_urls or [],
        resolution=job.resolution,
        aspect_ratio=job.aspect_ratio,
        image_count=job.image_count,
        status=job.status,
        error_message=job.error_message,
        created_at=job.created_at,
    )


@router.get("/history", response_model=TryonHistoryResponse)
async def get_history(
    limit: int = 20,
    offset: int = 0,
    current_user: User = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
) -> TryonHistoryResponse:
    """
    Get the current user's generation history.
    """
    # Get jobs
    result = await db.execute(
        select(TryonJob)
        .where(TryonJob.user_id == current_user.id)
        .order_by(desc(TryonJob.created_at))
        .limit(limit)
        .offset(offset)
    )
    jobs = result.scalars().all()
    
    # Get total count
    from sqlalchemy import func
    count_result = await db.execute(
        select(func.count()).select_from(TryonJob).where(TryonJob.user_id == current_user.id)
    )
    total = count_result.scalar() or 0
    
    return TryonHistoryResponse(
        jobs=[
            TryonJobResponse(
                id=job.id,
                user_id=job.user_id,
                model_url=job.model_url,
                cloth_url=job.cloth_url,
                result_urls=job.result_urls or [],
                resolution=job.resolution,
                aspect_ratio=job.aspect_ratio,
                image_count=job.image_count,
                status=job.status,
                error_message=job.error_message,
                created_at=job.created_at,
            )
            for job in jobs
        ],
        total=total,
    )


@router.get("/test-gemini")
async def test_gemini(
    current_user: User = Depends(get_current_user),
) -> dict:
    """
    Test Gemini API credentials.
    
    Protected endpoint for admin verification.
    """
    try:
        result = await test_gemini_credentials()
        return result
    except GeminiError as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"error": e.message, "code": e.code},
        )
