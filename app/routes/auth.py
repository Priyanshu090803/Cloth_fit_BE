"""
Auth Routes - User registration and authentication endpoints.
"""

import logging
from datetime import datetime, timezone
from fastapi import APIRouter, Depends, HTTPException, status, Response, Cookie
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import select, and_
from typing import Optional

from app.config import get_settings
from app.db import get_db
from app.models.user import User
from app.models.refresh_token import RefreshToken
from app.schemas.auth import UserRegister, UserLogin, UserResponse, TokenResponse, MessageResponse
from app.utils.security import (
    hash_password,
    verify_password,
    create_access_token,
    get_current_user,
    generate_refresh_token,
    hash_refresh_token,
    get_refresh_token_expiry,
)


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/auth", tags=["Authentication"])

# Cookie name for refresh token
REFRESH_TOKEN_COOKIE = "refresh_token"


def set_refresh_token_cookie(response: Response, token: str) -> None:
    """Set the refresh token as an HTTP-only cookie."""
    settings = get_settings()
    
    response.set_cookie(
        key=REFRESH_TOKEN_COOKIE,
        value=token,
        httponly=True,  # Not accessible via JavaScript
        secure=settings.cookie_secure,  # HTTPS only in production
        samesite="lax",  # CSRF protection
        max_age=settings.refresh_token_expire_days * 24 * 60 * 60,  # Convert days to seconds
        path="/",  # Available for all paths
        domain=settings.cookie_domain if settings.cookie_domain else None,
    )


def clear_refresh_token_cookie(response: Response) -> None:
    """Clear the refresh token cookie."""
    settings = get_settings()
    
    response.delete_cookie(
        key=REFRESH_TOKEN_COOKIE,
        path="/",
        domain=settings.cookie_domain if settings.cookie_domain else None,
    )


async def create_and_store_refresh_token(
    db: AsyncSession,
    user_id: int,
    response: Response,
) -> None:
    """Generate a refresh token, store its hash, and set the cookie."""
    # Generate new refresh token
    plain_token = generate_refresh_token()
    token_hash = hash_refresh_token(plain_token)
    expires_at = get_refresh_token_expiry()
    
    # Store hashed token in database
    refresh_token = RefreshToken(
        user_id=user_id,
        token_hash=token_hash,
        expires_at=expires_at,
    )
    db.add(refresh_token)
    await db.commit()
    
    # Set cookie with the plain token
    set_refresh_token_cookie(response, plain_token)


@router.post("/register", response_model=TokenResponse, status_code=status.HTTP_201_CREATED)
async def register(
    data: UserRegister,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Register a new user account.
    
    Returns JWT access token in body and sets refresh token cookie.
    """
    # Check if email already exists
    result = await db.execute(select(User).where(User.email == data.email))
    existing_user = result.scalar_one_or_none()
    
    if existing_user:
        logger.warning(f"Registration attempt with existing email: {data.email}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"error": "Email already registered", "code": "EMAIL_EXISTS"},
        )
    
    # Create new user
    password_hash = hash_password(data.password)
    user = User(email=data.email, password_hash=password_hash)
    
    db.add(user)
    await db.commit()
    await db.refresh(user)
    
    logger.info(f"New user registered: {user.email} (id={user.id})")
    
    # Generate access token
    access_token = create_access_token(user.id, user.email)
    
    # Create and store refresh token
    await create_and_store_refresh_token(db, user.id, response)
    
    return TokenResponse(access_token=access_token)


@router.post("/login", response_model=TokenResponse)
async def login(
    data: UserLogin,
    response: Response,
    db: AsyncSession = Depends(get_db),
) -> TokenResponse:
    """
    Login with email and password.
    
    Returns JWT access token in body and sets refresh token cookie.
    """
    # Find user by email
    result = await db.execute(select(User).where(User.email == data.email))
    user = result.scalar_one_or_none()
    
    if not user or not verify_password(data.password, user.password_hash):
        logger.warning(f"Failed login attempt for: {data.email}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "Invalid email or password", "code": "INVALID_CREDENTIALS"},
        )
    
    logger.info(f"User logged in: {user.email} (id={user.id})")
    
    # Generate access token
    access_token = create_access_token(user.id, user.email)
    
    # Create and store refresh token
    await create_and_store_refresh_token(db, user.id, response)
    
    return TokenResponse(access_token=access_token)


@router.post("/refresh", response_model=TokenResponse)
async def refresh_token(
    response: Response,
    db: AsyncSession = Depends(get_db),
    refresh_token: Optional[str] = Cookie(None, alias=REFRESH_TOKEN_COOKIE),
) -> TokenResponse:
    """
    Refresh access token using refresh token from cookie.
    
    Implements token rotation: old refresh token is revoked, new one is issued.
    """
    if not refresh_token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "Refresh token missing", "code": "MISSING_REFRESH_TOKEN"},
        )
    
    # Hash the incoming token to look it up
    token_hash = hash_refresh_token(refresh_token)
    
    # Find the token in database
    result = await db.execute(
        select(RefreshToken).where(
            and_(
                RefreshToken.token_hash == token_hash,
                RefreshToken.revoked == False,
                RefreshToken.expires_at > datetime.now(timezone.utc),
            )
        )
    )
    stored_token = result.scalar_one_or_none()
    
    if not stored_token:
        # Clear the invalid cookie
        clear_refresh_token_cookie(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "Invalid or expired refresh token", "code": "INVALID_REFRESH_TOKEN"},
        )
    
    # Get the user
    user_result = await db.execute(select(User).where(User.id == stored_token.user_id))
    user = user_result.scalar_one_or_none()
    
    if not user:
        # User was deleted, revoke token
        stored_token.revoked = True
        await db.commit()
        clear_refresh_token_cookie(response)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": "User not found", "code": "USER_NOT_FOUND"},
        )
    
    # Revoke the old refresh token (token rotation)
    stored_token.revoked = True
    await db.commit()
    
    logger.info(f"Token refreshed for user: {user.email} (id={user.id})")
    
    # Generate new access token
    access_token = create_access_token(user.id, user.email)
    
    # Create and store new refresh token (rotation)
    await create_and_store_refresh_token(db, user.id, response)
    
    return TokenResponse(access_token=access_token)


@router.post("/logout", response_model=MessageResponse)
async def logout(
    response: Response,
    db: AsyncSession = Depends(get_db),
    refresh_token: Optional[str] = Cookie(None, alias=REFRESH_TOKEN_COOKIE),
) -> MessageResponse:
    """
    Logout user by revoking refresh token and clearing cookie.
    """
    if refresh_token:
        # Hash the incoming token to look it up
        token_hash = hash_refresh_token(refresh_token)
        
        # Find and revoke the token
        result = await db.execute(
            select(RefreshToken).where(RefreshToken.token_hash == token_hash)
        )
        stored_token = result.scalar_one_or_none()
        
        if stored_token:
            stored_token.revoked = True
            await db.commit()
            logger.info(f"Refresh token revoked for user_id: {stored_token.user_id}")
    
    # Always clear the cookie
    clear_refresh_token_cookie(response)
    
    return MessageResponse(message="Logged out successfully")


@router.get("/me", response_model=UserResponse)
async def get_me(
    current_user: User = Depends(get_current_user),
) -> UserResponse:
    """
    Get the current authenticated user's information.
    """
    return UserResponse(
        id=current_user.id,
        email=current_user.email,
        created_at=current_user.created_at,
    )
