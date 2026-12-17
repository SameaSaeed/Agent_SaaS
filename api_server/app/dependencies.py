"""Fail-closed request dependencies for upload endpoints."""

import hmac
import logging
from collections.abc import Generator

from fastapi import Header, HTTPException, Query, Request, status
from sqlalchemy.orm import Session
from starlette.formparsers import MultiPartException

from shared.schemas.models import TenantContext
from shared.config.config import settings
from shared.contracts.tasks import INTERNAL_TOKEN_HEADER
from infrastructure.database.session import get_db_session as _get_db_session

logger = logging.getLogger(__name__)


def get_db_session() -> Generator[Session, None, None]:
    """Provide a request-scoped SQLAlchemy session."""
    yield from _get_db_session()


def require_internal_token(
    x_internal_token: str | None = Header(default=None, alias=INTERNAL_TOKEN_HEADER),
) -> None:
    """Allow only the Celery server (shared secret) to call internal worker endpoints."""
    expected = settings.INTERNAL_API_TOKEN
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "internal_api_not_configured", "message": "Internal API is not configured"},
        )
    if not x_internal_token or not hmac.compare_digest(x_internal_token.encode(), expected.encode()):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"code": "invalid_internal_token", "message": "Internal token is invalid"},
        )


def get_tenant_context() -> TenantContext:
    """Fail closed until the platform JWT verifier is integrated."""
    raise HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail={
            "code": "authentication_not_configured",
            "message": "Authentication is not configured",
        },
    )


def get_identity_context(
    userid: str = Query(..., min_length=1, max_length=128),
    role: str = Query(..., min_length=1, max_length=64),
) -> TenantContext:
    """Resolve development identity from query params (upload GET/DELETE, train status)."""
    return get_development_context(userid, role)


def get_development_context(userid: str, role: str) -> TenantContext:
    """Resolve explicitly supplied identity only for local development."""
    normalized_user_id = userid.strip()
    normalized_role = role.strip().lower()
    if settings.APP_ENV.lower() != "development":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={"code": "authentication_not_configured", "message": "JWT authentication is required"},
        )
    if not normalized_user_id or len(normalized_user_id) > 128:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail={"code": "invalid_userid", "message": "userid is invalid"},
        )
    if normalized_role not in {"admin", "provider", "network"}:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={"code": "role_not_allowed", "message": "Role is not allowed for upload or training"},
        )
    return TenantContext(
        tenant_id=f"user-{normalized_user_id}",
        user_id=normalized_user_id,
        roles=(normalized_role,),
    )


async def get_upload_context(request: Request) -> TenantContext:
    """Resolve validated development-only identity from multipart fields."""
    try:
        form = await request.form(
            max_files=settings.UPLOAD_MAX_BATCH_ITEMS,
            max_fields=settings.UPLOAD_MAX_BATCH_ITEMS + 4,
        )
    except MultiPartException as exc:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail={"code": "multipart_limits_exceeded", "message": "Multipart request exceeds item limits"},
        ) from exc
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_multipart", "message": "Multipart request is malformed"},
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected failure while parsing multipart upload request")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={"code": "invalid_multipart", "message": "Multipart request could not be parsed"},
        ) from exc
    return get_development_context(
        str(form.get("userid", "")),
        str(form.get("role", "")),
    )
