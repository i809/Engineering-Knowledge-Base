import logging

from fastapi import APIRouter
from sqlalchemy import text

from ..dependencies import CacheDep, DatabaseDep, NVIDIANimDep, SettingsDep
from ..schemas.api.health import HealthResponse, ServiceStatus

logger = logging.getLogger(__name__)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check(
    settings: SettingsDep,
    database: DatabaseDep,
    nim_client: NVIDIANimDep,
    cache_client: CacheDep,
) -> HealthResponse:
    """Health for monitoring and load balancer probes.

    PostgreSQL down means unhealthy (search and ingestion stop). Other services
    degrade the status but the API keeps working (see FIXES.md section 6).
    Modal is only reported as configured, never pinged: a probe would wake the
    GPU container and cost money.
    """
    services = {}
    status = "ok"

    try:
        with database.get_session() as session:
            session.execute(text("SELECT 1"))
        services["database"] = ServiceStatus(status="healthy", message="Connected successfully")
    except Exception:
        logger.exception("Database health check failed")
        services["database"] = ServiceStatus(status="unhealthy", message="Database check failed")
        status = "unhealthy"

    try:
        healthy = await nim_client.health_check()
        services["nvidia_nim"] = ServiceStatus(
            status="healthy" if healthy else "unhealthy",
            message=f"Model: {settings.nvidia_nim.model}",
        )
        if not healthy and status == "ok":
            status = "degraded"
    except Exception:
        logger.exception("Model health check failed")
        services["nvidia_nim"] = ServiceStatus(status="unhealthy", message="Model health check failed")
        if status == "ok":
            status = "degraded"

    services["modal"] = ServiceStatus(
        status="healthy" if settings.modal.base_url else "unhealthy",
        message="Configured (not pinged)" if settings.modal.base_url else "MODAL__BASE_URL not set",
    )
    if not settings.modal.base_url and status == "ok":
        status = "degraded"

    services["cache"] = ServiceStatus(
        status="healthy" if cache_client else "unhealthy",
        message="Redis connected" if cache_client else "Redis unavailable, caching disabled",
    )

    return HealthResponse(
        status=status,
        version=settings.app_version,
        environment=settings.environment,
        service_name=settings.service_name,
        services=services,
    )
