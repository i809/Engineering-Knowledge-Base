from typing import Optional

from src.config import Settings
from src.services.modal_models.client import ModalModelsClient
from src.services.reranker.client import ModalRerankerClient


def make_reranker_client(
    settings: Settings, models_client: ModalModelsClient
) -> Optional[ModalRerankerClient]:
    if not settings.reranker.enabled:
        return None
    return ModalRerankerClient(
        models_client,
        settings.reranker.model_name,
        max_length=settings.reranker.max_length,
    )
