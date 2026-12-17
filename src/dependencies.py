from functools import lru_cache
from typing import Annotated, Generator, Optional

from fastapi import Depends, Request
from sqlalchemy.orm import Session
from src.config import Settings
from src.db.interfaces.base import BaseDatabase
from src.repositories.knowledge import KnowledgeRepository
from src.services.agents.agentic_rag import AgenticRAGService
from src.services.cache.client import CacheClient
from src.services.langfuse.client import LangfuseTracer
from src.services.nvidia_nim.client import NVIDIANIMClient
from src.services.search.service import SearchService


@lru_cache
def get_settings() -> Settings:
    """Get application settings."""
    return Settings()

def get_database(request: Request) -> BaseDatabase:
    """Get database from the request state."""
    return request.app.state.database

def get_db_session(database: Annotated[BaseDatabase, Depends(get_database)]) -> Generator[Session, None, None]:
    """Get database session dependency."""
    with database.get_session() as session:
        yield session

def get_knowledge_repo(request: Request) -> KnowledgeRepository:
    """Get KnowledgeRepository from the request state."""
    return request.app.state.knowledge_repo

def get_nvidia_nim_client(request: Request) -> NVIDIANIMClient:
    """Get NVIDIA NIM client from the request state."""
    return request.app.state.nvidia_nim_client

def get_langfuse_tracer(request: Request) -> LangfuseTracer:
    """Get Langfuse tracer from the request state."""
    return request.app.state.langfuse_tracer

def get_cache_client(request: Request) -> Optional[CacheClient]:
    """Get cache client from the request state."""
    return getattr(request.app.state, "cache_client", None)

def get_agentic_rag_service(request: Request) -> AgenticRAGService:
    """Get Agentic RAG service from the request state."""
    return request.app.state.agentic_rag_service

def get_search_service(request: Request) -> SearchService:
    return request.app.state.search_service

# Dependency annotations
SettingsDep = Annotated[Settings, Depends(get_settings)]
DatabaseDep = Annotated[BaseDatabase, Depends(get_database)]
SessionDep = Annotated[Session, Depends(get_db_session)]
KnowledgeRepoDep = Annotated[KnowledgeRepository, Depends(get_knowledge_repo)]
NVIDIANimDep = Annotated[NVIDIANIMClient, Depends(get_nvidia_nim_client)]
LangfuseDep = Annotated[LangfuseTracer, Depends(get_langfuse_tracer)]
CacheDep = Annotated[Optional[CacheClient], Depends(get_cache_client)]
AgenticRAGDep = Annotated[AgenticRAGService, Depends(get_agentic_rag_service)]
SearchServiceDep = Annotated[SearchService, Depends(get_search_service)]
