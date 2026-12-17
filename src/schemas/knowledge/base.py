from datetime import date, datetime
from typing import Any, Dict, List, Optional
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ChunkMetadata(BaseModel):
    """Metadata for a text chunk."""

    model_config = ConfigDict(extra="allow")

    chunk_index: int
    word_count: int
    start_char: int
    end_char: int
    section_title: Optional[str] = None


class ShopKnowledgeChunkBase(BaseModel):
    """Base schema for shop knowledge chunk."""

    model_config = ConfigDict(extra="allow")

    chunk_text: str
    source_domain: str
    content_url: str
    content_type: str = Field(..., description="blog, documentation, technical_post")
    title: str
    authors: Optional[List[str]] = None
    published_date: Optional[date] = None
    chunk_metadata: Optional[Dict[str, Any]] = None
    is_active: bool = True


class ShopKnowledgeChunkCreate(ShopKnowledgeChunkBase):
    """Schema for creating a shop knowledge chunk."""

    embedding: Optional[List[float]] = None


class ShopKnowledgeChunkUpdate(BaseModel):
    """Schema for updating a shop knowledge chunk."""

    model_config = ConfigDict(extra="allow")

    chunk_text: Optional[str] = None
    source_domain: Optional[str] = None
    content_url: Optional[str] = None
    content_type: Optional[str] = None
    title: Optional[str] = None
    authors: Optional[List[str]] = None
    published_date: Optional[date] = None
    chunk_metadata: Optional[Dict[str, Any]] = None
    is_active: Optional[bool] = None


class ShopKnowledgeChunkResponse(ShopKnowledgeChunkBase):
    """Schema for shop knowledge chunk response."""

    id: UUID
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ShopKnowledgeDocumentBase(BaseModel):
    """Base schema for a shop knowledge document (blog post, article, etc.)."""

    model_config = ConfigDict(extra="allow")

    source_domain: str
    content_url: str
    content_type: str = Field(..., description="blog, documentation, technical_post")
    title: str
    authors: Optional[List[str]] = None
    published_date: Optional[date] = None
    metadata: Optional[Dict[str, Any]] = None


class ShopKnowledgeDocumentCreate(ShopKnowledgeDocumentBase):
    """Schema for creating a shop knowledge document."""

    chunks: List[ShopKnowledgeChunkCreate]


class ShopKnowledgeDocumentResponse(ShopKnowledgeDocumentBase):
    """Schema for shop knowledge document response."""

    id: UUID
    chunk_count: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)