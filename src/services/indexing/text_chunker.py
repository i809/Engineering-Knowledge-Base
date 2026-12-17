import json
import logging
import re
from typing import Dict, List, Optional, Union

logger = logging.getLogger(__name__)


class TextChunker:
    """Service for chunking text into overlapping segments.

    Uses word-based chunking with configurable chunk size and overlap.
    Default: 600 words per chunk with 100 word overlap.
    Supports both arXiv paper chunking and generic document chunking.
    """

    def __init__(self, chunk_size: int = 600, overlap_size: int = 100, min_chunk_size: int = 100):
        """Initialize text chunker.

        :param chunk_size: Target number of words per chunk
        :param overlap_size: Number of overlapping words between chunks
        :param min_chunk_size: Minimum words for a chunk to be valid
        """
        self.chunk_size = chunk_size
        self.overlap_size = overlap_size
        self.min_chunk_size = min_chunk_size

        if overlap_size >= chunk_size:
            raise ValueError("Overlap size must be less than chunk size")

        logger.info(
            f"Text chunker initialized: chunk_size={chunk_size}, overlap_size={overlap_size}, min_chunk_size={min_chunk_size}"
        )

    def _split_into_words(self, text: str) -> List[str]:
        """Split text into words while preserving whitespace information.

        :param text: Input text
        :returns: List of words
        """
        words = re.findall(r"\S+", text)
        return words

    def _reconstruct_text(self, words: List[str]) -> str:
        """Reconstruct text from words.

        :param words: List of words
        :returns: Reconstructed text
        """
        return " ".join(words)

    def chunk_document(
        self,
        title: str,
        full_text: str,
        doc_id: str,
        content_url: str,
        sections: Optional[Union[Dict[str, str], str, list]] = None,
        source_domain: str = "",
        content_type: str = "blog",
        authors: Optional[List[str]] = None,
        published_date: Optional[str] = None,
    ) -> List[Dict]:
        """Chunk a document (blog post, technical article) for knowledge base.

        Strategy:
        - For sections 100-800 words: Use as single chunk
        - For sections <100 words: Combine with adjacent sections
        - For sections >800 words: Split using traditional word-based chunking
        - Fallback to traditional chunking if no sections available

        :param title: Document title
        :param full_text: Full text content
        :param doc_id: Document ID
        :param content_url: Source URL
        :param sections: Dictionary or JSON string of sections
        :param source_domain: Source domain (e.g., "cerebras.ai")
        :param content_type: Content type (blog, documentation, technical_post)
        :param authors: List of authors
        :param published_date: Publication date string
        :returns: List of chunk dictionaries with metadata
        """
        # Try section-based chunking first
        if sections:
            try:
                section_chunks = self._chunk_by_sections_document(
                    title=title,
                    content_url=content_url,
                    sections=sections,
                    source_domain=source_domain,
                    content_type=content_type,
                    authors=authors,
                    published_date=published_date,
                )
                if section_chunks:
                    logger.info(f"Created {len(section_chunks)} section-based chunks for {content_url}")
                    return section_chunks
            except Exception as e:
                logger.warning(f"Section-based chunking failed for {content_url}: {e}")

        # Fallback to traditional word-based chunking
        logger.info(f"Using traditional word-based chunking for {content_url}")
        return self.chunk_text_document(
            text=full_text,
            doc_id=doc_id,
            content_url=content_url,
            source_domain=source_domain,
            content_type=content_type,
            title=title,
            authors=authors,
            published_date=published_date,
        )

    def chunk_text_document(
        self,
        text: str,
        doc_id: str,
        content_url: str,
        source_domain: str = "",
        content_type: str = "blog",
        title: str = "",
        authors: Optional[List[str]] = None,
        published_date: Optional[str] = None,
    ) -> List[Dict]:
        """Chunk text into overlapping segments for knowledge base documents.

        :param text: Full text to chunk
        :param doc_id: Document ID
        :param content_url: Source URL
        :param source_domain: Source domain
        :param content_type: Content type (blog, documentation, technical_post)
        :param title: Document title
        :param authors: List of authors
        :param published_date: Publication date string
        :returns: List of chunk dictionaries with metadata
        """
        if not text or not text.strip():
            logger.warning(f"Empty text provided for document {content_url}")
            return []

        # Split text into words
        words = self._split_into_words(text)

        if len(words) < self.min_chunk_size:
            logger.warning(f"Text for document {content_url} has only {len(words)} words, less than minimum {self.min_chunk_size}")
            # Return single chunk if text is too small
            if words:
                return [
                    {
                        "chunk_text": self._reconstruct_text(words),
                        "chunk_metadata": {
                            "chunk_index": 0,
                            "start_char": 0,
                            "end_char": len(text),
                            "word_count": len(words),
                            "overlap_with_previous": 0,
                            "overlap_with_next": 0,
                            "section_title": None,
                        },
                        "doc_id": doc_id,
                        "content_url": content_url,
                        "source_domain": source_domain,
                        "content_type": content_type,
                        "title": title,
                        "authors": authors or [],
                        "published_date": published_date,
                    }
                ]
            return []

        chunks = []
        chunk_index = 0
        current_position = 0

        while current_position < len(words):
            # Calculate chunk boundaries
            chunk_start = current_position
            chunk_end = min(current_position + self.chunk_size, len(words))

            # Extract chunk words
            chunk_words = words[chunk_start:chunk_end]
            chunk_text = self._reconstruct_text(chunk_words)

            # Calculate character offsets (approximate)
            start_char = len(" ".join(words[:chunk_start])) if chunk_start > 0 else 0
            end_char = len(" ".join(words[:chunk_end]))

            # Calculate overlaps
            overlap_with_previous = min(self.overlap_size, chunk_start) if chunk_start > 0 else 0
            overlap_with_next = self.overlap_size if chunk_end < len(words) else 0

            # Create chunk dictionary
            chunk = {
                "chunk_text": chunk_text,
                "chunk_metadata": {
                    "chunk_index": chunk_index,
                    "start_char": start_char,
                    "end_char": end_char,
                    "word_count": len(chunk_words),
                    "overlap_with_previous": overlap_with_previous,
                    "overlap_with_next": overlap_with_next,
                    "section_title": None,
                },
                "doc_id": doc_id,
                "content_url": content_url,
                "source_domain": source_domain,
                "content_type": content_type,
                "title": title,
                "authors": authors or [],
                "published_date": published_date,
            }
            chunks.append(chunk)

            # Move to next chunk position (with overlap)
            current_position += self.chunk_size - self.overlap_size
            chunk_index += 1

            # Break if we've processed all words
            if chunk_end >= len(words):
                break

        logger.info(f"Chunked document {content_url}: {len(words)} words -> {len(chunks)} chunks")

        return chunks

    def _chunk_by_sections_document(
        self,
        title: str,
        content_url: str,
        sections: Union[Dict[str, str], str, list],
        source_domain: str,
        content_type: str,
        authors: Optional[List[str]],
        published_date: Optional[str],
    ) -> List[Dict]:
        """Implement hybrid section-based chunking strategy for documents.

        :param title: Document title
        :param content_url: Source URL
        :param sections: Sections data
        :param source_domain: Source domain
        :param content_type: Content type
        :param authors: List of authors
        :param published_date: Publication date
        :returns: List of chunk dictionaries
        """
        # Parse sections data
        sections_dict = self._parse_sections(sections)
        if not sections_dict:
            return []

        # Filter and clean sections (less aggressive filtering for blogs vs papers)
        sections_dict = self._filter_sections_document(sections_dict)
        if not sections_dict:
            logger.warning(f"No meaningful sections found after filtering for {content_url}")
            return []

        chunks = []
        small_sections_buffer = []  # Buffer for combining small sections

        section_items = list(sections_dict.items())

        for i, (section_title, section_content) in enumerate(section_items):
            content_str = str(section_content) if section_content else ""
            section_words = len(content_str.split())

            if section_words < 50:
                # Buffer small sections to combine
                small_sections_buffer.append((section_title, content_str, section_words))

                # If this is the last section or next section is large, process buffer
                if i == len(section_items) - 1 or len(str(section_items[i + 1][1]).split()) >= 50:
                    if len(small_sections_buffer) >= 2:
                        chunks.extend(self._create_combined_chunks(
                            header=f"{title}\n\n",
                            small_sections=small_sections_buffer,
                            content_url=content_url,
                            source_domain=source_domain,
                            content_type=content_type,
                            authors=authors,
                            published_date=published_date,
                        ))
                    small_sections_buffer = []

            elif 50 <= section_words <= 800:
                # Perfect size - create single chunk
                chunk_text = section_content
                chunk = self._create_document_chunk(
                    chunk_text=chunk_text,
                    section_title=section_title,
                    chunk_index=len(chunks),
                    content_url=content_url,
                    source_domain=source_domain,
                    content_type=content_type,
                    title=title,
                    authors=authors,
                    published_date=published_date,
                )
                chunks.append(chunk)

            else:
                # Large section - split using traditional chunking
                section_chunks = self._split_large_section_document(
                    full_section_text=section_content,
                    section_title=section_title,
                    base_chunk_index=len(chunks),
                    content_url=content_url,
                    source_domain=source_domain,
                    content_type=content_type,
                    title=title,
                    authors=authors,
                    published_date=published_date,
                )
                chunks.extend(section_chunks)

        return chunks

    def _parse_sections(self, sections: Union[Dict[str, str], str, list]) -> Dict[str, str]:
        """Parse sections data into a dictionary.

        :param sections: Sections data (dict, JSON string, or list)
        :returns: Parsed dictionary of sections
        """
        if isinstance(sections, dict):
            return sections
        elif isinstance(sections, list):
            # Handle list of sections directly
            result = {}
            for i, section in enumerate(sections):
                if isinstance(section, dict):
                    sec_title = section.get("title", section.get("heading", f"Section {i + 1}"))
                    sec_content = section.get("content", section.get("text", ""))
                    result[sec_title] = sec_content
                else:
                    result[f"Section {i + 1}"] = str(section)
            return result
        elif isinstance(sections, str):
            try:
                parsed = json.loads(sections)
                if isinstance(parsed, dict):
                    return parsed
                elif isinstance(parsed, list):
                    # Convert list to dict with enumerated keys
                    result = {}
                    for i, section in enumerate(parsed):
                        if isinstance(section, dict):
                            sec_title = section.get("title", section.get("heading", f"Section {i + 1}"))
                            sec_content = section.get("content", section.get("text", ""))
                            result[sec_title] = sec_content
                        else:
                            result[f"Section {i + 1}"] = str(section)
                    return result
            except json.JSONDecodeError:
                logger.warning("Failed to parse sections JSON")
        return {}

    def _filter_sections_document(self, sections_dict: Dict[str, str]) -> Dict[str, str]:
        """Filter out unwanted sections for document chunking.

        Less aggressive than paper filtering - blogs and docs have different structures.

        :param sections_dict: Dictionary of sections
        :returns: Filtered dictionary of sections
        """
        filtered = {}

        # Common section titles to exclude (navigation, UI, boilerplate)
        skip_titles = {
            "table of contents", "toc", "contents",
            "navigation", "menu", "header", "footer",
            "related", "references", "citation", "bibliography",
            "comments", "discourse", "discussion",
            "share", "social", "bookmark", "save",
            "toc", "sitemap", "index", "search",
        }

        for section_title, section_content in sections_dict.items():
            content_str = str(section_content).strip()

            # Skip empty sections
            if not content_str:
                continue

            # Skip sections with skip titles
            title_lower = section_title.lower().strip()
            if title_lower in skip_titles or any(
                skip in title_lower for skip in ["table of", "related posts", "you might also like"]
            ):
                continue

            # Skip sections that are too short to be meaningful
            if len(content_str.split()) < 10:
                continue

            filtered[section_title] = content_str

        return filtered

    def _create_combined_chunks(
        self,
        header: str,
        small_sections: List,
        content_url: str,
        source_domain: str,
        content_type: str,
        authors: Optional[List[str]],
        published_date: Optional[str],
    ) -> List[Dict]:
        """Create chunks by combining small sections.

        :param header: Header text to prepend
        :param small_sections: List of (section_title, content, word_count) tuples
        :param content_url: Source URL
        :param source_domain: Source domain
        :param content_type: Content type
        :param authors: List of authors
        :param published_date: Publication date
        :returns: List of chunk dictionaries
        """
        if not small_sections:
            return []

        chunks = []
        current_combined = []
        current_word_count = 0

        for section_title, content, word_count in small_sections:
            # Add this section to the current combined
            section_text = f"Section: {section_title}\n\n{content}"
            current_combined.append(section_text)
            current_word_count += word_count

            # If combined is large enough, create a chunk
            combined_text = f"{header}{''.join(current_combined)}"
            if current_word_count >= 300:
                chunk = {
                    "chunk_text": combined_text,
                    "chunk_metadata": {
                        "chunk_index": 0,  # Will be set by caller
                        "start_char": 0,
                        "end_char": len(combined_text),
                        "word_count": len(combined_text.split()),
                        "overlap_with_previous": 0,
                        "overlap_with_next": 0,
                        "section_title": "Combined Sections",
                    },
                    "content_url": content_url,
                    "source_domain": source_domain,
                    "content_type": content_type,
                    "title": header.strip(),
                    "authors": authors or [],
                    "published_date": published_date,
                }
                chunks.append(chunk)
                current_combined = []
                current_word_count = 0

        # Handle any remaining sections
        if current_combined:
            combined_text = f"{header}{''.join(current_combined)}"
            chunk = {
                "chunk_text": combined_text,
                "chunk_metadata": {
                    "chunk_index": 0,
                    "start_char": 0,
                    "end_char": len(combined_text),
                    "word_count": len(combined_text.split()),
                    "overlap_with_previous": 0,
                    "overlap_with_next": 0,
                    "section_title": "Combined Sections",
                },
                "content_url": content_url,
                "source_domain": source_domain,
                "content_type": content_type,
                "title": header.strip(),
                "authors": authors or [],
                "published_date": published_date,
            }
            chunks.append(chunk)

        return chunks

    def _create_document_chunk(
        self,
        chunk_text: str,
        section_title: str,
        chunk_index: int,
        content_url: str,
        source_domain: str,
        content_type: str,
        title: str,
        authors: Optional[List[str]],
        published_date: Optional[str],
    ) -> Dict:
        """Create a single document chunk dictionary.

        :param chunk_text: Text content of the chunk
        :param section_title: Section title
        :param chunk_index: Index of this chunk
        :param content_url: Source URL
        :param source_domain: Source domain
        :param content_type: Content type
        :param title: Document title
        :param authors: List of authors
        :param published_date: Publication date
        :returns: Chunk dictionary
        """
        return {
            "chunk_text": chunk_text,
            "chunk_metadata": {
                "chunk_index": chunk_index,
                "start_char": 0,
                "end_char": len(chunk_text),
                "word_count": len(chunk_text.split()),
                "overlap_with_previous": 0,
                "overlap_with_next": 0,
                "section_title": section_title,
            },
            "content_url": content_url,
            "source_domain": source_domain,
            "content_type": content_type,
            "title": title,
            "authors": authors or [],
            "published_date": published_date,
        }

    def _split_large_section_document(
        self,
        full_section_text: str,
        section_title: str,
        base_chunk_index: int,
        content_url: str,
        source_domain: str,
        content_type: str,
        title: str,
        authors: Optional[List[str]],
        published_date: Optional[str],
    ) -> List[Dict]:
        """Split large sections using traditional word-based chunking.

        :param full_section_text: Full section text
        :param section_title: Section title
        :param base_chunk_index: Starting chunk index
        :param content_url: Source URL
        :param source_domain: Source domain
        :param content_type: Content type
        :param title: Document title
        :param authors: List of authors
        :param published_date: Publication date
        :returns: List of chunk dictionaries
        """
        # Use traditional chunking
        chunks = []
        words = self._split_into_words(full_section_text)

        if len(words) < self.min_chunk_size:
            # Small enough for single chunk
            chunk = self._create_document_chunk(
                chunk_text=full_section_text,
                section_title=section_title,
                chunk_index=base_chunk_index,
                content_url=content_url,
                source_domain=source_domain,
                content_type=content_type,
                title=title,
                authors=authors,
                published_date=published_date,
            )
            chunks.append(chunk)
            return chunks

        chunk_index = base_chunk_index
        current_position = 0

        while current_position < len(words):
            chunk_start = current_position
            chunk_end = min(current_position + self.chunk_size, len(words))

            chunk_words = words[chunk_start:chunk_end]
            chunk_text = self._reconstruct_text(chunk_words)

            # Calculate overlaps
            overlap_with_previous = min(self.overlap_size, chunk_start) if chunk_start > 0 else 0
            overlap_with_next = self.overlap_size if chunk_end < len(words) else 0

            # Get approximate character positions
            start_char = len(" ".join(words[:chunk_start])) if chunk_start > 0 else 0
            end_char = len(" ".join(words[:chunk_end]))

            chunk = {
                "chunk_text": chunk_text,
                "chunk_metadata": {
                    "chunk_index": chunk_index,
                    "start_char": start_char,
                    "end_char": end_char,
                    "word_count": len(chunk_words),
                    "overlap_with_previous": overlap_with_previous,
                    "overlap_with_next": overlap_with_next,
                    "section_title": f"{section_title} (Part {chunk_index - base_chunk_index + 1})",
                },
                "content_url": content_url,
                "source_domain": source_domain,
                "content_type": content_type,
                "title": title,
                "authors": authors or [],
                "published_date": published_date,
            }
            chunks.append(chunk)

            # Move to next position (with overlap)
            current_position += self.chunk_size - self.overlap_size
            chunk_index += 1

            if chunk_end >= len(words):
                break

        return chunks

    def __repr__(self) -> str:
        return f"TextChunker(chunk_size={self.chunk_size}, overlap_size={self.overlap_size}, min_chunk_size={self.min_chunk_size})"