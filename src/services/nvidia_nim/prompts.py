"""NVIDIA NIM prompt builder for RAG."""

from typing import Any, Dict, List, Optional

# Bump when the text changes: traces record it so answer scores stay comparable.
PROMPT_VERSION = "rag-structured-v1"


class RAGPromptBuilder:
    """Build prompts for RAG with NVIDIA NIM models."""

    def __init__(
        self,
        system_prompt: str = "You are a helpful AI assistant specialized in software engineering and technical documentation. Answer questions concisely and accurately based on the provided context.",
        title: str = "RAG Prompt Builder",
    ):
        self.system_prompt = system_prompt
        self.title = title

    @property
    def prompt_version(self) -> str:
        return PROMPT_VERSION

    def create_rag_prompt(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
        context_limit: int = 15000,
    ) -> str:
        """Create a simple RAG prompt with context.

        Args:
            query: User's query
            chunks: List of chunk dictionaries with chunk_text, source_domain, title
            context_limit: Maximum characters of context to include

        Returns:
            Formatted prompt string
        """
        # Build context from chunks
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source_domain", "Unknown")
            title = chunk.get("title", "Untitled")
            text = chunk.get("chunk_text", "")

            context_parts.append(
                f"[{i}] Source: {source}\n"
                f"Title: {title}\n"
                f"Content: {text}\n"
            )

        context = "\n".join(context_parts)

        prompt = f"""Context Information:
{context}

Question: {query}

Answer the question based on the above context. Be concise and cite sources when relevant."""

        return prompt

    def create_structured_prompt(
        self,
        query: str,
        chunks: List[Dict[str, Any]],
    ) -> Dict[str, str]:
        """Create a structured prompt with separate system and user messages.

        Args:
            query: User's query
            chunks: List of chunk dictionaries

        Returns:
            Dictionary with 'prompt' and 'system_prompt' keys
        """
        # Build context from chunks
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get("source_domain", "Unknown")
            title = chunk.get("title", "Untitled")
            text = chunk.get("chunk_text", "")

            context_parts.append(
                f"[{i}] Source: {source}\n"
                f"Title: {title}\n"
                f"Content: {text}\n"
            )

        context = "\n".join(context_parts)

        user_prompt = f"""Context Information:
{context}

Question: {query}

Answer the question based on the above context. Be concise and cite sources when relevant."""

        return {
            "prompt": user_prompt,
            "system_prompt": self.system_prompt,
        }