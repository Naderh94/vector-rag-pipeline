"""LLM-based response generation."""

from __future__ import annotations

from typing import Optional


class ResponseGenerator:
    """Generate responses using retrieved context and an LLM."""

    def __init__(self, system_prompt: str, model: str = "gpt-4o-mini", temperature: float = 0.1):
        self.system_prompt = system_prompt
        self.model = model
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        """Lazy-init the OpenAI client."""
        if self._client is None:
            from openai import OpenAI
            self._client = OpenAI()
        return self._client

    def generate(self, query: str, context: str) -> str:
        """Generate a response given the query and retrieved context."""
        prompt = self._build_prompt(query, context)
        client = self._get_client()

        response = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            temperature=self.temperature,
        )

        return response.choices[0].message.content or "No response generated."

    def generate_no_llm(self, query: str, context: str) -> str:
        """Fallback response generation without an LLM (for testing/offline)."""
        if not context or context == "No relevant context found.":
            return f"I don't have enough context to answer: {query}"
        return f"Based on the retrieved context:\n\n{context}\n\nThis addresses your query about: {query}"

    def _build_prompt(self, query: str, context: str) -> str:
        return f"""Context:
{context}

Question: {query}

Answer:"""
