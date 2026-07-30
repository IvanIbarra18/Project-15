"""
Web search tool used by AI agents.
"""

from __future__ import annotations

import json
import os

import serpapi


class WebSearchTool:
    """
    Generic web search interface.
    """

    def __init__(self) -> None:
        api_key = os.getenv("SERPAPI_API_KEY")

        if not api_key:
            raise RuntimeError("SERPAPI_API_KEY is not configured.")

        self.client = serpapi.Client(api_key=api_key)

    def search(
        self,
        query: str,
        num_results: int = 5,
    ) -> list[dict]:
        """
        Perform a Google search and return simplified results.
        """

        response = self.client.search({
            "engine": "google",
            "q": query,
            "num": num_results,
        })

        results = []

        for item in response.get("organic_results", []):

            results.append({
                "title": item.get("title"),
                "url": item.get("link"),
                "snippet": item.get("snippet"),
            })

        return results