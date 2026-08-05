"""
Generic HTTP API-call tool used by AI agents.

Thin wrapper around `requests` (already in requirements.txt) for simple
GET/POST calls to external APIs. No auth/header handling beyond what's
passed in explicitly -- an agent needing an authenticated API should be
given credentials deliberately, not assume this tool has any.
"""
from __future__ import annotations

from typing import Any, Dict, Optional

import requests


class ApiCallTool:

    def __init__(self, timeout_seconds: int = 10):
        self.timeout_seconds = timeout_seconds

    def get(self, url: str, params: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response = requests.get(url, params=params, timeout=self.timeout_seconds)
        return self._to_result(response)

    def post(self, url: str, json: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        response = requests.post(url, json=json, timeout=self.timeout_seconds)
        return self._to_result(response)

    @staticmethod
    def _to_result(response: "requests.Response") -> Dict[str, Any]:
        try:
            body: Any = response.json()
        except ValueError:
            body = response.text[:2000]
        return {"status_code": response.status_code, "body": body}
