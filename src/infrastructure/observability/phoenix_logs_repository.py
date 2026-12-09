import logging
import os
from datetime import datetime, timezone, timedelta
from typing import Any

import requests


logger = logging.getLogger(__name__)


class InvalidPhoenixResponse(ValueError):
    """Phoenix returned an invalid REST envelope or record."""


class PhoenixLogsRepository:
    """
    Reads spans from Phoenix REST API so downstream quality analysis can use
    actual logged input/output pairs.
    """

    def __init__(self) -> None:
        self.base_url = os.getenv("PHOENIX_API_URL", "http://localhost:16006").rstrip("/")
        self.timeout_seconds = float(os.getenv("PHOENIX_API_TIMEOUT_SEC", "3.0"))
        self.project_identifier = os.getenv("PHOENIX_PROJECT_IDENTIFIER", "").strip()

    def _get_page(self, path: str, params: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        response = requests.get(f"{self.base_url}{path}", params=params, timeout=self.timeout_seconds)
        response.raise_for_status()
        try:
            payload = response.json()
        except ValueError as error:
            raise InvalidPhoenixResponse("Phoenix returned malformed JSON") from error
        if not isinstance(payload, dict) or not isinstance(payload.get("data"), list):
            raise InvalidPhoenixResponse("Phoenix response requires a data array")
        rows = payload["data"]
        if any(not isinstance(row, dict) for row in rows):
            raise InvalidPhoenixResponse("Phoenix response rows must be objects")
        cursor = payload.get("next_cursor")
        if cursor is not None and not isinstance(cursor, str):
            raise InvalidPhoenixResponse("Phoenix cursor must be text or null")
        return rows, (cursor.strip() or None) if cursor is not None else None

    def _resolve_project_identifier(self) -> str | None:
        if self.project_identifier:
            return self.project_identifier
        try:
            rows, _ = self._get_page("/v1/projects", {"limit": 1})
            if rows:
                identifier = rows[0].get("id")
                if not isinstance(identifier, (str, int)) or isinstance(identifier, bool) or not str(identifier).strip():
                    raise InvalidPhoenixResponse("Phoenix project requires an identifier")
                self.project_identifier = str(identifier).strip()
                return self.project_identifier
        except InvalidPhoenixResponse:
            logger.warning("Invalid Phoenix project response", exc_info=True)
        except requests.RequestException:
            logger.warning("Phoenix project request failed", exc_info=True)
        return None

    @staticmethod
    def _default_start_time() -> str:
        return (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat()

    def get_spans_by_request_ids(
        self,
        request_ids: set[str],
        start_time: str | None = None,
        limit: int = 300,
        max_pages: int = 6,
    ) -> dict[str, dict[str, Any]]:
        if not request_ids:
            return {}
        project_id = self._resolve_project_identifier()
        if not project_id:
            return {}

        found: dict[str, dict[str, Any]] = {}
        cursor: str | None = None
        start_time = start_time or self._default_start_time()
        safe_limit = max(1, min(limit, 1000))

        for _ in range(max_pages):
            params: dict[str, Any] = {
                "limit": safe_limit,
                "start_time": start_time,
                "name": "yaguarete.chat_completion",
            }
            if cursor:
                params["cursor"] = cursor
            try:
                rows, cursor = self._get_page(f"/v1/projects/{project_id}/spans", params)
                for row in rows:
                    attributes = row.get("attributes", {})
                    if not isinstance(attributes, dict):
                        raise InvalidPhoenixResponse("Phoenix span attributes must be an object")
                    request_id = attributes.get("yaguarete.request_id")
                    if request_id is not None and not isinstance(request_id, str):
                        raise InvalidPhoenixResponse("Phoenix span request ID must be text")
                    if request_id and request_id.strip() in request_ids:
                        found[request_id.strip()] = row
            except InvalidPhoenixResponse:
                logger.warning("Invalid Phoenix spans response", exc_info=True)
                break
            except requests.RequestException:
                logger.warning("Phoenix spans request failed", exc_info=True)
                break
            if not rows or len(found) == len(request_ids):
                break
            if not cursor:
                break

        return found
