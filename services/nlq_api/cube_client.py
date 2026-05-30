from __future__ import annotations

import json
import subprocess
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any

from .config import settings


@dataclass
class CubeExecutionResult:
    ok: bool
    payload: dict[str, Any]
    error: str | None = None


class CubeClient:
    def __init__(self, api_url: str | None = None, api_token: str | None = None, docker_container: str | None = None) -> None:
        self.api_url = api_url or settings.cube_api_url
        self.api_token = api_token if api_token is not None else settings.cube_api_token
        self.docker_container = docker_container or settings.cube_docker_container
        self.prefer_docker_exec = settings.cube_prefer_docker_exec

    def load(self, query: dict[str, Any]) -> CubeExecutionResult:
        url = f"{self.api_url}?query={urllib.parse.quote(json.dumps(query, ensure_ascii=False))}"
        if self.prefer_docker_exec:
            fallback = self._load_via_docker(url)
            if fallback.ok:
                return fallback
        headers = {"Content-Type": "application/json"}
        if self.api_token:
            headers["Authorization"] = self.api_token
        request = urllib.request.Request(url=url, headers=headers, method="GET")
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))
                return CubeExecutionResult(ok=True, payload=payload)
        except urllib.error.URLError as exc:
            fallback = self._load_via_docker(url)
            if fallback.ok:
                return fallback
            return CubeExecutionResult(ok=False, payload={}, error=f"http error: {exc}; docker fallback: {fallback.error}")
        except TimeoutError as exc:
            fallback = self._load_via_docker(url)
            if fallback.ok:
                return fallback
            return CubeExecutionResult(ok=False, payload={}, error=f"http timeout: {exc}; docker fallback: {fallback.error}")

    def _load_via_docker(self, url: str) -> CubeExecutionResult:
        script = (
            "fetch(process.argv[1])"
            ".then(r => r.text())"
            ".then(t => console.log(t))"
            ".catch(e => { console.error(String(e)); process.exit(1); })"
        )
        try:
            result = subprocess.run(
                ["docker", "exec", self.docker_container, "node", "-e", script, url],
                capture_output=True,
                check=False,
                timeout=40,
            )
        except Exception as exc:
            return CubeExecutionResult(ok=False, payload={}, error=str(exc))
        stdout = (result.stdout or b"").decode("utf-8", errors="replace").strip()
        stderr = (result.stderr or b"").decode("utf-8", errors="replace").strip()
        if result.returncode != 0:
            return CubeExecutionResult(ok=False, payload={}, error=stderr or stdout or f"docker exec failed with code {result.returncode}")
        try:
            payload = json.loads(stdout)
        except json.JSONDecodeError as exc:
            return CubeExecutionResult(ok=False, payload={}, error=f"invalid docker payload: {exc}; stdout={stdout[:500]}")
        return CubeExecutionResult(ok=True, payload=payload)
