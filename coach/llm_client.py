# Copyright (C) 2026 Amirhossein Haddadi
# SPDX-License-Identifier: GPL-3.0-only
"""Zero-dependency OpenAI-compatible & Ollama HTTP client for local open-weight LLMs."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, Iterator, List, Optional

from .config import CoachConfig

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def strip_thinking_tags(text: str) -> str:
    """Removes <think>...</think> reasoning blocks emitted by thinking models such as Qwen3."""
    if not text:
        return ""
    cleaned = _THINK_BLOCK_RE.sub("", text)
    # Handle truncated unclosed <think> if max_tokens cut off mid-thought
    if "<think>" in cleaned.lower():
        idx = cleaned.lower().find("<think>")
        cleaned = cleaned[:idx]
    return cleaned.strip()


def _model_matches(configured: str, available: List[str]) -> bool:
    if not configured or not available:
        return False
    target = configured.strip().lower()
    for candidate in available:
        c = candidate.strip().lower()
        if c == target or c.startswith(target + ":") or c.startswith(target + "-"):
            return True
        # e.g., configured "qwen3:8b" matching "qwen3:8b-q4_K_M"
        if ":" in target and c.startswith(target):
            return True
    return False


class LocalLLMClient:
    """Lightweight stdlib HTTP client for local OpenAI-compatible servers (Ollama, llama.cpp, LM Studio)."""

    def __init__(self, config: CoachConfig):
        self.config = config

    def _headers(self) -> Dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def _http_json(
        self,
        url: str,
        method: str = "GET",
        payload: Optional[Dict[str, Any]] = None,
        timeout: float = 5.0,
    ) -> Dict[str, Any]:
        data = json.dumps(payload).encode("utf-8") if payload is not None else None
        req = urllib.request.Request(url, data=data, headers=self._headers(), method=method)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {}

    def check_health(self, timeout_sec: float = 2.5) -> Dict[str, Any]:
        from .config import is_loopback_base_url

        base = (self.config.base_url or "http://127.0.0.1:11434/v1").rstrip("/")
        model = (self.config.model or "").strip()
        available_models: List[str] = []
        connected = False
        err_msg: Optional[str] = None

        if not is_loopback_base_url(base):
            return {
                "connected": False,
                "base_url": base,
                "model": model,
                "model_found": False,
                "available_models": [],
                "error": "Coach LLM URL must target loopback (127.0.0.1 / localhost / ::1).",
                "setup_hint": "Set a local OpenAI-compatible endpoint such as http://127.0.0.1:11434/v1.",
            }

        # 1. Try OpenAI-compatible GET /models
        try:
            body = self._http_json(f"{base}/models", method="GET", timeout=timeout_sec)
            connected = True
            items = body.get("data") or []
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict) and item.get("id"):
                        available_models.append(str(item["id"]))
        except urllib.error.HTTPError as exc:
            err_msg = f"HTTP {exc.code}: {exc.reason}"
        except urllib.error.URLError as exc:
            err_msg = f"Server unreachable ({exc.reason})"
        except Exception as exc:
            err_msg = str(exc)

        # 2. Fallback to Ollama native /api/tags if OpenAI /models failed or returned empty
        parsed = urllib.parse.urlparse(base)
        origin = f"{parsed.scheme}://{parsed.netloc}" if parsed.scheme and parsed.netloc else ""
        if origin and (not connected or not available_models) and (
            ":11434" in origin or self.config.backend_preset == "ollama"
        ):
            try:
                tags_body = self._http_json(f"{origin}/api/tags", method="GET", timeout=timeout_sec)
                connected = True
                err_msg = None
                for m in tags_body.get("models") or []:
                    if isinstance(m, dict) and m.get("name"):
                        name = str(m["name"])
                        if name not in available_models:
                            available_models.append(name)
            except Exception as exc:
                if not connected and not err_msg:
                    err_msg = str(exc)

        model_found = _model_matches(model, available_models)
        if connected:
            if not available_models:
                setup_hint = (
                    f"Connected to {base}, but no models are listed yet. "
                    f"Pull an Apache-2.0 model such as: ollama pull {model or 'qwen3:8b'}"
                )
            elif not model_found:
                setup_hint = (
                    f"Model '{model}' was not found on the server. "
                    f"Select an available model or run: ollama pull {model}"
                )
            else:
                setup_hint = f"Ready with {model}."
        else:
            setup_hint = (
                "No local LLM server detected. Offline Engine Facts still work; "
                "for natural-language coaching, start Ollama (ollama serve) or llama-server on port 8081."
            )

        return {
            "connected": connected,
            "base_url": base,
            "model": model,
            "model_found": model_found,
            "available_models": available_models,
            "error": err_msg,
            "setup_hint": setup_hint,
        }

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        from .config import is_loopback_base_url

        base = (self.config.base_url or "http://127.0.0.1:11434/v1").rstrip("/")
        if not is_loopback_base_url(base):
            return {
                "ok": False,
                "error": "Coach LLM URL must target loopback (127.0.0.1 / localhost / ::1).",
                "text": "",
                "model": self.config.model,
                "latency_ms": 0,
            }
        url = f"{base}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(self.config.temperature if temperature is None else temperature),
            "max_tokens": int(self.config.max_tokens if max_tokens is None else max_tokens),
            "stream": False,
        }

        t0 = time.perf_counter()
        try:
            resp = self._http_json(
                url,
                method="POST",
                payload=payload,
                timeout=float(self.config.timeout_sec),
            )
            latency_ms = int((time.perf_counter() - t0) * 1000)
            choices = resp.get("choices") or []
            if not choices:
                return {
                    "ok": False,
                    "text": "",
                    "error": "Local LLM returned no choices.",
                    "latency_ms": latency_ms,
                }
            msg = choices[0].get("message") or {}
            raw_content = msg.get("content")
            if raw_content is None:
                raw_content = choices[0].get("text") or ""
            cleaned = strip_thinking_tags(str(raw_content))
            if not cleaned:
                return {
                    "ok": False,
                    "text": "",
                    "error": "Local LLM returned an empty response.",
                    "latency_ms": latency_ms,
                }
            return {
                "ok": True,
                "text": cleaned,
                "model": resp.get("model") or self.config.model,
                "latency_ms": latency_ms,
                "usage": resp.get("usage"),
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            return {
                "ok": False,
                "text": "",
                "error": f"LLM HTTP {exc.code}: {detail or exc.reason}",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except urllib.error.URLError as exc:
            return {
                "ok": False,
                "text": "",
                "error": f"LLM server unreachable: {exc.reason}",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except TimeoutError:
            return {
                "ok": False,
                "text": "",
                "error": "Local LLM request timed out.",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as exc:
            return {
                "ok": False,
                "text": "",
                "error": str(exc),
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }

    def generate_stream(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Iterator[Dict[str, Any]]:
        """Streams OpenAI-compatible SSE token chunks while stripping <think>...</think> blocks."""
        from .config import is_loopback_base_url

        base = (self.config.base_url or "http://127.0.0.1:11434/v1").rstrip("/")
        if not is_loopback_base_url(base):
            yield {
                "event": "error",
                "error": "Coach LLM URL must target loopback (127.0.0.1 / localhost / ::1).",
            }
            return
        url = f"{base}/chat/completions"
        payload = {
            "model": self.config.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": float(self.config.temperature if temperature is None else temperature),
            "max_tokens": int(self.config.max_tokens if max_tokens is None else max_tokens),
            "stream": True,
        }
        headers = self._headers()
        headers["Accept"] = "text/event-stream"
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        t0 = time.perf_counter()
        raw_parts: List[str] = []
        buf = ""
        in_think = False
        saw_visible_text = False
        model_name = self.config.model

        def _flush_visible(final: bool = False) -> Optional[str]:
            nonlocal buf, in_think, saw_visible_text
            out_chunks: List[str] = []
            while buf:
                if in_think:
                    m_end = re.search(r"</think>", buf, re.IGNORECASE)
                    if m_end:
                        buf = buf[m_end.end():]
                        in_think = False
                    elif not final and len(buf) > 8:
                        buf = buf[-8:]
                        break
                    else:
                        if final:
                            buf = ""
                        break
                else:
                    m_start = re.search(r"<think>", buf, re.IGNORECASE)
                    if m_start:
                        if m_start.start() > 0:
                            out_chunks.append(buf[:m_start.start()])
                        buf = buf[m_start.end():]
                        in_think = True
                    else:
                        if not final:
                            # Hold back trailing partial `<think>` prefix if present at buffer end
                            lt_idx = buf.rfind("<")
                            if lt_idx != -1 and "<think>".startswith(buf[lt_idx:].lower()):
                                if lt_idx > 0:
                                    out_chunks.append(buf[:lt_idx])
                                    buf = buf[lt_idx:]
                                break
                        out_chunks.append(buf)
                        buf = ""
                        break

            text = "".join(out_chunks)
            if not saw_visible_text and text:
                text = text.lstrip()
            if text:
                saw_visible_text = True
                return text
            return None

        try:
            with urllib.request.urlopen(req, timeout=float(self.config.timeout_sec)) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if payload_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(payload_str)
                    except Exception:
                        continue
                    if isinstance(chunk, dict) and chunk.get("model"):
                        model_name = str(chunk["model"])
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] or {}
                    delta = choice.get("delta") or {}
                    tok = delta.get("content")
                    if tok is None:
                        msg = choice.get("message") or {}
                        tok = msg.get("content")
                    if tok is None:
                        tok = choice.get("text")
                    if not tok:
                        continue
                    tok_s = str(tok)
                    raw_parts.append(tok_s)
                    buf += tok_s
                    vis = _flush_visible(final=False)
                    if vis:
                        yield {"event": "delta", "token": vis}

            tail = _flush_visible(final=True)
            if tail:
                yield {"event": "delta", "token": tail}

            latency_ms = int((time.perf_counter() - t0) * 1000)
            cleaned = strip_thinking_tags("".join(raw_parts))
            if not cleaned:
                yield {
                    "event": "error",
                    "ok": False,
                    "error": "Local LLM returned an empty response.",
                    "latency_ms": latency_ms,
                }
                return
            yield {
                "event": "done",
                "ok": True,
                "text": cleaned,
                "model": model_name,
                "latency_ms": latency_ms,
                "error": None,
            }
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf-8", errors="replace")[:200]
            except Exception:
                pass
            yield {
                "event": "error",
                "ok": False,
                "error": f"LLM HTTP {exc.code}: {detail or exc.reason}",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except urllib.error.URLError as exc:
            yield {
                "event": "error",
                "ok": False,
                "error": f"LLM server unreachable: {exc.reason}",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except TimeoutError:
            yield {
                "event": "error",
                "ok": False,
                "error": "Local LLM request timed out.",
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
        except Exception as exc:
            yield {
                "event": "error",
                "ok": False,
                "error": str(exc),
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
