# Security Policy

## Supported Versions

Security fixes apply to the latest commit on `master` and the most recent tagged release.

## Local Execution & Network Exposure

- **Web Chess Arena (`play.py`)**, **3D Engine Visualizer (`visualize_3d.py`)**, and the optional **Local-LLM Coach (`coach/`)** bind strictly to `127.0.0.1` (`localhost`) by default and do not open external network listeners unless explicitly configured.
- Binding to localhost alone does **not** stop browser CSRF. `play.py` therefore requires a per-process `X-Mahix-CSRF` token on state-changing requests, validates `Host`/`Origin`, and rejects non-JSON POST bodies.
- The Local-LLM Coach connects only to **loopback** OpenAI-compatible HTTP endpoints (such as Ollama, `llama-server`, or LM Studio) and does not transmit data to external cloud APIs. UNC/network folder paths are rejected for managed `llama-server` launch.
- Keep private deployment credentials, host IPs, and Google Drive folder IDs inside gitignored files (`configs/local_infra.json`) — never commit them to tracked files.

## Reporting a Vulnerability

If you discover a security issue (for example in the HTTP UI handlers, UCI parsing, or local LLM runtime management), please do **not** open a public issue with exploit details. Instead, use GitHub's **Private Vulnerability Reporting** ("Security" tab -> "Report a vulnerability") or contact the maintainer directly. Please include reproduction steps, affected component/version, and impact.
