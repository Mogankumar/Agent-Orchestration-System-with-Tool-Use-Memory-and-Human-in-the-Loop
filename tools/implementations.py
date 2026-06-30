"""
tools/implementations.py — Concrete Tool Implementations

WHY SEPARATE FROM THE REGISTRY:
The registry is infrastructure (routing, permissions, logging).
The implementations are business logic (what actually happens).
Keeping them separate means you can:
  - Swap a web search provider without touching the registry
  - Test implementations in isolation without the registry
  - Mock implementations in tests without changing production code

SANDBOXING CONCEPT (code_executor):
The code execution tool is the most dangerous one. User-influenced code
running without restrictions could delete files, make network calls, or
consume unlimited resources. We use subprocess with:
  - A timeout (kills runaway loops)
  - No network access (in production: Docker with --network=none)
  - Captured stdout/stderr (agent sees output, not your terminal)

In production you'd use Docker-in-Docker or a service like E2B.
For Phase 1, subprocess with timeout is sufficient to demonstrate the concept.
"""

import subprocess
import sys
import json
import time
import textwrap
from typing import Any


# ─────────────────────────────────────────────
# WEB SEARCH TOOL
# ─────────────────────────────────────────────

def web_search(query: str, max_results: int = 5) -> dict:
    """
    Simulates a web search. In production, replace with:
      - Tavily API (best for AI agents, returns structured results)
      - Serper API (Google results via API)
      - Bing Search API

    WHY WE MOCK IT IN PHASE 1:
    We want to test the agent orchestration logic without paying per
    search call during development. The mock returns realistic structure
    so agents process it correctly when we swap in the real API.

    RETURN STRUCTURE:
    We return a consistent dict structure regardless of the underlying
    provider. This is the adapter pattern — agents code against our
    interface, not the provider's interface. Switching providers later
    requires changing only THIS function, not every agent that uses it.
    """
    print(f"[WebSearch] Searching for: '{query}'")

    # TODO: Replace with real API call:
    # import tavily
    # client = tavily.TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
    # results = client.search(query, max_results=max_results)

    # Mock response with realistic structure
    mock_results = [
        {
            "title": f"Result {i+1} for: {query}",
            "url": f"https://example.com/result-{i+1}",
            "snippet": f"This is a relevant snippet about {query}. "
                       f"It contains useful information for the research task.",
            "published_date": "2024-01-15",
        }
        for i in range(min(max_results, 3))
    ]

    return {
        "query": query,
        "results": mock_results,
        "result_count": len(mock_results),
        "search_timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
    }


# ─────────────────────────────────────────────
# CODE EXECUTOR TOOL
# ─────────────────────────────────────────────

def execute_code(code: str, timeout_seconds: int = 10) -> dict:
    """
    Executes Python code in a subprocess with a timeout.

    SECURITY MODEL:
    Running arbitrary code is inherently risky. Our defenses here:
      1. subprocess isolation — code runs in a separate process, not our main one
      2. timeout — kills the process if it runs too long (prevents infinite loops)
      3. captured I/O — we see output without it affecting our process
      4. (Production) Docker container with no network, limited CPU/memory

    WHY WE CAPTURE BOTH STDOUT AND STDERR:
    Agents need to see errors to debug their code. If we only returned stdout,
    a SyntaxError would silently produce empty output, and the agent wouldn't
    know why. With stderr captured, the agent sees the traceback and can fix it.

    WHY timeout=10 AS DEFAULT:
    Most useful data analysis code runs in under 2 seconds. If code takes
    longer than 10 seconds, it's almost certainly an infinite loop or doing
    something it shouldn't (like making network requests). Fail fast.
    """
    print(f"[CodeExecutor] Executing code ({len(code)} chars, timeout={timeout_seconds}s)")

    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )

        success = result.returncode == 0
        return {
            "success": success,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "return_code": result.returncode,
            "execution_note": "Code executed successfully" if success else "Code execution failed",
        }

    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "stdout": "",
            "stderr": f"Execution timed out after {timeout_seconds} seconds",
            "return_code": -1,
            "execution_note": "TIMEOUT — code took too long to execute",
        }
    except Exception as e:
        return {
            "success": False,
            "stdout": "",
            "stderr": str(e),
            "return_code": -1,
            "execution_note": f"Execution failed with exception: {type(e).__name__}",
        }


# ─────────────────────────────────────────────
# FILE READ/WRITE TOOL
# ─────────────────────────────────────────────

def file_read(filepath: str) -> dict:
    """
    Reads a file and returns its contents.

    SAFETY NOTE:
    In production, restrict filepath to a sandboxed directory using
    pathlib.Path.resolve() and checking it starts with ALLOWED_BASE_DIR.
    This prevents path traversal attacks (../../etc/passwd).
    """
    print(f"[FileRW] Reading file: {filepath}")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            content = f.read()
        return {
            "success": True,
            "filepath": filepath,
            "content": content,
            "size_bytes": len(content.encode("utf-8")),
        }
    except FileNotFoundError:
        return {"success": False, "error": f"File not found: {filepath}"}
    except Exception as e:
        return {"success": False, "error": str(e)}


def file_write(filepath: str, content: str) -> dict:
    """
    Writes content to a file.
    Agents use this to persist intermediate results and final outputs.
    """
    print(f"[FileRW] Writing file: {filepath} ({len(content)} chars)")
    try:
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        return {
            "success": True,
            "filepath": filepath,
            "bytes_written": len(content.encode("utf-8")),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


# ─────────────────────────────────────────────
# DATABASE QUERY TOOL (MOCK)
# ─────────────────────────────────────────────

def db_query(query: str, database: str = "main") -> dict:
    """
    Executes a read-only database query.

    WHY READ-ONLY:
    Agents should NEVER be able to modify the database directly. Any write
    operations that agents need should go through explicit, audited API
    endpoints — not raw SQL. This is a fundamental security principle:
    principle of least privilege applied to database access.

    In production: use a read-only database user, or a query validation
    layer that rejects any non-SELECT statements before execution.
    """
    print(f"[DBQuery] Executing query on '{database}': {query[:60]}...")

    # Mock: return structured data that looks like real query results
    mock_data = [
        {"id": 1, "name": "Record A", "value": 42.5, "category": "alpha"},
        {"id": 2, "name": "Record B", "value": 17.3, "category": "beta"},
        {"id": 3, "name": "Record C", "value": 98.1, "category": "alpha"},
    ]

    return {
        "success": True,
        "query": query,
        "database": database,
        "rows": mock_data,
        "row_count": len(mock_data),
        "columns": list(mock_data[0].keys()) if mock_data else [],
    }