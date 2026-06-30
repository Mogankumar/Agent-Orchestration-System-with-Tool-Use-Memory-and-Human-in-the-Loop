"""
tools/setup.py — Registers all tools into the global registry

WHY THIS IS A SEPARATE FILE FROM registry.py AND implementations.py:
  - registry.py     = the engine (how tools are stored, dispatched, rate-limited)
  - implementations.py = the functions (what tools actually do)
  - setup.py        = the wiring (connecting functions to the registry with metadata)

This separation means:
  - You can unit-test implementations without the registry
  - You can test the registry with mock implementations
  - You can add a new tool by adding ONE function and ONE registration here

HOW TO ADD A NEW TOOL:
  1. Write the function in implementations.py
  2. Add a register() call here with schema and permissions
  3. That's it — every agent that's in allowed_agents can now use it

JSON SCHEMA PRIMER (for input_schema):
  Each tool's input_schema follows JSON Schema format:
  {
    "type": "object",
    "properties": {
      "param_name": {"type": "string", "description": "What this param does"}
    },
    "required": ["param_name"]  ← which params are mandatory
  }
  This exact format is what Anthropic's API expects for tool definitions.
  Claude uses it to understand how to call tools correctly.
"""

from tools.registry import registry, ToolDefinition
from tools.implementations import (
    web_search,
    execute_code,
    file_read,
    file_write,
    db_query,
)


def register_all_tools() -> None:
    """
    Registers every tool in the system.
    Called once at application startup (in api/main.py).

    PERMISSION DESIGN RATIONALE:
    ┌─────────────────┬────────────┬─────────┬────────┬───────┐
    │ Tool            │ Researcher │ Analyst │ Writer │ Coder │
    ├─────────────────┼────────────┼─────────┼────────┼───────┤
    │ web_search      │     ✓      │         │   ✓    │       │
    │ execute_code    │            │    ✓    │        │   ✓   │
    │ file_read       │     ✓      │    ✓    │   ✓    │   ✓   │
    │ file_write      │            │    ✓    │   ✓    │   ✓   │
    │ db_query        │            │    ✓    │        │   ✓   │
    └─────────────────┴────────────┴─────────┴────────┴───────┘

    REASONING:
    - Researchers search the web and read files, but don't write or run code
    - Analysts query databases, run code, read/write files for data work
    - Writers search for facts, read reference files, write output files
    - Coders run code, query databases, read/write files
    - NOBODY gets all tools — least privilege principle
    """

    registry.register(ToolDefinition(
        name="web_search",
        description=(
            "Search the web for current information. Use for research, "
            "fact-finding, and gathering up-to-date data on any topic. "
            "Returns a list of results with titles, URLs, and snippets."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Be specific for better results.",
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum number of results to return (1-10).",
                    "default": 5,
                },
            },
            "required": ["query"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "results": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title":          {"type": "string"},
                            "url":            {"type": "string"},
                            "snippet":        {"type": "string"},
                            "published_date": {"type": "string"},
                        }
                    }
                },
                "result_count": {"type": "integer"},
            }
        },
        allowed_agents=["researcher", "writer"],
        rate_limit_per_minute=20,
        executor=web_search,
    ))

    registry.register(ToolDefinition(
        name="execute_code",
        description=(
            "Execute Python code in a sandboxed environment. Use for data analysis, "
            "calculations, data transformation, generating charts, or any computation. "
            "Returns stdout, stderr, and success status. Code must be self-contained."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": (
                        "Valid Python code to execute. Must be self-contained — "
                        "do not reference external files unless you've confirmed they exist. "
                        "Print results to stdout for them to be captured."
                    ),
                },
                "timeout_seconds": {
                    "type": "integer",
                    "description": "Max execution time in seconds (default: 10, max: 30).",
                    "default": 10,
                },
            },
            "required": ["code"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "success":        {"type": "boolean"},
                "stdout":         {"type": "string"},
                "stderr":         {"type": "string"},
                "return_code":    {"type": "integer"},
            }
        },
        allowed_agents=["analyst", "coder"],
        rate_limit_per_minute=10,
        executor=execute_code,
    ))

    registry.register(ToolDefinition(
        name="file_read",
        description=(
            "Read the contents of a file. Use to access reference documents, "
            "previously written outputs, or any file on the filesystem."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Absolute or relative path to the file to read.",
                },
            },
            "required": ["filepath"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "success":    {"type": "boolean"},
                "content":    {"type": "string"},
                "size_bytes": {"type": "integer"},
            }
        },
        allowed_agents=["researcher", "analyst", "writer", "coder"],
        rate_limit_per_minute=30,
        executor=file_read,
    ))

    registry.register(ToolDefinition(
        name="file_write",
        description=(
            "Write content to a file. Use to save analysis results, "
            "written content, generated code, or any output that needs to persist."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "filepath": {
                    "type": "string",
                    "description": "Path where the file should be written.",
                },
                "content": {
                    "type": "string",
                    "description": "The content to write to the file.",
                },
            },
            "required": ["filepath", "content"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "success":       {"type": "boolean"},
                "bytes_written": {"type": "integer"},
            }
        },
        allowed_agents=["analyst", "writer", "coder"],
        rate_limit_per_minute=20,
        executor=file_write,
    ))

    registry.register(ToolDefinition(
        name="db_query",
        description=(
            "Execute a READ-ONLY SQL query against a database. "
            "Use for fetching structured data, aggregations, or joins. "
            "Only SELECT statements are permitted."
        ),
        input_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "A valid SQL SELECT statement. Write operations are rejected.",
                },
                "database": {
                    "type": "string",
                    "description": "Database name to query (default: 'main').",
                    "default": "main",
                },
            },
            "required": ["query"],
        },
        output_schema={
            "type": "object",
            "properties": {
                "success":   {"type": "boolean"},
                "rows":      {"type": "array"},
                "row_count": {"type": "integer"},
                "columns":   {"type": "array"},
            }
        },
        allowed_agents=["analyst", "coder"],
        rate_limit_per_minute=15,
        executor=db_query,
    ))

    print(f"\n[Setup] Tool registry initialized with {len(registry._tools)} tools.")
    print(f"[Setup] {registry.summary()}\n")