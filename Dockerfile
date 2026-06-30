# ─────────────────────────────────────────────────────────────────────────────
# Dockerfile — Agent Orchestration API
#
# WHY python:3.11-slim:
#   - Matches our Python 3.11+ requirement
#   - slim = smaller image (no dev tools, docs, etc.)
#   - Saves ~400MB vs the full python image
# ─────────────────────────────────────────────────────────────────────────────

FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system dependencies
# gcc needed for some Python packages (psycopg2-binary avoids this but just in case)
RUN apt-get update && apt-get install -y \
    gcc \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first (Docker layer caching)
# If requirements.txt doesn't change, this layer is cached
# and pip install doesn't re-run on every code change
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Create directory for ChromaDB data
RUN mkdir -p /chroma_data

# Expose API port
EXPOSE 8000

# Health check — Docker uses this to know when the container is ready
HEALTHCHECK --interval=10s --timeout=5s --start-period=30s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Default command
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]