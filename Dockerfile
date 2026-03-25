FROM python:3.11-slim

WORKDIR /app

# Copy project files
COPY pyproject.toml .
COPY src/ src/
COPY .env.example .env

# Install the package
RUN pip install --no-cache-dir -e .

# Results and reports as volumes so data persists outside the container
VOLUME ["/app/results", "/app/reports"]

# Ollama runs on the host — point to host.docker.internal
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434

ENTRYPOINT ["lumina"]
CMD ["--help"]