# CiteLume - container for Hugging Face Spaces (Docker SDK) or any Docker host.
# Stage 1: build the React UI
FROM node:20-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Python API that also serves the built UI
FROM python:3.12-slim
# DejaVu fonts let the PDF export print Greek letters, symbols and accented names
RUN apt-get update && apt-get install -y --no-install-recommends fonts-dejavu-core && rm -rf /var/lib/apt/lists/*
# Hugging Face Spaces run containers as user 1000
RUN useradd -m -u 1000 user
WORKDIR /app
COPY backend/requirements.txt backend/requirements-nlp.txt backend/
RUN pip install --no-cache-dir -r backend/requirements.txt
# Typed concepts for searches planned without a language model (protocol 2.10): CPU-only PyTorch, GLiNER-BioMed
# fetched at build time so the container never downloads it while serving
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r backend/requirements-nlp.txt
ENV HF_HOME=/app/.hf CITELUME_TYPED_CONCEPTS=1
RUN python -c "from gliner import GLiNER; GLiNER.from_pretrained('Ihor/gliner-biomed-base-v1.0', revision='146c133ff9da643f738f9817bc38cee479cebe8c')" \
    && python -c "import wordfreq; wordfreq.zipf_frequency('test', 'en')"
COPY --chown=user backend/ backend/
COPY --chown=user --from=ui /ui/dist frontend/dist
RUN mkdir -p backend/.cache && chown -R user /app
USER user
ENV PYTHONUNBUFFERED=1 PORT=7860 HF_HUB_OFFLINE=1
WORKDIR /app/backend
EXPOSE 7860
CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT}"]
