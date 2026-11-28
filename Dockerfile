FROM python:3.12-slim

WORKDIR /app
# CPU-Variante von PyTorch (deutlich kleiner als die CUDA-Builds)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY backend ./backend
COPY frontend ./frontend
# Grundmodell und Beispielkorpus als Startwerte; werden beim ersten Start
# in die Volumes kopiert (siehe entrypoint)
COPY models ./seed/models
COPY data ./seed/data
COPY scripts ./scripts

ENV DATA_DIR=/app/data MODEL_DIR=/app/models PYTHONUNBUFFERED=1
EXPOSE 8000
CMD ["sh", "-c", "mkdir -p $DATA_DIR $MODEL_DIR && cp -n seed/models/* $MODEL_DIR/ 2>/dev/null; cp -n seed/data/* $DATA_DIR/ 2>/dev/null; cd backend && uvicorn app:app --host 0.0.0.0 --port 8000"]
