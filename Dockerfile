# Reviewer dashboard on CPU, self-contained (no data, no Hugging Face downloads at run time).
#   python -m src.app.export                  # writes deploy/bundle from the trained runs
#   docker build -t complaint-triage .
#   docker run --rm -p 7860:7860 complaint-triage        # http://localhost:7860
# For a smaller, faster image: python -m src.app.export --system single
FROM python:3.14-slim

WORKDIR /app
ENV PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PIP_DISABLE_PIP_VERSION_CHECK=1

COPY requirements.txt requirements-gpu.txt requirements-app.txt ./
RUN pip install --no-cache-dir torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r requirements-app.txt

COPY configs/ configs/
COPY src/ src/
COPY deploy/bundle/ deploy/bundle/

EXPOSE 7860
CMD ["python", "-m", "src.app.dashboard", "--bundle", "deploy/bundle", "--host", "0.0.0.0", "--port", "7860"]