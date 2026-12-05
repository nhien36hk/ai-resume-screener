# Bước 1: build giao diện React thành file tĩnh (chạy theo chip máy build, kết quả giống nhau cho mọi máy)
FROM --platform=$BUILDPLATFORM node:22-bookworm-slim@sha256:be979e5523c76fa4d5ca4ebd3099078f220aa47ec39c48ad5b5df9314debd6eb AS frontend
WORKDIR /fe
COPY web/frontend/package.json web/frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY web/frontend/ ./
RUN npm run build

# Bước 2: backend FastAPI + mô hình, phục vụ luôn giao diện ở cổng 8000
FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
WORKDIR /app
COPY requirements-web.txt .
RUN pip install -r requirements-web.txt
COPY src/ src/
COPY web/ web/
COPY --from=frontend /fe/dist web/frontend/dist
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=180s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health')"
# Báo lỗi tiếng Việt dễ hiểu nếu quên chép thư mục artifacts
CMD ["sh", "-c", "if [ ! -f artifacts/results/jd/seed4/e5.json ] || [ ! -f artifacts/models/e5_finetuned/jd/seed4/model.safetensors ]; then echo '>>> LOI: Chua co thu muc artifacts dung cho. Xem muc 2 trong HUONG_DAN_CHAY.md'; sleep 30; exit 1; fi; exec uvicorn web.backend.main:app --host 0.0.0.0 --port 8000"]
