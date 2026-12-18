FROM node:22-slim AS web-build
WORKDIR /web
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY backend ./backend
RUN pip install --no-cache-dir -e ".[onnx]"
COPY --from=web-build /web/dist ./frontend/dist

EXPOSE 8780
ENV MICROSEARCH_DATA_DIR=/app/data
CMD ["uvicorn", "microsearch.main:app", "--host", "0.0.0.0", "--port", "8780"]
