FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY pyproject.toml README.md streamlit_app.py ./
COPY src ./src
COPY data ./data

RUN pip install --upgrade pip && pip install .

EXPOSE 8501 8000

# Default entrypoint runs the Streamlit SaaS UI.
# To run the FastAPI REST service instead:
#   docker run -p 8000:8000 <image> uvicorn api.main:app --host 0.0.0.0 --port 8000
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
