FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_SERVER_ADDRESS=0.0.0.0 \
    STREAMLIT_SERVER_PORT=8501

WORKDIR /app

COPY interface/requirements.txt ./interface/requirements.txt
RUN pip install --no-cache-dir -r interface/requirements.txt

COPY interface/ ./interface/
COPY evaluation/ ./evaluation/
COPY results/ ./results/

EXPOSE 8501

CMD ["streamlit", "run", "interface/app.py"]
