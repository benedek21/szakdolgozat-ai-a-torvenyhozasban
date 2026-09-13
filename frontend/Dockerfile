FROM python:3.11-slim

WORKDIR /app

# Rendszer szintű függőségek a psycopg2 és a PyTorch miatt
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Streamlit szerver inditása
CMD ["streamlit", "run", "app.py", "--server.address", "0.0.0.0"]