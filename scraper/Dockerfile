# Default image
FROM python:3.11.18-slim-trixie@sha256:07d4824036af339fa1b6ef769cc99d9c10a141769538b52b3b597c84f7a7b535

# Munkakönyvtár beállítása a konténeren belül
WORKDIR /app

# rendszerszintű függőségek telepítése
RUN apt-get update && apt-get install -y \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

# Függőségek másolása és telepítése
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# A kód másolása
COPY . .

# Alapértelmezett parancs (elindítja a scrapert)
CMD ["python", "main.py"]