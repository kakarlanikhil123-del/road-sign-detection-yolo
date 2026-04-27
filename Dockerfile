FROM python:3.10-slim

WORKDIR /app

# Install system dependencies (fixed - removed obsolete libgl1-mesa-glx)
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create output directories
RUN mkdir -p outputs/predictions outputs/eval models

EXPOSE 7860

ENV MODEL_PATH=yolov8s-best.pt
ENV CONF_THRESHOLD=0.25
ENV IOU_THRESHOLD=0.45

CMD ["python", "app.py"]