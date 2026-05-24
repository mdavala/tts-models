FROM nvidia/cuda:12.8.0-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    python3.11 python3.11-dev python3-pip \
    ffmpeg libsndfile1 curl git wget && \
    update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1 && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip
RUN pip3 install torch==2.8.0+cu128 torchaudio==2.8.0+cu128 \
    --extra-index-url https://download.pytorch.org/whl/cu128
RUN pip3 install omnivoice fastapi "uvicorn[standard]" soundfile numpy

WORKDIR /app
COPY api/server.py ./server.py
EXPOSE 8081
CMD ["python3", "-m", "uvicorn", "server:app", \
     "--host", "0.0.0.0", "--port", "8081", "--log-level", "info"]
