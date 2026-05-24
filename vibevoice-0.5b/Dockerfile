# Use NVIDIA PyTorch container as recommended by VibeVoice docs
FROM nvcr.io/nvidia/pytorch:24.10-py3
ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y \
    libsndfile1 curl git ffmpeg && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone VibeVoice and install streaming TTS deps
RUN git clone https://github.com/microsoft/VibeVoice.git vibevoice-src && \
    cd vibevoice-src && \
    pip install -e ".[streamingtts]" --no-build-isolation

# Install API deps
RUN pip install fastapi "uvicorn[standard]" soundfile aiohttp

COPY api/server.py ./server.py

EXPOSE 8082
CMD ["python3", "-m", "uvicorn", "server:app", \
     "--host", "0.0.0.0", "--port", "8082", "--log-level", "info"]
