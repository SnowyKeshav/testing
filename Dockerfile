# Dockerfile - builds streamlit app container (small)
FROM python:3.10-slim

# Basic deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential ca-certificates && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Install python libs
RUN pip install --no-cache-dir -r requirements.txt

# Expose Streamlit port
EXPOSE 7860

ENV PYTHONUNBUFFERED=1

# Run streamlit. Use port 7860 (we'll reverse proxy to 80/443)
CMD ["bash","-lc","streamlit", "run", "app.py", "--server.port=7860", "--server.address=0.0.0.0"]
