# Base image with Python and CUDA support for the RTX 4050
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies (for DVC, Git LFS etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    git-lfs && \
    rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python packages
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code
COPY . .

# Pull DVC data
# Make sure you have configured your DVC remote
RUN dvc pull -f

# Expose the Streamlit port
EXPOSE 8501

# Command to run the Streamlit app
HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health
ENTRYPOINT ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
