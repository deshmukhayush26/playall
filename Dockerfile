# PlayAll dashboard: runs app.py on port 8501.
#   docker build -t playall-dashboard .
#   docker run -p 8501:8501 playall-dashboard
# Section ③ (Location lookup) also needs requirements-pipelines.txt and data/raw (1.3 GB); see START_HERE.md.
FROM python:3.14-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')"
CMD ["sh", "-c", "streamlit run app.py --server.headless true --server.address 0.0.0.0 --server.port ${PORT:-8501} --browser.gatherUsageStats false"]
