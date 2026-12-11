FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY catscaler ./catscaler
COPY configs ./configs
EXPOSE 8080
ENTRYPOINT ["python", "-m", "catscaler.service"]
