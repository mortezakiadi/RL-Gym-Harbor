# The runner image: Harbor's side of a trial. It fetches the work, grades it,
# and collects it. It is the ONLY image that holds the answer key.
# The same image also runs the orchestrator (queue filler) and the metrics exporter.
FROM python:3.12-slim
RUN pip install --no-cache-dir "boto3==1.40.0" "prometheus-client==0.27.0"
COPY runner/fetch.py runner/verify.py runner/collect.py runner/exporter.py runner/vllm_sync.py orchestrator/submit_suite.py /app/
COPY tasks/instructions.json tasks/ground_truth.json /app/
WORKDIR /app
ENV PYTHONUNBUFFERED=1
