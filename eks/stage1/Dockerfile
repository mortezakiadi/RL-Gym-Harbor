# The Stage 1 image: the lab's gym + tiny policy + runner, plus the two
# entrypoints (one trial, and the GRPO controller). Small on purpose:
# image pull time becomes sandbox cold-start time.
# Build from the repo root:
#   docker build -f eks/stage1/Dockerfile -t mini-gym:v1 .
FROM python:3.12-slim
RUN pip install --no-cache-dir numpy==2.3.5 boto3==1.40.0 kubernetes==33.1.0 pyyaml==6.0.2
WORKDIR /app
COPY lab/part1/ /app/lab/
COPY eks/stage1/trial_entrypoint.py eks/stage1/grpo_controller.py /app/
COPY eks/stage1/manifests/trial-job.yaml /app/manifests/trial-job.yaml
ENV PYTHONUNBUFFERED=1
