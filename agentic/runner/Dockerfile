# The runner image: Harbor's side of a try. It takes the work off the queue, grades the try and
# saves it to S3. It is the only image that holds the answer key. It also runs the vLLM weight-sync sidecar.
FROM public.ecr.aws/docker/library/python:3.12-slim
RUN pip install --no-cache-dir "boto3==1.40.0"
COPY agentic/runner/fetch.py agentic/runner/verify.py agentic/runner/collect.py agentic/runner/vllm_sync.py /app/
COPY agentic/tasks/instructions.json agentic/tasks/ground_truth.json /app/
WORKDIR /app
ENV PYTHONUNBUFFERED=1
