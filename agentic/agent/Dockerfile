# The agent harness image: the thin loop, an OpenAI-compatible client and an MCP client.
# It holds no task data: the instruction arrives in /logs/task.json.
FROM public.ecr.aws/docker/library/python:3.12-slim
RUN pip install --no-cache-dir "mcp==1.30.0" "openai==3.72.0"
COPY agentic/agent/agent.py /app/agent.py
ENV PYTHONUNBUFFERED=1
CMD ["python", "/app/agent.py"]
