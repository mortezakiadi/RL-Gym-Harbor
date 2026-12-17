# The agent image: the thin loop, an OpenAI-compatible client and an MCP client.
# It holds no task data at all: the instruction arrives in /logs/task.json.
FROM python:3.12-slim
RUN pip install --no-cache-dir "mcp==1.30.0" "openai==3.72.0"
COPY agent/agent.py /app/agent.py
ENV PYTHONUNBUFFERED=1
CMD ["python", "/app/agent.py"]
