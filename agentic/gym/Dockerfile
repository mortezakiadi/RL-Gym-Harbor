# The gym image: the MCP server, the incident world generator and the incident specs. Nothing else.
FROM public.ecr.aws/docker/library/python:3.12-slim
RUN pip install --no-cache-dir "mcp==1.30.0"
COPY agentic/gym/server.py agentic/gym/world.py /app/
COPY agentic/tasks/incidents.json /app/incidents.json
WORKDIR /app
ENV PYTHONUNBUFFERED=1
CMD ["python", "/app/server.py"]
