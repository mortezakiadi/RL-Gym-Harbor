# The gym image: the MCP server and the world's data (orders.json). Nothing else.
FROM python:3.12-slim
RUN pip install --no-cache-dir "mcp==1.30.0"
COPY gym/server.py /app/server.py
COPY tasks/orders.json /app/orders.json
ENV PYTHONUNBUFFERED=1
CMD ["python", "/app/server.py"]
