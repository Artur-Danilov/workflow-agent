FROM python:3.12-slim-bookworm@sha256:632b142d1919e68b62ff253ce73cec78dc0ea7ae7809f096f50e36311ac3d0b2 AS base
WORKDIR /app
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN groupadd --system --gid 10010 ipc \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} +

FROM base AS mock_api
RUN useradd --system --uid 10003 --gid ipc --no-create-home mock_api
COPY mock_api.py planner.py tools.py sandbox.py plan.schema.json /app/
COPY prompts/a.txt prompts/b.txt /app/prompts/
COPY experiments/cases.jsonl /app/experiments/
USER 10003:10010
ENTRYPOINT ["python", "/app/mock_api.py"]
CMD ["--profile", "demo"]

FROM base AS gateway
RUN test -s /etc/ssl/certs/ca-certificates.crt \
    && useradd --system --uid 10002 --gid ipc --no-create-home gateway \
    && install -d -o 10002 -g 10010 -m 0750 /run/ipc
COPY gateway.py llm.py metrics.py /app/
USER 10002:10010
ENTRYPOINT ["python", "/app/gateway.py"]

FROM base AS agent
RUN apt-get update && apt-get install -y --no-install-recommends git \
    && find / -xdev -type f -perm /6000 -exec chmod a-s {} + \
    && rm -rf /var/lib/apt/lists/*
RUN useradd --system --uid 10001 --gid ipc --no-create-home agent \
    && install -d -o 10001 -g 10010 -m 0700 /workspace /state \
    && install -d -o 10002 -g 10010 -m 0750 /run/ipc \
    && install -d -o 10001 -g 10010 -m 0755 /repo
COPY main.py gateway.py llm.py metrics.py planner.py tools.py sandbox.py /app/
COPY experiment.py dashboard.py mock_api.py plan.schema.json /app/
COPY prompts/a.txt prompts/b.txt /app/prompts/
COPY experiments/cases.jsonl /app/experiments/
USER 10001:10010
RUN git init --initial-branch=main --template= /repo \
    && printf 'Demo repository\n' > /repo/README.txt \
    && git -C /repo add README.txt \
    && GIT_AUTHOR_DATE=2024-01-01T00:00:00Z GIT_COMMITTER_DATE=2024-01-01T00:00:00Z \
       GIT_AUTHOR_NAME=Demo GIT_COMMITTER_NAME=Demo \
       GIT_AUTHOR_EMAIL=demo@example.invalid GIT_COMMITTER_EMAIL=demo@example.invalid \
       git -C /repo commit -m "Initial demo"
ENTRYPOINT ["python", "/app/main.py", "--workspace", "/workspace", "--repo", "/repo"]
