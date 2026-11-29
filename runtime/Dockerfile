FROM python:3.12-slim-bookworm

# The released Linux archive includes the binary and its corresponding rlm Python package.
ARG PRIME_AGENT_VERSION=0.10.6-beta.48
ARG PRIME_AGENT_SHA256=afa6ed2e0b2a44c148c8b1241e638cc027be8f6a38e15667ea9eeb81986066a9
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*
RUN mkdir -p /opt/uldir/prime \
    && curl -fsSL --retry 3 "https://pub-728493de92a943e2a9b2d17b4719f318.r2.dev/releases/v${PRIME_AGENT_VERSION}/prime-agent-${PRIME_AGENT_VERSION}-linux-x64.tar.gz" -o /tmp/prime.tar.gz \
    && echo "${PRIME_AGENT_SHA256}  /tmp/prime.tar.gz" | sha256sum -c - \
    && tar -xzf /tmp/prime.tar.gz -C /opt/uldir/prime && rm /tmp/prime.tar.gz \
    && python -m venv /opt/uldir/kernel \
    && /opt/uldir/kernel/bin/pip install --no-cache-dir /opt/uldir/prime/prime-agent-runtime \
          dill ipython requests httpx pyyaml tomli python-dotenv pandas numpy scipy beautifulsoup4 lxml pillow \
    && useradd --create-home --shell /bin/bash raider
ENV PRIME_AGENT_KERNEL_PYTHON=/opt/uldir/kernel/bin/python
WORKDIR /home/raider
