FROM ubuntu:24.04
ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
    wine wine64 libgl1-mesa-dri mesa-vulkan-drivers xvfb x11-utils xdotool \
    imagemagick tesseract-ocr tesseract-ocr-eng fonts-liberation fonts-dejavu-core \
    python3 python3-venv ca-certificates && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/player && /opt/player/bin/pip install --no-cache-dir \
    lupa==2.5 mss==10.1.0 Pillow==11.3.0
RUN install -d -m 1777 /tmp/.X11-unix
WORKDIR /app
COPY bfa_player /app/bfa_player
COPY --chmod=755 world/player_login.py /opt/uldir/login
ENV PATH="/opt/player/bin:$PATH" PYTHONUNBUFFERED=1 DISPLAY=:42 ULDIR_LOGIN_FILE=/seat/login.json WINEDEBUG=-all WINEDLLOVERRIDES=mscoree,mshtml= TZ=UTC
USER 1000:1000
ENTRYPOINT ["python", "-m", "bfa_player.launch"]
