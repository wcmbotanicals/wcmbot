# CPU deployment image. The legacy CUDA + rembg-model image served the dropped
# AI segmentation default; the committed pipeline is OpenCV-on-CPU (the Torch
# backend is a parity seam, not a speed path — see reimplementation_plan.md).
FROM python:3.12-slim

# opencv-python-headless needs glib (no libGL required).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

# Editable install: the template registry and media/ live at the repo root
# (wcmbot.templates.BASE_DIR), so the package must run from this checkout.
RUN pip install --no-cache-dir -e .

EXPOSE 7860
ENTRYPOINT ["python", "-u", "-m", "wcmbot.app.main"]
CMD ["--accessible"]
