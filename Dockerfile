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

RUN pip install --no-cache-dir -e .

# The public Space does not need root at runtime. Its home remains writable for
# Gradio's bounded cache while the root-owned application checkout stays
# read-only to the service account.
RUN useradd --create-home --uid 10001 appuser
USER appuser

EXPOSE 7860
ENTRYPOINT ["python", "-u", "-m", "wcmbot.app.main"]
CMD ["--accessible"]
