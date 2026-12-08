# Standalone container image for GAIA Subsystem 5 (Cross-Vertical Execution Harness).
# Builds ONLY CV_execution_harness/ and scripts/run_harness.sh with zero LLM/agent or control-plane code.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    GAIA_HARNESS_HOST=0.0.0.0 \
    GAIA_HARNESS_PORT=8765 \
    GAIA_ADVERTISE_URL="" \
    GAIA_TRUST_TIER=UNTRUSTED_WORKER \
    GAIA_VERTICALS=""

WORKDIR /opt/gaia-harness

COPY CV_execution_harness/ /opt/gaia-harness/CV_execution_harness/
COPY scripts/run_harness.sh /opt/gaia-harness/scripts/run_harness.sh

RUN pip install --no-cache-dir /opt/gaia-harness/CV_execution_harness \
    && chmod +x /opt/gaia-harness/scripts/run_harness.sh \
    && useradd --create-home --shell /bin/bash harness

USER harness
EXPOSE 8765

ENTRYPOINT ["/opt/gaia-harness/scripts/run_harness.sh"]
CMD ["--host", "0.0.0.0", "--port", "8765"]
