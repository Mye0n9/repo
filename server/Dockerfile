# Submission image. Build from the repo root, choosing a config profile:
#   docker build -f server/Dockerfile --build-arg CONFIG=configs/baseline.env -t ghcr.io/mye0n9/my-server:<tag> .
# Do NOT copy the model in: the eval system mounts it read-only at /model.
FROM vllm/vllm-openai:v0.34.0@sha256:20fdb089454afbb324efa4110a2c025ff7b27cc1a086e07aa580b18df8ad1ce1

ARG CONFIG=configs/baseline.env

ENV MODEL_PATH=/model \
    SERVED_MODEL_NAME=submission \
    PORT=8000 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1

COPY server/entrypoint.sh /opt/submission/entrypoint.sh
COPY ${CONFIG} /opt/submission/config.env
RUN chmod +x /opt/submission/entrypoint.sh
ENTRYPOINT ["/opt/submission/entrypoint.sh"]
