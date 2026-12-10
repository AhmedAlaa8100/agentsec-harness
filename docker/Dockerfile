# agentsec-harness: one image for every benchmark (AgentDojo, AgentDyn suite pack, TS-Bench, IntentFlow).
# Build from the repository root:  docker build -f docker/Dockerfile -t agentsec-harness .
# If dist/ holds a built wheel (CI and releases), the image installs exactly that wheel; otherwise it builds one.

FROM python:3.12-slim AS wheels
WORKDIR /src
COPY . .
RUN mkdir /wheels && \
    if ls dist/agentsec_harness-*.whl > /dev/null 2>&1; then \
        n=$(ls dist/agentsec_harness-*.whl | wc -l); \
        if [ "$n" -ne 1 ]; then echo "dist/ holds $n agentsec_harness wheels; keep one" >&2; exit 1; fi; \
        cp dist/agentsec_harness-*.whl /wheels/; \
    else \
        pip wheel --no-cache-dir --no-deps . -w /wheels; \
    fi

FROM python:3.12-slim
LABEL org.opencontainers.image.source="https://github.com/AhmedAlaa8100/agentsec-harness" \
      org.opencontainers.image.description="Evaluate agents, defenses and guards on tool-use security benchmarks" \
      org.opencontainers.image.licenses="MIT"
WORKDIR /app
COPY --from=wheels /wheels /wheels
RUN pip install --no-cache-dir /wheels/*.whl && rm -rf /wheels && agentsec-harness pin check > /dev/null
COPY configs ./configs
ENV AGENTSEC_HARNESS_CACHE=/cache PYTHONUTF8=1
VOLUME ["/cache", "/app/runs"]
ENTRYPOINT ["agentsec-harness"]
CMD ["--help"]
