FROM ghcr.io/ggml-org/llama.cpp:server
# The model is downloaded once, at first start, into the app's own /data.
ENV LLAMA_CACHE=/data
# The HA virtual CPU reports features it cannot run (SIGILL in the haswell and
# piledriver builds), so only the older CPU builds are kept.
RUN find /app -name 'libggml-cpu-*.so' ! -name 'libggml-cpu-x64.so' \
  ! -name 'libggml-cpu-sse42.so' ! -name 'libggml-cpu-sandybridge.so' -delete
# The first start downloads the model, which takes longer than the default check.
HEALTHCHECK --start-period=15m CMD curl -f http://localhost:8080/health
ENTRYPOINT ["/app/llama-server", \
  "-hf", "unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "--no-mmproj", \
  "--host", "0.0.0.0", "--port", "8080", \
  "-c", "2048", "-t", "2", "-np", "1", "--jinja"]
