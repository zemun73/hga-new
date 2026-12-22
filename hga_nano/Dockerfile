FROM ghcr.io/ggml-org/llama.cpp:server
# Our fine-tuned model, fetched when the app is built and checked by its hash.
RUN mkdir -p /models \
  && curl -fsSL -o /models/hga-nano-q8.gguf \
    https://github.com/zemun73/hga-new/releases/download/nano-model-v2/hga-nano-q8.1.gguf \
  && echo "82b01091aaa42d52251049fdd6826733f5db2c628a292385fd916da0377d2f3c  /models/hga-nano-q8.gguf" \
    | sha256sum -c -
# The HA virtual CPU reports features it cannot run (SIGILL in the haswell,
# piledriver and sandybridge builds, so no AVX), so only the older CPU builds are kept.
RUN find /app -name 'libggml-cpu-*.so' ! -name 'libggml-cpu-x64.so' \
  ! -name 'libggml-cpu-sse42.so' -delete
HEALTHCHECK --start-period=2m CMD curl -f http://localhost:8080/health
ENTRYPOINT ["/app/llama-server", \
  "-m", "/models/hga-nano-q8.gguf", \
  "--host", "0.0.0.0", "--port", "8080", \
  "-c", "512", "-t", "2", "-np", "1"]
