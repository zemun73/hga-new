FROM ghcr.io/ggml-org/llama.cpp:server
# Our fine-tuned model, fetched when the app is built and checked by its hash.
RUN mkdir -p /models \
  && curl -fsSL -o /models/hga-nano-q8.gguf \
    https://github.com/zemun73/hga-new/releases/download/nano-model-v1/hga-nano-q8.gguf \
  && echo "a563606ec8303a4b79cc6a5fc4a91e38b697e047a622bdfe12fe7bd178c83885  /models/hga-nano-q8.gguf" \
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
