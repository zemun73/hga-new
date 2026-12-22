FROM ghcr.io/ggml-org/llama.cpp:server
# The model is downloaded once, at first start, into the app's own /data.
ENV LLAMA_CACHE=/data
# The HA virtual CPU cannot run the haswell build (SIGILL); llama.cpp then
# picks the next variant the CPU does support.
RUN rm -f /app/libggml-cpu-haswell.so
# The first start downloads the model, which takes longer than the default check.
HEALTHCHECK --start-period=15m CMD curl -f http://localhost:8080/health
ENTRYPOINT ["/app/llama-server", \
  "-hf", "unsloth/Qwen3.5-0.8B-GGUF:Q4_K_M", "--no-mmproj", \
  "--host", "0.0.0.0", "--port", "8080", \
  "-c", "2048", "-t", "2", "-np", "1", "--jinja"]
