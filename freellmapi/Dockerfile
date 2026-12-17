# HA app omotac oko zvanicne slike FreeLLMAPI (MIT, tashfeenahmed/freellmapi).
FROM ghcr.io/tashfeenahmed/freellmapi:latest

COPY run.sh /run-ha.sh
RUN chmod +x /run-ha.sh

ENTRYPOINT ["/run-ha.sh"]
