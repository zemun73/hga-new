#!/bin/sh
# Pokretanje FreeLLMAPI u Home Assistant app-u.
# Sve trajno (baza, kljuc za sifrovanje) ide u /data, koji HA cuva i pravi u backup.
set -eu

DATA=/data
mkdir -p "$DATA/db"

# Kljuc kojim se sifruju sacuvani API kljucevi provajdera. Pravi se jednom
# i ostaje u /data; bez njega se sacuvani kljucevi ne mogu procitati.
if [ ! -s "$DATA/encryption.key" ]; then
  head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > "$DATA/encryption.key"
  chmod 600 "$DATA/encryption.key"
fi

ENCRYPTION_KEY="$(cat "$DATA/encryption.key")"
export ENCRYPTION_KEY
export FREEAPI_DB_PATH="$DATA/db/freellmapi.db"
export HOST=0.0.0.0
export PORT=3001
export NODE_ENV=production
# Samo lokalni rad: bez provere novih verzija van HA i bez Docker auto-update.
export FREEAPI_UPDATE_CHECK=off

cd /app
exec /usr/local/bin/docker-entrypoint.sh node server/dist/index.js
