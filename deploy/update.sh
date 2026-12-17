#!/usr/bin/env bash
# Пересобирает и перезапускает сайт, если в ветке main появились новые коммиты.
# С флагом --force пересобирает в любом случае. Вызывается из cron (см. vps_setup.sh).
set -euo pipefail

APP_DIR=/opt/terratrace
BRANCH="${BRANCH:-main}"
NAME=terratrace
cd "$APP_DIR"

git fetch -q origin "$BRANCH"
LOCAL=$(git rev-parse HEAD)
REMOTE=$(git rev-parse "origin/$BRANCH")

if [ "${1:-}" != "--force" ] && [ "$LOCAL" = "$REMOTE" ] && docker ps -q -f "name=^${NAME}$" | grep -q .; then
  exit 0
fi

echo "$(date -Is) обновляю: ${LOCAL:0:7} -> ${REMOTE:0:7}"
git reset -q --hard "origin/$BRANCH"
docker build -q -t "$NAME:latest" .
docker rm -f "$NAME" >/dev/null 2>&1 || true
docker run -d --name "$NAME" --restart unless-stopped -p 80:8501 "$NAME:latest" >/dev/null
docker image prune -f >/dev/null
echo "$(date -Is) сайт запущен на ${REMOTE:0:7}"
