#!/usr/bin/env bash
# Запуск демо TerraTrace на чистом сервере Ubuntu (Timeweb Cloud, Selectel, Yandex Cloud и т.п.).
# Запускать один раз от root:
#   curl -fsSL https://raw.githubusercontent.com/renewoo/terratrace-demo/main/deploy/vps_setup.sh | bash
# Что делает:
#   1) ставит Docker и git;
#   2) скачивает репозиторий в /opt/terratrace;
#   3) собирает и запускает сайт на порту 80 (http://IP-сервера);
#   4) каждые 5 минут проверяет ветку main и, если там что-то новое, пересобирает сайт.
set -euo pipefail

REPO_URL="${REPO_URL:-https://github.com/renewoo/terratrace-demo.git}"
BRANCH="${BRANCH:-main}"
APP_DIR=/opt/terratrace

echo "==> Ставлю Docker и git"
if ! command -v docker >/dev/null 2>&1; then
  apt-get update -y
  apt-get install -y ca-certificates curl git
  curl -fsSL https://get.docker.com | sh
fi
command -v git >/dev/null 2>&1 || { apt-get update -y; apt-get install -y git; }
systemctl enable --now docker

echo "==> Скачиваю репозиторий"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" fetch -q origin "$BRANCH"
  git -C "$APP_DIR" reset -q --hard "origin/$BRANCH"
else
  git clone -q -b "$BRANCH" "$REPO_URL" "$APP_DIR"
fi

echo "==> Собираю и запускаю сайт (первый раз 3–5 минут)"
bash "$APP_DIR/deploy/update.sh" --force

echo "==> Включаю автообновление из $BRANCH раз в 5 минут"
cat > /etc/cron.d/terratrace <<CRON
*/5 * * * * root BRANCH=$BRANCH bash $APP_DIR/deploy/update.sh >> /var/log/terratrace-update.log 2>&1
CRON
chmod 644 /etc/cron.d/terratrace

IP=$(curl -fsS4 https://ifconfig.me 2>/dev/null || hostname -I | awk '{print $1}')
echo
echo "Готово. Сайт: http://$IP"
