#!/usr/bin/env bash
# Публикация agent-harness и плагинов в приватный реестр Yandex Cloud.
#
# БЕЗОПАСНОСТЬ: никаких секретов в этом файле. Ключ берётся из env:
#   export UV_PUBLISH_PASSWORD='<ключ из ~/.config/pip/pip.conf>'
# (username=api_key фиксирован; publish-url задан в [tool.uv] pyproject).
#
# По умолчанию — DRY RUN (ничего не загружает). Реальная публикация:
#   ./infrastructure/publish.sh --real
#
# Перед публикацией поднимите версию пакетов в pyproject.toml,
# иначе реестр отклонит повторную загрузку той же версии.
#
# Upload-эндпоинт Yandex Cloud — /legacy/ (не /simple/), auth —
# username=api_key + password=ключ. Проверено 16.12.2026.

set -euo pipefail

ROOT="/home/itshark/Programming/Python/AI Agents"
REAL="${1:-}"
DRY="--dry-run"
if [ "$REAL" = "--real" ]; then
  DRY=""
  echo ">>> РЕАЛЬНАЯ публикация (не dry-run)"
else
  echo ">>> DRY RUN (проверка). Для реальной загрузки: $0 --real"
fi

# Проверка ключа до начала
if [ -z "${UV_PUBLISH_PASSWORD:-}" ]; then
  echo "ОШИБКА: задайте UV_PUBLISH_PASSWORD (ключ из ~/.config/pip/pip.conf)"
  exit 1
fi

# Пакеты в порядке: ядро, затем плагины (плагины зависят от ядра)
PACKAGES=(
  "agent-harness"
  "packages/harness-prompt-guard"
  "packages/harness-qdrant-memory"
)

export UV_NO_CACHE=1          # не мешать read-only окружениям; можно убрать
export UV_PUBLISH_USERNAME="api_key"  # фиксированный username реестра YC

for pkg in "${PACKAGES[@]}"; do
  echo "===== $pkg ====="
  (cd "$ROOT/$pkg" && uv build)
  # publish-url из [tool.uv] pyproject; пароль — из UV_PUBLISH_PASSWORD
  (cd "$ROOT/$pkg" && uv publish $DRY)
done

echo "Готово. Проверьте версии в реестре:"
echo "  https://registry.yandexcloud.net/pypi/cn1l2odvam1dmeu0e028/simple/"
