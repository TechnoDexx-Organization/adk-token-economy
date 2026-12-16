#!/usr/bin/env bash
# Публикация agent-harness и плагинов в приватный реестр Yandex Cloud.
#
# БЕЗОПАСНОСТЬ: никаких секретов в этом файле. Токен берётся из env:
#   export UV_PUBLISH_TOKEN='__token__:...'   # или голый ключ
#   export UV_PUBLISH_URL='https://registry.yandexcloud.net/pypi/cn1l2odvam1dmeu0e028/simple/'
# (URL также задан в [tool.uv.publish] каждого pyproject.)
#
# По умолчанию — DRY RUN (ничего не загружает). Реальная публикация:
#   ./infrastructure/publish.sh --real
#
# Перед публикацией поднимите версию пакетов в pyproject.toml,
# иначе реестр может отклонить повторную загрузку той же версии.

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

# Пакеты в порядке: ядро, затем плагины (плагины зависят от ядра)
PACKAGES=(
  "agent-harness"
  "packages/harness-prompt-guard"
  "packages/harness-qdrant-memory"
)

export UV_NO_CACHE=1  # не мешать read-only окружениям; можно убрать

for pkg in "${PACKAGES[@]}"; do
  echo "===== $pkg ====="
  (cd "$ROOT/$pkg" && uv build)
  # uv publish по умолчанию берёт dist/*; publish-url из [tool.uv.publish],
  # токен — из UV_PUBLISH_TOKEN
  (cd "$ROOT/$pkg" && uv publish $DRY)
done

echo "Готово. Проверьте версии в реестре:"
echo "  https://registry.yandexcloud.net/pypi/cn1l2odvam1dmeu0e028/simple/agent-harness/"
