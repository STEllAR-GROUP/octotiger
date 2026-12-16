#!/usr/bin/env bash
# Same arguments as run.sh, with the level-4 CO/He case selected.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
exec "$here/run.sh" --level4-cohe "$@"
