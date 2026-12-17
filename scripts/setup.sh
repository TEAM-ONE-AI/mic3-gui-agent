#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/vendor
fetch() {
  local repo=data/vendor/${1##*/}
  if [ ! -d "$repo/.git" ]; then
    git init -q "$repo"
    git -C "$repo" remote add origin "https://github.com/$1.git"
    git -C "$repo" fetch --depth 1 origin "$2"
    git -C "$repo" checkout -q --detach FETCH_HEAD
  fi
  [ "$(git -C "$repo" rev-parse HEAD)" = "$2" ] || { echo "Expected $repo at $2" >&2; exit 1; }
}
fetch christophys/MLM3_Challenges 22869598d4662abd09d95ef509d1f6e68bbcf054
fetch ben-mengz/EDMORE aaf8d5f9cf0cb6f18fd68546ea89dbd1fcdcf0ae
[ -x .venv/bin/python ] || uv venv --python 3.12
uv pip install --python .venv/bin/python -r requirements.txt data/vendor/EDMORE/vendor/talos-twin/wheels/*.whl
.venv/bin/python -c 'import site, pathlib; (pathlib.Path(site.getsitepackages()[0]) / "mlm3.pth").write_text(str(pathlib.Path("data/vendor/MLM3_Challenges").resolve()) + "\n")'
.venv/bin/playwright install chromium --only-shell
if [ ! -f "data/runtime/usr/lib/$(uname -m)-linux-gnu/libnss3.so" ] && [ -f /etc/lsb-release ] && grep -q '^DISTRIB_CODENAME=noble' /etc/lsb-release && ! ldconfig -p | grep 'libnss3.so' >/dev/null; then
  mkdir -p data/runtime
  (cd data/runtime
   apt-get download libnspr4 libnss3
   for pkg in libnspr4_*.deb libnss3_*.deb; do dpkg-deb -x "$pkg" .; done)
fi
