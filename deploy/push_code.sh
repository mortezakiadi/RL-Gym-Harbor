#!/usr/bin/env bash
# Packs PROJECT_DIR and uploads it to s3://<bucket>/code/<tag>.tgz. Prints the tag.
source "$(dirname "$0")/common.sh"
[ -n "${PROJECT_DIR:-}" ] || { echo ""; exit 0; }
DIR="${PROJECT_DIR/#\~/$HOME}"
[ -d "$DIR" ] || { echo "PROJECT_DIR $DIR does not exist" >&2; exit 1; }
TMP=$(mktemp -d)
if git -C "$DIR" rev-parse --git-dir >/dev/null 2>&1; then
  [ -z "$(git -C "$DIR" status --porcelain --untracked-files=no)" ] || echo "Note: $DIR has uncommitted changes; only committed files are uploaded." >&2
  TAG="code-$(git -C "$DIR" rev-parse --short=12 HEAD)"
  git -C "$DIR" archive --format=tar.gz -o "$TMP/code.tgz" HEAD
else
  tar czf "$TMP/code.tgz" -C "$DIR" --exclude .git --exclude __pycache__ --exclude results .
  TAG="code-$(python3 -c "import hashlib,sys; print(hashlib.sha256(open(sys.argv[1],'rb').read()).hexdigest()[:12])" "$TMP/code.tgz")"
fi
aws s3 cp "$TMP/code.tgz" "s3://$BUCKET/code/$TAG.tgz" --quiet
echo "$TAG"
