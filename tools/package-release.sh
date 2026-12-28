#!/usr/bin/env bash
# Package the committed tree on Linux. Keep build logs outside the upload directory.
set -euo pipefail
umask 022

if [[ $# != 2 || ! $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
    echo "Usage: bash tools/package-release.sh VERSION NEW_DIRECTORY" >&2
    exit 2
fi
version=$1
frontend=$(realpath "${FTLC:?Set FTLC to the pinned Linux x64 executable}")
mkdir -- "$2"
out=$(realpath "$2")
src="ftlc-cuda-$version"
pkg="$src-linux-x86_64"
cd "$(git rev-parse --show-toplevel)"
commit=$(git rev-parse HEAD)
epoch=$(git show -s --format=%ct "$commit")
echo "$commit" > "$out/revision"
mkdir "$out/dist"
git archive --prefix="$src/" "$commit" | gzip -n > "$out/dist/$src-source.tar.gz"
cd "$out"
tar -xzf "dist/$src-source.tar.gz"

# Run only a private copy of the verified frontend.
install -m 700 "$frontend" ftlc
echo '35bc9b7788f7ef1c1d06a6cd2fb5c19b9ebf605885cfb7be2b5abb9445e9a61c  ftlc' | sha256sum -c -
export FTLC="$out/ftlc"
make -C "$src" CC="$FTLC" > build.log 2>&1 || { cat build.log >&2; exit 1; }
driver="$src/build/ftlc-cuda"
test "$("$driver" --version)" = "ftlc-cuda $version (C17)"
install -Dm755 "$driver" "$pkg/bin/ftlc-cuda"
install -m644 "$src/LICENSE" "$pkg/LICENSE"
install -m644 "$src/docs/binary.md" "$pkg/README.md"
# Build the API variant against the user's SDK, even from the binary archive.
install -m644 "$src/Makefile" "$pkg/Makefile"
cp -r "$src/examples" "$src/src" "$pkg/"
tar --sort=name --mtime="@$epoch" --owner=0 --group=0 --numeric-owner -cf - "$pkg" |
    gzip -n > "dist/$pkg.tar.gz"
cd dist
sha256sum "$pkg.tar.gz" "$src-source.tar.gz" > SHA256SUMS
sha256sum -c SHA256SUMS
