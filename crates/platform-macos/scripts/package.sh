#!/bin/bash
set -euo pipefail

script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
crate_dir=$(cd "$script_dir/.." && pwd)
repo_dir=$(cd "$crate_dir/../.." && pwd)
dist_dir="$crate_dir/dist"
bundle_name="Live Editing.app"
bundle_path="$dist_dir/$bundle_name"
temporary_dir=$(mktemp -d "${TMPDIR:-/tmp}/live-editing-package.XXXXXX")
temporary_bundle="$temporary_dir/$bundle_name"
trap 'rm -rf "$temporary_dir"' EXIT

cargo build --manifest-path "$repo_dir/Cargo.toml" --release -p platform-macos
mkdir -p "$temporary_bundle/Contents/MacOS"
install -m 755 "$repo_dir/target/release/live-editing-imk" "$temporary_bundle/Contents/MacOS/live-editing-imk"
install -m 644 "$crate_dir/Info.plist" "$temporary_bundle/Contents/Info.plist"
plutil -lint "$temporary_bundle/Contents/Info.plist"
codesign --force --deep --sign - "$temporary_bundle"
mkdir -p "$dist_dir"

case "$bundle_path" in
    "$crate_dir"/dist/*) ;;
    *) exit 1 ;;
esac

rm -rf "$bundle_path"
mv "$temporary_bundle" "$bundle_path"

if [[ "${1:-}" == "--install" ]]; then
    install_dir="$HOME/Library/Input Methods"
    installed_path="$install_dir/$bundle_name"
    mkdir -p "$install_dir"

    case "$installed_path" in
        "$install_dir"/"$bundle_name") ;;
        *) exit 1 ;;
    esac

    rm -rf "$installed_path"
    ditto "$bundle_path" "$installed_path"
    /System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister -f "$installed_path"
fi

printf '%s\n' "$bundle_path"
