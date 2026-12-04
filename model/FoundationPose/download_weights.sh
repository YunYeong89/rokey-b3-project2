#!/usr/bin/env bash
# 어느 위치에서 실행해도 이 스크립트 옆 weights/no_diffusion에 공식 가중치를 저장합니다.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
weights_dir="$script_dir/weights/no_diffusion"
download_tmp=''
trap 'if [[ -n "$download_tmp" ]]; then rm -f -- "$download_tmp"; fi' EXIT

if command -v curl >/dev/null 2>&1; then
    downloader='curl'
elif command -v wget >/dev/null 2>&1; then
    downloader='wget'
else
    echo 'Install curl or wget before running this script.' >&2
    exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
    checksum=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    checksum=(shasum -a 256)
else
    echo 'Install sha256sum or shasum for checkpoint verification.' >&2
    exit 1
fi

sha256() {
    "${checksum[@]}" "$1" | awk '{print $1}'
}

download() {
    local folder="$1" file_id="$2" expected="$3"
    local target="$weights_dir/$folder/model_best.pth"
    local url="https://drive.usercontent.google.com/download?id=$file_id&export=download&confirm=t"
    if [[ -f "$target" ]] && [[ "$(sha256 "$target")" == "$expected" ]]; then
        echo "Verified $target"
        return
    fi

    mkdir -p -- "$weights_dir/$folder"
    download_tmp="$(mktemp "$target.download.XXXXXX")"
    echo "Downloading $folder -> $target"
    if [[ "$downloader" == 'curl' ]]; then
        curl --fail --location --retry 3 --connect-timeout 30 --output "$download_tmp" "$url"
    else
        wget --tries=3 --timeout=30 --output-document="$download_tmp" "$url"
    fi
    if [[ "$(sha256 "$download_tmp")" != "$expected" ]]; then
        echo "SHA256 mismatch: $folder. The existing checkpoint was not replaced." >&2
        exit 1
    fi
    mv -f -- "$download_tmp" "$target"
    download_tmp=''
    echo "Installed $target"
}

echo "FoundationPose weights directory: $weights_dir"
download '2023-10-28-18-33-37' '1E9FPB5WFIBMLrOJqZLpoVOK4Mjzrrxhv' \
    '774700586ddc435d408fc01c9809c43e151232936369dfbea0f0f964ba471d60'
download '2024-01-11-20-02-45' '1Zdjnkn4EHOI5_k08apofwRgTjWpai4E4' \
    '81924d384bf5c26c646ee4783104982ae3d1e049c181c36641b6a7aeae494c26'
echo 'FoundationPose weights are ready.'
