#!/usr/bin/env bash
# 어느 위치에서 실행해도 이 스크립트 옆에 MediaPipe 손 모델을 저장합니다.
# 배포 URL: https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/tasks/web/vision/README.md
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
target="$script_dir/hand_landmarker.task"
url='https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task'
expected_sha256='fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1'
download_tmp=''
trap 'if [[ -n "$download_tmp" ]]; then rm -f -- "$download_tmp"; fi' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

if command -v sha256sum >/dev/null 2>&1; then
    checksum=(sha256sum)
elif command -v shasum >/dev/null 2>&1; then
    checksum=(shasum -a 256)
else
    echo 'Install sha256sum or shasum before downloading the model.' >&2
    exit 1
fi

sha256() {
    "${checksum[@]}" "$1" | awk '{print $1}'
}

if [[ -f "$target" ]] && [[ "$(sha256 "$target")" == "$expected_sha256" ]]; then
    echo "Model already available: $target"
else
    if command -v curl >/dev/null 2>&1; then
        downloader='curl'
    elif command -v wget >/dev/null 2>&1; then
        downloader='wget'
    else
        echo 'Install curl or wget before downloading the model.' >&2
        exit 1
    fi

    download_tmp="$(mktemp "$target.download.XXXXXX")"
    echo "Downloading MediaPipe Hand Landmarker float16 v1 -> $target"
    if [[ "$downloader" == 'curl' ]]; then
        curl --fail --location --retry 3 --connect-timeout 30 --output "$download_tmp" "$url"
    else
        wget --tries=3 --timeout=30 --output-document="$download_tmp" "$url"
    fi
    if [[ "$(sha256 "$download_tmp")" != "$expected_sha256" ]]; then
        echo 'SHA256 mismatch. The existing model was not replaced.' >&2
        exit 1
    fi
    chmod 644 "$download_tmp"
    mv -f -- "$download_tmp" "$target"
    download_tmp=''
    echo "Model installed: $target"
fi

echo 'Run: ros2 run vision_project emergency --log-only'
