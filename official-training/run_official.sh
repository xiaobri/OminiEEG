#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${PLATFORM_JOB_ID:?Set the job ID reported by the official compute platform}"
: "${PLATFORM_IMAGE:?Set the exact image tag or digest reported by the official compute platform}"
: "${DOWNSTREAM_DIR:?Set the path containing public-release and public_release_metadata}"
: "${WORK_DIR:?Set a persistent work directory outside the source package}"
: "${OUTPUT_DIR:?Set the delivery output directory outside the source package}"
: "${RC8_DIR:?Set the official evaluator directory containing validate_submission.py}"
PYTHON_BIN="${PYTHON_BIN:-python}"
export PYTHONDONTWRITEBYTECODE=1
test -f "$RC8_DIR/validate_submission.py"
SOURCE="$HERE/refit_source"
ZIP="$OUTPUT_DIR/OmniEEG-semi-14-emotion-refit.zip"
PLAYER="$OUTPUT_DIR/player_package"
mkdir -p "$OUTPUT_DIR"
if [[ ! -f "$ZIP" ]]; then
    "$PYTHON_BIN" -B "$SOURCE/training/rebuild_all.py" --downstream-dir "$DOWNSTREAM_DIR" \
        --work-dir "$WORK_DIR" --output "$ZIP" --platform-job-id "$PLATFORM_JOB_ID" --platform-image "$PLATFORM_IMAGE"
fi
"$PYTHON_BIN" -B "$HERE/verify_final.py" --source "$SOURCE" --zip "$ZIP" --job-id "$PLATFORM_JOB_ID" \
    --image "$PLATFORM_IMAGE" --player-package "$PLAYER"
"$PYTHON_BIN" -B "$RC8_DIR/validate_submission.py" --submission-dir "$PLAYER" --model-dir "$PLAYER/checkpoints"
