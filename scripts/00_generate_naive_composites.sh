#!/bin/bash

# Run in the `graplus` conda env.
# Run GraPLUS's checkpoint inference for eval and evaluni and report the outputs.

set -euo pipefail

GRAPLUS_ROOT="${1:-graplus}"
MODEL_NAME="${2:-graplus}"

case "$MODEL_NAME" in
    "graplus")
        EPOCH=21
        ;;
    "csanet")
        EPOCH=18
        ;;
    "cagan")
        EPOCH=15
        ;;
    "graconet")
        EPOCH=11
        ;;
    "placenet")
        EPOCH=9
        ;;
    "terse")
        EPOCH=11
        ;;
    *)
        echo "Error: Unknown model name '$MODEL_NAME'. Cannot determine epoch."
        echo "Model Name should be one of following names:"
        echo "graplus, csanet, cagan, graconet, placenet, terse"
        exit 1
        ;;
esac

GRAPLUS_ABS_ROOT="$(cd "$GRAPLUS_ROOT" && pwd)"

cd "$GRAPLUS_ABS_ROOT" || {
    echo "Error: Could not change to GraPLUS root '$GRAPLUS_ROOT'."
    exit 1
}

if ! ./infer_checkpoint.sh eval "$MODEL_NAME"; then
    echo "Error: GraPLUS eval inference failed for model '$MODEL_NAME'."
    cd - >/dev/null || true
    exit 1
fi

if ! ./infer_checkpoint.sh evaluni "$MODEL_NAME"; then
    echo "Error: GraPLUS evaluni inference failed for model '$MODEL_NAME'."
    cd - >/dev/null || true
    exit 1
fi

echo "########################################################### Generated files will be saved to:"
echo " - eval outputs:    $GRAPLUS_ABS_ROOT/result/$MODEL_NAME/eval/$EPOCH/"
echo " - evaluni outputs: $GRAPLUS_ABS_ROOT/result/$MODEL_NAME/evaluni/$EPOCH/"
echo "###########################################################"

cd - >/dev/null
