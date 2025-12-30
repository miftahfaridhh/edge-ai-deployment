#!/bin/bash
# Master script to compress all Edge AI models
# Run from: edge-ai-deployment/scripts/compression/

set -e

PROJECT_ROOT=~/self-project
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=============================================="
echo "Edge AI Model Compression Pipeline"
echo "=============================================="
echo ""

# Check if Python dependencies are installed
echo "Checking dependencies..."
python3 -c "import onnx" 2>/dev/null || { echo "Error: onnx not installed. Run: pip install onnx"; exit 1; }
python3 -c "import onnxruntime" 2>/dev/null || { echo "Error: onnxruntime not installed. Run: pip install onnxruntime-gpu"; exit 1; }
python3 -c "from onnxconverter_common import float16" 2>/dev/null || { echo "Error: onnxconverter-common not installed. Run: pip install onnxconverter-common"; exit 1; }

echo "Dependencies OK"
echo ""

# Define models to compress
declare -A MODELS
MODELS["object_detection"]="$PROJECT_ROOT/edge-ai-object-detection/models/onnx/yolov8n_coco128.onnx"
MODELS["ppe"]="$PROJECT_ROOT/edge-ai-ppe/models/onnx/yolov8n_ppe.onnx"
MODELS["security"]="$PROJECT_ROOT/edge-ai-security/models/onnx/yolov8n_person.onnx"
MODELS["analytics"]="$PROJECT_ROOT/edge-ai-analytics/models/onnx/yolov8n_analytics.onnx"
MODELS["alpr"]="$PROJECT_ROOT/edge-ai-alpr/models/onnx/yolov8n_plate.onnx"

# Create output directories
OUTPUT_DIR="$PROJECT_ROOT/edge-ai-deployment/models/compressed"
mkdir -p "$OUTPUT_DIR/fp16"
mkdir -p "$OUTPUT_DIR/int8"

echo "=============================================="
echo "Phase 1: FP16 Quantization (50% size reduction)"
echo "=============================================="

for name in "${!MODELS[@]}"; do
    input="${MODELS[$name]}"

    if [ -f "$input" ]; then
        output="$OUTPUT_DIR/fp16/yolov8n_${name}_fp16.onnx"
        echo ""
        echo "Converting: $name"
        python3 "$SCRIPT_DIR/quantize_fp16.py" --input "$input" --output "$output"
    else
        echo "Skipping $name (model not found: $input)"
    fi
done

echo ""
echo "=============================================="
echo "Phase 2: INT8 Dynamic Quantization (75% size reduction)"
echo "=============================================="

for name in "${!MODELS[@]}"; do
    input="${MODELS[$name]}"

    if [ -f "$input" ]; then
        output="$OUTPUT_DIR/int8/yolov8n_${name}_int8.onnx"
        echo ""
        echo "Converting: $name"
        python3 "$SCRIPT_DIR/quantize_int8.py" --input "$input" --output "$output"
    else
        echo "Skipping $name (model not found: $input)"
    fi
done

echo ""
echo "=============================================="
echo "Phase 3: Benchmark Compressed Models"
echo "=============================================="

# Collect all model paths for benchmarking
BENCHMARK_MODELS=""

for name in "${!MODELS[@]}"; do
    original="${MODELS[$name]}"
    fp16="$OUTPUT_DIR/fp16/yolov8n_${name}_fp16.onnx"
    int8="$OUTPUT_DIR/int8/yolov8n_${name}_int8.onnx"

    if [ -f "$original" ]; then
        BENCHMARK_MODELS="$BENCHMARK_MODELS $original"
    fi
    if [ -f "$fp16" ]; then
        BENCHMARK_MODELS="$BENCHMARK_MODELS $fp16"
    fi
    if [ -f "$int8" ]; then
        BENCHMARK_MODELS="$BENCHMARK_MODELS $int8"
    fi
done

if [ -n "$BENCHMARK_MODELS" ]; then
    echo ""
    echo "Running benchmarks..."
    python3 "$SCRIPT_DIR/benchmark_models.py" \
        --models $BENCHMARK_MODELS \
        --iterations 50 \
        --output "$OUTPUT_DIR/benchmark_results.json"
fi

echo ""
echo "=============================================="
echo "Compression Complete!"
echo "=============================================="
echo ""
echo "Output directory: $OUTPUT_DIR"
echo ""
echo "Files created:"
ls -lh "$OUTPUT_DIR/fp16/" 2>/dev/null || echo "  No FP16 models"
ls -lh "$OUTPUT_DIR/int8/" 2>/dev/null || echo "  No INT8 models"
echo ""

# Calculate total size reduction
if [ -d "$OUTPUT_DIR" ]; then
    ORIGINAL_SIZE=0
    FP16_SIZE=0
    INT8_SIZE=0

    for name in "${!MODELS[@]}"; do
        if [ -f "${MODELS[$name]}" ]; then
            ORIGINAL_SIZE=$((ORIGINAL_SIZE + $(stat -f%z "${MODELS[$name]}" 2>/dev/null || stat -c%s "${MODELS[$name]}")))
        fi
        if [ -f "$OUTPUT_DIR/fp16/yolov8n_${name}_fp16.onnx" ]; then
            FP16_SIZE=$((FP16_SIZE + $(stat -f%z "$OUTPUT_DIR/fp16/yolov8n_${name}_fp16.onnx" 2>/dev/null || stat -c%s "$OUTPUT_DIR/fp16/yolov8n_${name}_fp16.onnx")))
        fi
        if [ -f "$OUTPUT_DIR/int8/yolov8n_${name}_int8.onnx" ]; then
            INT8_SIZE=$((INT8_SIZE + $(stat -f%z "$OUTPUT_DIR/int8/yolov8n_${name}_int8.onnx" 2>/dev/null || stat -c%s "$OUTPUT_DIR/int8/yolov8n_${name}_int8.onnx")))
        fi
    done

    echo "Size Summary (YOLOv8 models only):"
    echo "  Original: $((ORIGINAL_SIZE / 1024 / 1024)) MB"
    echo "  FP16: $((FP16_SIZE / 1024 / 1024)) MB"
    echo "  INT8: $((INT8_SIZE / 1024 / 1024)) MB"
fi

echo ""
echo "Next steps:"
echo "  1. Test accuracy of compressed models"
echo "  2. Run static INT8 quantization with calibration data for better accuracy"
echo "  3. Convert to TensorRT on Jetson Nano"
