#!/bin/bash
# Batch convert Mini-o3 datasets to CodeVision format
# Usage: bash scripts/convert_mini_o3_datasets.sh

set -e

BASE_IMAGE_DIR="/home/data/Mini-o3"
OUTPUT_DIR="/pfs/ligen/code/CodeVision/data/Mini-o3"
SCRIPT_PATH="/pfs/ligen/code/CodeVision/scripts/convert_visual_probe.py"

echo "=============================================="
echo "Converting Mini-o3 datasets to CodeVision format"
echo "=============================================="

# Create output directory
mkdir -p ${OUTPUT_DIR}

# Dataset configurations: input_json output_parquet
datasets=(
    "Vstar_Bench/val.json:vstar_bench.parquet"
    "VisualProbe_Easy/val.json:visual_probe_easy.parquet"
    "VisualProbe_Medium/val.json:visual_probe_medium.parquet"
    "VisualProbe_Hard/val.json:visual_probe_hard.parquet"
)

for dataset in "${datasets[@]}"; do
    IFS=":" read -r input_file output_file <<< "$dataset"
    
    input_path="${BASE_IMAGE_DIR}/${input_file}"
    output_path="${OUTPUT_DIR}/${output_file}"
    
    echo ""
    echo "Converting: ${input_file} -> ${output_file}"
    echo "----------------------------------------------"
    
    if [ -f "${input_path}" ]; then
        python ${SCRIPT_PATH} \
            --input "${input_path}" \
            --output "${output_path}" \
            --image_base_dir "${BASE_IMAGE_DIR}" \
            --validate_images
        echo "✓ Done: ${output_file}"
    else
        echo "✗ File not found: ${input_path}"
    fi
done

echo ""
echo "=============================================="
echo "Conversion complete!"
echo "Output directory: ${OUTPUT_DIR}"
echo ""
echo "Files created:"
ls -la ${OUTPUT_DIR}/*.parquet 2>/dev/null || echo "No parquet files found"
echo ""
echo "To use in eval.sh, set:"
echo "test_files=\"['${OUTPUT_DIR}/vstar_bench.parquet', '${OUTPUT_DIR}/visual_probe_easy.parquet', '${OUTPUT_DIR}/visual_probe_medium.parquet', '${OUTPUT_DIR}/visual_probe_hard.parquet']\""
echo "=============================================="
