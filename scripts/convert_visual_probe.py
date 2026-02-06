#!/usr/bin/env python3
"""
Convert VisualProbe_Easy (and similar) datasets to CodeVision evaluation format.

Usage:
    python convert_visual_probe.py \
        --input /home/data/Mini-o3/VisualProbe_Easy/val.json \
        --output /pfs/ligen/code/CodeVision/data/VisualProbe_Easy/visual_probe_easy.parquet \
        --image_base_dir /home/data/Mini-o3

The script converts JSON format to Parquet with the following transformations:
    - problem -> prompt (chat format)
    - solution -> reward_model.ground_truth
    - images -> absolute paths
    - data_source -> preserved
"""

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd


def convert_item(
    item: Dict[str, Any],
    image_base_dir: str,
    data_source_override: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Convert a single data item to CodeVision format.
    
    Expected input format:
    {
        "images": ["relative/path/to/image.jpg"],
        "doc_id": "unique_id",
        "problem": "<image>\nQuestion text",
        "solution": "answer",
        "data_source": "visual_probe_easy"
    }
    
    Output format:
    {
        "prompt": [{"role": "user", "content": "..."}],
        "images": ["/absolute/path/to/image.jpg"],
        "data_source": "visual_probe_easy",
        "reward_model": {"ground_truth": "answer"},
        "extra_info": {...}
    }
    """
    # Build prompt in chat format
    prompt_content = item.get("problem", item.get("question", ""))
    prompt = [{"role": "user", "content": prompt_content}]
    
    # Convert image paths to absolute
    images = []
    raw_images = item.get("images", [])
    if isinstance(raw_images, str):
        raw_images = [raw_images]
    
    for img_path in raw_images:
        if img_path.startswith("/") or img_path.startswith("http"):
            # Already absolute or URL
            images.append(img_path)
        else:
            # Make absolute
            abs_path = os.path.join(image_base_dir, img_path)
            images.append(abs_path)
    
    # Get ground truth
    ground_truth = item.get("solution", item.get("answer", item.get("ground_truth", "")))
    
    # Get data source
    data_source = data_source_override or item.get("data_source", "general")
    
    # Build extra_info for tracing
    extra_info = {
        "doc_id": item.get("doc_id", ""),
        "index": item.get("doc_id", item.get("id", "")),
    }
    
    # Add any other fields from original item
    preserved_keys = {"images", "doc_id", "problem", "solution", "data_source", "question", "answer", "ground_truth"}
    for key, value in item.items():
        if key not in preserved_keys:
            extra_info[key] = value
    
    return {
        "prompt": prompt,
        "images": images,
        "data_source": data_source,
        "reward_model": {"ground_truth": ground_truth},
        "extra_info": extra_info,
    }


def convert_dataset(
    input_path: str,
    output_path: str,
    image_base_dir: str,
    data_source_override: Optional[str] = None,
    validate_images: bool = False,
) -> int:
    """
    Convert a full dataset from JSON to Parquet.
    
    Args:
        input_path: Path to input JSON file.
        output_path: Path to output Parquet file.
        image_base_dir: Base directory for image paths.
        data_source_override: Override data_source for all items.
        validate_images: Check if image files exist.
        
    Returns:
        Number of converted items.
    """
    # Load input data
    print(f"Loading data from {input_path}...")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        data = [data]
    
    print(f"Found {len(data)} items")
    
    # Convert items
    converted = []
    missing_images = []
    
    for i, item in enumerate(data):
        converted_item = convert_item(item, image_base_dir, data_source_override)
        
        # Optionally validate images
        if validate_images:
            for img_path in converted_item["images"]:
                if not img_path.startswith("http") and not os.path.exists(img_path):
                    missing_images.append((i, img_path))
        
        converted.append(converted_item)
    
    if missing_images:
        print(f"Warning: {len(missing_images)} missing images")
        for idx, path in missing_images[:5]:
            print(f"  Item {idx}: {path}")
        if len(missing_images) > 5:
            print(f"  ... and {len(missing_images) - 5} more")
    
    # Save to parquet
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    df = pd.DataFrame(converted)
    df.to_parquet(output_path, index=False)
    
    print(f"Saved {len(converted)} items to {output_path}")
    
    # Print sample
    print("\nSample converted item:")
    sample = converted[0]
    print(f"  prompt: {sample['prompt'][:1]}...")
    print(f"  images: {sample['images'][:1]}...")
    print(f"  data_source: {sample['data_source']}")
    print(f"  ground_truth: {sample['reward_model']['ground_truth']}")
    
    return len(converted)


def main():
    parser = argparse.ArgumentParser(
        description="Convert VisualProbe dataset to CodeVision format"
    )
    parser.add_argument(
        "--input", "-i",
        required=True,
        help="Input JSON file path",
    )
    parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output Parquet file path",
    )
    parser.add_argument(
        "--image_base_dir", "-b",
        default="",
        help="Base directory for resolving relative image paths",
    )
    parser.add_argument(
        "--data_source", "-d",
        default=None,
        help="Override data_source for all items",
    )
    parser.add_argument(
        "--validate_images", "-v",
        action="store_true",
        help="Validate that image files exist",
    )
    
    args = parser.parse_args()
    
    convert_dataset(
        input_path=args.input,
        output_path=args.output,
        image_base_dir=args.image_base_dir,
        data_source_override=args.data_source,
        validate_images=args.validate_images,
    )


if __name__ == "__main__":
    main()
