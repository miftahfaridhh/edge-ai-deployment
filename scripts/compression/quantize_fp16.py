#!/usr/bin/env python3
"""
FP16 Quantization Script for ONNX Models
Reduces model size by 50% with minimal accuracy loss
"""

import argparse
import os
import onnx
from onnxconverter_common import float16


def quantize_to_fp16(input_path, output_path):
    """Convert ONNX model from FP32 to FP16"""
    print(f"Loading model: {input_path}")
    model = onnx.load(input_path)

    # Get original size
    original_size = os.path.getsize(input_path) / (1024 * 1024)

    print("Converting to FP16...")
    # Keep certain ops in FP32 to avoid precision issues
    model_fp16 = float16.convert_float_to_float16(
        model,
        keep_io_types=True,  # Keep input/output as FP32 for compatibility
        op_block_list=['Resize', 'Softmax', 'Sigmoid']  # Keep these in FP32
    )

    print(f"Saving to: {output_path}")
    onnx.save(model_fp16, output_path)

    # Get new size
    new_size = os.path.getsize(output_path) / (1024 * 1024)

    print(f"\nResults:")
    print(f"  Original size: {original_size:.2f} MB")
    print(f"  FP16 size: {new_size:.2f} MB")
    print(f"  Reduction: {(1 - new_size/original_size) * 100:.1f}%")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Quantize ONNX model to FP16')
    parser.add_argument('--input', type=str, required=True, help='Input ONNX model path')
    parser.add_argument('--output', type=str, default=None, help='Output model path')
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_fp16{ext}"

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    quantize_to_fp16(args.input, args.output)


if __name__ == '__main__':
    main()
