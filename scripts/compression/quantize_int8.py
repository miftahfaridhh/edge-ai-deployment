#!/usr/bin/env python3
"""
INT8 Dynamic Quantization Script for ONNX Models
Reduces model size by 75% with small accuracy trade-off
"""

import argparse
import os

from onnxruntime.quantization import quantize_dynamic, QuantType


def quantize_to_int8(input_path, output_path, weight_type=QuantType.QUInt8):
    """Convert ONNX model to INT8 using dynamic quantization"""
    print(f"Loading model: {input_path}")

    # Get original size
    original_size = os.path.getsize(input_path) / (1024 * 1024)

    print(f"Quantizing to INT8 (weight_type={weight_type})...")
    quantize_dynamic(
        input_path,
        output_path,
        weight_type=weight_type
    )

    # Get new size
    new_size = os.path.getsize(output_path) / (1024 * 1024)

    print(f"\nResults:")
    print(f"  Original size: {original_size:.2f} MB")
    print(f"  INT8 size: {new_size:.2f} MB")
    print(f"  Reduction: {(1 - new_size/original_size) * 100:.1f}%")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Quantize ONNX model to INT8')
    parser.add_argument('--input', type=str, required=True, help='Input ONNX model path')
    parser.add_argument('--output', type=str, default=None, help='Output model path')
    parser.add_argument('--signed', action='store_true', help='Use signed INT8 (QInt8) instead of unsigned')
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_int8{ext}"

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    weight_type = QuantType.QInt8 if args.signed else QuantType.QUInt8
    quantize_to_int8(args.input, args.output, weight_type)


if __name__ == '__main__':
    main()
