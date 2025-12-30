#!/usr/bin/env python3
"""
INT8 Static Quantization Script with Calibration
Provides best INT8 accuracy using representative dataset
"""

import argparse
import os
import cv2
import numpy as np
from pathlib import Path

from onnxruntime.quantization import (
    quantize_static,
    CalibrationDataReader,
    QuantFormat,
    QuantType
)


class ImageCalibrationDataReader(CalibrationDataReader):
    """Calibration data reader for image-based models"""

    def __init__(self, calibration_folder, input_name='images',
                 input_size=(640, 640), max_images=100):
        self.input_name = input_name
        self.input_size = input_size
        self.images = []
        self.index = 0

        # Load calibration images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        calibration_path = Path(calibration_folder)

        if not calibration_path.exists():
            raise ValueError(f"Calibration folder not found: {calibration_folder}")

        image_files = []
        for ext in image_extensions:
            image_files.extend(calibration_path.glob(f'*{ext}'))
            image_files.extend(calibration_path.glob(f'*{ext.upper()}'))

        image_files = list(image_files)[:max_images]

        if len(image_files) == 0:
            raise ValueError(f"No images found in {calibration_folder}")

        print(f"Loading {len(image_files)} calibration images...")

        for img_path in image_files:
            img = cv2.imread(str(img_path))
            if img is not None:
                # Preprocess
                img = self._preprocess(img)
                self.images.append(img)

        print(f"Loaded {len(self.images)} images for calibration")

    def _preprocess(self, image):
        """Preprocess image for YOLOv8"""
        h, w = image.shape[:2]
        scale = min(self.input_size[0] / h, self.input_size[1] / w)
        new_h, new_w = int(h * scale), int(w * scale)

        resized = cv2.resize(image, (new_w, new_h))
        pad_h = (self.input_size[0] - new_h) // 2
        pad_w = (self.input_size[1] - new_w) // 2

        padded = np.full((self.input_size[0], self.input_size[1], 3), 114, dtype=np.uint8)
        padded[pad_h:pad_h+new_h, pad_w:pad_w+new_w] = resized

        # Normalize and transpose
        blob = padded.astype(np.float32) / 255.0
        blob = blob.transpose(2, 0, 1)[np.newaxis, ...]

        return blob

    def get_next(self):
        if self.index >= len(self.images):
            return None
        data = {self.input_name: self.images[self.index]}
        self.index += 1
        return data

    def rewind(self):
        self.index = 0


def quantize_static_int8(input_path, output_path, calibration_folder,
                         input_size=(640, 640), max_images=100):
    """Quantize model to INT8 using static calibration"""

    print(f"Loading model: {input_path}")
    original_size = os.path.getsize(input_path) / (1024 * 1024)

    # Create calibration data reader
    print(f"Preparing calibration data from: {calibration_folder}")
    calibration_data = ImageCalibrationDataReader(
        calibration_folder,
        input_name='images',
        input_size=input_size,
        max_images=max_images
    )

    print("Running static INT8 quantization...")
    quantize_static(
        input_path,
        output_path,
        calibration_data,
        quant_format=QuantFormat.QDQ,
        per_channel=True,
        reduce_range=False,
        weight_type=QuantType.QInt8,
        activation_type=QuantType.QUInt8
    )

    new_size = os.path.getsize(output_path) / (1024 * 1024)

    print(f"\nResults:")
    print(f"  Original size: {original_size:.2f} MB")
    print(f"  INT8 Static size: {new_size:.2f} MB")
    print(f"  Reduction: {(1 - new_size/original_size) * 100:.1f}%")

    return output_path


def main():
    parser = argparse.ArgumentParser(description='Static INT8 Quantization with Calibration')
    parser.add_argument('--input', type=str, required=True, help='Input ONNX model path')
    parser.add_argument('--output', type=str, default=None, help='Output model path')
    parser.add_argument('--calibration', type=str, required=True,
                        help='Folder containing calibration images')
    parser.add_argument('--input-size', type=int, default=640,
                        help='Model input size (default: 640)')
    parser.add_argument('--max-images', type=int, default=100,
                        help='Maximum calibration images (default: 100)')
    args = parser.parse_args()

    if args.output is None:
        base, ext = os.path.splitext(args.input)
        args.output = f"{base}_int8_static{ext}"

    if not os.path.exists(args.input):
        print(f"Error: Input file not found: {args.input}")
        return

    quantize_static_int8(
        args.input,
        args.output,
        args.calibration,
        input_size=(args.input_size, args.input_size),
        max_images=args.max_images
    )


if __name__ == '__main__':
    main()
