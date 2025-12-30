#!/usr/bin/env python3
"""
Model Benchmark Script
Compare inference speed and accuracy of different model variants
"""

import argparse
import os
import time
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    print("Error: onnxruntime not installed")
    exit(1)


def get_model_info(model_path):
    """Get model file size and input shape"""
    size_mb = os.path.getsize(model_path) / (1024 * 1024)

    session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    input_info = session.get_inputs()[0]
    input_shape = input_info.shape
    input_name = input_info.name

    return {
        'size_mb': size_mb,
        'input_shape': input_shape,
        'input_name': input_name
    }


def benchmark_model(model_path, input_shape=None, iterations=100, warmup=10, use_gpu=True):
    """Benchmark model inference speed"""

    # Select providers
    if use_gpu:
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
    else:
        providers = ['CPUExecutionProvider']

    session = ort.InferenceSession(model_path, providers=providers)
    actual_providers = session.get_providers()

    input_info = session.get_inputs()[0]
    input_name = input_info.name

    if input_shape is None:
        input_shape = input_info.shape
        # Replace dynamic dimensions with defaults
        input_shape = [1 if isinstance(d, str) else d for d in input_shape]

    # Create dummy input
    dummy_input = np.random.randn(*input_shape).astype(np.float32)

    # Warmup
    print(f"  Warming up ({warmup} iterations)...")
    for _ in range(warmup):
        session.run(None, {input_name: dummy_input})

    # Benchmark
    print(f"  Benchmarking ({iterations} iterations)...")
    times = []
    for _ in range(iterations):
        start = time.perf_counter()
        session.run(None, {input_name: dummy_input})
        times.append(time.perf_counter() - start)

    times = np.array(times) * 1000  # Convert to ms

    return {
        'providers': actual_providers,
        'mean_ms': np.mean(times),
        'std_ms': np.std(times),
        'min_ms': np.min(times),
        'max_ms': np.max(times),
        'p50_ms': np.percentile(times, 50),
        'p95_ms': np.percentile(times, 95),
        'p99_ms': np.percentile(times, 99),
        'fps': 1000 / np.mean(times)
    }


def compare_models(model_paths, use_gpu=True, iterations=100):
    """Compare multiple models"""

    results = []

    for path in model_paths:
        if not os.path.exists(path):
            print(f"Skipping (not found): {path}")
            continue

        name = os.path.basename(path)
        print(f"\nBenchmarking: {name}")

        try:
            info = get_model_info(path)
            benchmark = benchmark_model(path, use_gpu=use_gpu, iterations=iterations)

            results.append({
                'name': name,
                'path': path,
                **info,
                **benchmark
            })
        except Exception as e:
            print(f"  Error: {e}")

    return results


def print_results(results):
    """Print benchmark results in a table"""

    if not results:
        print("No results to display")
        return

    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)

    # Header
    print(f"{'Model':<35} {'Size':<10} {'Mean':<10} {'Std':<10} {'FPS':<10}")
    print("-" * 80)

    for r in results:
        print(f"{r['name']:<35} {r['size_mb']:.2f} MB   "
              f"{r['mean_ms']:.2f} ms  {r['std_ms']:.2f} ms  {r['fps']:.1f}")

    print("-" * 80)

    # Detailed stats
    print("\nDetailed Statistics:")
    for r in results:
        print(f"\n{r['name']}:")
        print(f"  Providers: {r['providers']}")
        print(f"  Size: {r['size_mb']:.2f} MB")
        print(f"  Mean: {r['mean_ms']:.2f} ms")
        print(f"  Std: {r['std_ms']:.2f} ms")
        print(f"  Min: {r['min_ms']:.2f} ms")
        print(f"  Max: {r['max_ms']:.2f} ms")
        print(f"  P50: {r['p50_ms']:.2f} ms")
        print(f"  P95: {r['p95_ms']:.2f} ms")
        print(f"  P99: {r['p99_ms']:.2f} ms")
        print(f"  FPS: {r['fps']:.1f}")


def main():
    parser = argparse.ArgumentParser(description='Benchmark ONNX Models')
    parser.add_argument('--models', type=str, nargs='+', required=True,
                        help='Paths to ONNX models to benchmark')
    parser.add_argument('--iterations', type=int, default=100,
                        help='Number of benchmark iterations (default: 100)')
    parser.add_argument('--cpu-only', action='store_true',
                        help='Use CPU only (no GPU)')
    parser.add_argument('--output', type=str, default=None,
                        help='Save results to JSON file')
    args = parser.parse_args()

    results = compare_models(
        args.models,
        use_gpu=not args.cpu_only,
        iterations=args.iterations
    )

    print_results(results)

    if args.output:
        import json
        with open(args.output, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: {args.output}")


if __name__ == '__main__':
    main()
