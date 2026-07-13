"""Run baseline GPR4DUR reproduction across multiple seeds.

Usage:
    python scripts/run_baseline.py [--dataset=ml1m|cd|ml20m]
"""

import os
import subprocess
import json
import sys
import argparse
from datetime import datetime

SEEDS = [19, 42, 7]
MODEL_TYPE = 'YDNN'

# Per-dataset hyperparameters
DATASET_CONFIGS = {
    'ml1m': {
        'embedding_dim': 16,
        'lr': 0.001,
        'batch_size': 1024,
        'max_iter': 1000,
        'test_iter': 50,
        'patience': 10,
    },
    'cd': {
        'embedding_dim': 16,
        'lr': 0.001,
        'batch_size': 1024,
        'max_iter': 1000,
        'test_iter': 50,
        'patience': 10,
    },
    'ml20m': {
        'embedding_dim': 16,
        'lr': 0.001,
        'batch_size': 2048,
        'max_iter': 2000,
        'test_iter': 100,
        'patience': 15,
    },
}

# GPR hyperparameters (shared across datasets)
GPR_ARGS = {
    'kernel_type': 'expon',
    'gpr_method': 'ucb',
    'amp': 1.0,
    'scale': 0.1,
    'gamma': 1.0,
    'o_noise': 10.0,
    'decay': 0.01,
}


def parse_metrics(output: str) -> dict:
    """Parse test-gpr stdout into structured metrics dict."""
    metrics = {}
    for line in output.split('\n'):
        line_s = line.strip()
        if line_s.startswith('cover_test:'):
            vals = line_s.split('cover_test:')[1].strip()
            metrics['IC'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
        elif line_s.startswith('relevance_test:'):
            vals = line_s.split('relevance_test:')[1].strip()
            metrics['IR'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
        elif line_s.startswith('exposure_test:'):
            vals = line_s.split('exposure_test:')[1].strip()
            metrics['ED'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
        elif line_s.startswith('tail_exposure_test:'):
            vals = line_s.split('tail_exposure_test:')[1].strip()
            metrics['TEI'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
    return metrics


def build_cmd(phase: str, seed: int, dataset: str, extra_args: dict = None) -> list:
    cmd = [
        sys.executable, 'run_exp.py',
        f'--p={phase}',
        f'--dataset={dataset}',
        f'--model_type={MODEL_TYPE}',
        f'--random_seed={seed}',
    ]
    args = {**DATASET_CONFIGS[dataset], **GPR_ARGS}
    if extra_args:
        args.update(extra_args)
    for key, val in args.items():
        cmd.append(f'--{key}={val}')
    return cmd


def run_phase(phase: str, seed: int, dataset: str, extra_args: dict = None):
    cmd = build_cmd(phase, seed, dataset, extra_args)
    print(f'\n{"="*60}')
    print(f'Running: {phase} | dataset={dataset} | seed={seed}')
    print(f'Command: {" ".join(cmd)}')
    print(f'{"="*60}')

    result = subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    print(result.stdout)
    if result.returncode != 0:
        print(f'STDERR: {result.stderr}')
        raise RuntimeError(f'{phase} failed for seed {seed}')
    return result.stdout


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ml1m',
                        choices=['ml1m', 'cd', 'ml20m'])
    args = parser.parse_args()
    dataset = args.dataset

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(project_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)

    results = {}
    for seed in SEEDS:
        print(f'\n\n{"#"*60}')
        print(f'# SEED {seed} | DATASET {dataset}')
        print(f'{"#"*60}')

        run_phase('train-sur', seed, dataset)
        run_phase('tune-gpr', seed, dataset)
        output = run_phase('test-gpr', seed, dataset)
        results[seed] = parse_metrics(output)

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_path = os.path.join(results_dir, f'baseline_{dataset}_{timestamp}.json')
    with open(result_path, 'w') as f:
        json.dump({
            'config': 'baseline',
            'dataset': dataset,
            'model_type': MODEL_TYPE,
            'seeds': SEEDS,
            'hyperparams': {**DATASET_CONFIGS[dataset], **GPR_ARGS},
            'raw_outputs': results,
        }, f, indent=2, default=str)
    print(f'\nResults saved to {result_path}')


if __name__ == '__main__':
    main()
