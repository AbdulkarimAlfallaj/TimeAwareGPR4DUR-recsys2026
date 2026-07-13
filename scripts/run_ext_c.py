"""Run Extension C: Per-User Learned Tau experiments.

Usage:
    python scripts/run_ext_c.py [--dataset=ml1m|cd|ml20m]
"""

import os
import subprocess
import json
import sys
import argparse
from datetime import datetime

SEEDS = [19, 42, 7]
MODEL_TYPE = 'YDNN'

# Use best tau from Extension A as default
BEST_GLOBAL_TAU = 15552000  # 180 days — best exponential tau from Ext A Round 2

CONFIGS = [
    {'per_user_tau': 'grid', 'n_tau_candidates': 10},
    {'per_user_tau': 'bucket', 'n_buckets': 3},
    {'per_user_tau': 'bucket', 'n_buckets': 5},
    {'per_user_tau': 'bucket', 'n_buckets': 10},
]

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

GPR_ARGS = {
    'kernel_type': 'expon',
    'gpr_method': 'ucb',
    'amp': 1.0,
    'scale': 0.1,
    'gamma': 1.0,
    'o_noise': 10.0,
    'time_mode': 'timestamp',
    'decay_type': 'exponential',
    'tau_seconds': BEST_GLOBAL_TAU,
}


def build_cmd(phase: str, seed: int, dataset: str, config: dict) -> list:
    cmd = [
        sys.executable, 'run_exp.py',
        f'--p={phase}',
        f'--dataset={dataset}',
        f'--model_type={MODEL_TYPE}',
        f'--random_seed={seed}',
    ]
    for key, val in {**DATASET_CONFIGS[dataset], **GPR_ARGS}.items():
        cmd.append(f'--{key}={val}')
    for key, val in config.items():
        cmd.append(f'--{key}={val}')
    return cmd


def run_cmd(cmd: list) -> str:
    result = subprocess.run(
        cmd, capture_output=True, text=True,
        cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    )
    print(result.stdout[-500:] if len(result.stdout) > 500 else result.stdout)
    if result.returncode != 0:
        print(f'STDERR: {result.stderr[-500:]}')
    return result.stdout


DATASET_MAXLEN = {'ml1m': 175, 'cd': 60, 'ml20m': 160}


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


def check_sur_model(dataset: str):
    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    maxlen = DATASET_MAXLEN.get(dataset, 175)
    lr = DATASET_CONFIGS[dataset].get('lr', 0.001)
    dim = DATASET_CONFIGS[dataset].get('embedding_dim', 16)
    found = False
    for seed in SEEDS:
        model_dir = os.path.join(project_dir, 'best_model', dataset, f'{MODEL_TYPE}_d{dim}_len{maxlen}_lr{lr}_s{seed}')
        if os.path.exists(model_dir):
            found = True
            break
    if not found:
        print(f'ERROR: No SUR model found for any seed in best_model/{dataset}/')
        print(f'Run baseline first: python scripts/run_baseline.py --dataset={dataset}')
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='ml1m',
                        choices=['ml1m', 'cd', 'ml20m'])
    args = parser.parse_args()
    dataset = args.dataset

    project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    results_dir = os.path.join(project_dir, 'results')
    os.makedirs(results_dir, exist_ok=True)
    all_results = {}

    check_sur_model(dataset)

    for config in CONFIGS:
        config_name = f"ext_c_{config['per_user_tau']}"
        if 'n_buckets' in config:
            config_name += f"_b{config['n_buckets']}"

        print(f'\n{"="*60}')
        print(f'Config: {config_name} | dataset={dataset}')
        print(f'{"="*60}')

        config_results = {}
        for seed in SEEDS:
            cmd = build_cmd('tune-gpr', seed, dataset, config)
            run_cmd(cmd)

            cmd = build_cmd('test-gpr', seed, dataset, config)
            output = run_cmd(cmd)
            config_results[seed] = parse_metrics(output)

        all_results[config_name] = {
            'config': config,
            'seed_results': config_results,
        }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_path = os.path.join(results_dir, f'ext_c_{dataset}_{timestamp}.json')
    with open(result_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'\nAll Extension C results saved to {result_path}')


if __name__ == '__main__':
    main()
