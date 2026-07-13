"""Run Extension B: Spatio-Temporal Kernel experiments.

Usage:
    python scripts/run_ext_b.py [--dataset=ml1m|cd|ml20m]
"""

import os
import subprocess
import json
import sys
import argparse
from datetime import datetime

SEEDS = [19, 42, 7]
MODEL_TYPE = 'YDNN'

TAU_VALUES = {
    '7days': 604800,
    '30days': 2592000,
    '90days': 7776000,
    '180days': 15552000,
}

KERNEL_CONFIGS = [
    {'ext_kernel': 'augmented'},
    {'ext_kernel': 'product'},
    {'ext_kernel': 'additive', 'alpha_additive': 0.1},
    {'ext_kernel': 'additive', 'alpha_additive': 0.5},
    {'ext_kernel': 'additive', 'alpha_additive': 1.0},
    {'ext_kernel': 'additive', 'alpha_additive': 2.0},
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
    'decay_type': 'none',  # Best from Ext A Round 2
}


def build_cmd(phase: str, seed: int, dataset: str, tau_kernel: float, kernel_config: dict) -> list:
    cmd = [
        sys.executable, 'run_exp.py',
        f'--p={phase}',
        f'--dataset={dataset}',
        f'--model_type={MODEL_TYPE}',
        f'--random_seed={seed}',
        f'--tau_kernel={tau_kernel}',
        f'--tau_seconds={tau_kernel}',
    ]
    for key, val in {**DATASET_CONFIGS[dataset], **GPR_ARGS}.items():
        cmd.append(f'--{key}={val}')
    for key, val in kernel_config.items():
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

    for kernel_config in KERNEL_CONFIGS:
        for tau_name, tau_val in TAU_VALUES.items():
            config_name = f"ext_b_{kernel_config['ext_kernel']}"
            if 'alpha_additive' in kernel_config:
                config_name += f"_a{kernel_config['alpha_additive']}"
            config_name += f'_{tau_name}'

            print(f'\n{"="*60}')
            print(f'Config: {config_name} | dataset={dataset}')
            print(f'{"="*60}')

            config_results = {}
            for seed in SEEDS:
                cmd = build_cmd('tune-gpr', seed, dataset, tau_val, kernel_config)
                run_cmd(cmd)

                cmd = build_cmd('test-gpr', seed, dataset, tau_val, kernel_config)
                output = run_cmd(cmd)
                config_results[seed] = parse_metrics(output)

            all_results[config_name] = {
                'tau_kernel': tau_val,
                'tau_name': tau_name,
                'kernel_config': kernel_config,
                'seed_results': config_results,
            }

    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    result_path = os.path.join(results_dir, f'ext_b_{dataset}_{timestamp}.json')
    with open(result_path, 'w') as f:
        json.dump(all_results, f, indent=2, default=str)
    print(f'\nAll Extension B results saved to {result_path}')


if __name__ == '__main__':
    main()
