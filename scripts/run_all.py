"""Master script: run ALL experiments with incremental saving and resume support.

Usage:
    python scripts/run_all.py                           # Run everything for ml1m
    python scripts/run_all.py --dataset=cd              # Run everything for cd
    python scripts/run_all.py --only=ext_a --dataset=ml1m  # Only Ext A on ml1m
    python scripts/run_all.py --datasets=ml1m,cd        # Run both datasets sequentially

Saves results incrementally to results/<ext>_<dataset>.json after each config.
Skips configs that already have results in the JSON file (resume-safe).
"""

import subprocess
import sys
import os
import json
import re
import argparse
import time
from datetime import datetime

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_DIR, 'results')

SEEDS = [19, 42, 7]
MODEL_TYPE = 'YDNN'
K_VALUES = [10, 20, 50, 100]

DATASET_CONFIGS = {
    'ml1m': {'embedding_dim': 16, 'lr': 0.001, 'batch_size': 1024,
             'max_iter': 1000, 'test_iter': 50, 'patience': 10, 'maxlen': 175},
    'cd': {'embedding_dim': 16, 'lr': 0.001, 'batch_size': 1024,
           'max_iter': 1000, 'test_iter': 50, 'patience': 10, 'maxlen': 60},
    'ml20m': {'embedding_dim': 16, 'lr': 0.001, 'batch_size': 2048,
              'max_iter': 2000, 'test_iter': 100, 'patience': 15, 'maxlen': 160},
}

GPR_BASE = {
    'kernel_type': 'expon', 'gpr_method': 'ucb',
    'amp': 1.0, 'scale': 0.1, 'gamma': 1.0, 'o_noise': 10.0,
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
        elif line_s.startswith('tail_exposure_test:'):
            vals = line_s.split('tail_exposure_test:')[1].strip()
            metrics['TEI'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
        elif line_s.startswith('exposure_test:'):
            vals = line_s.split('exposure_test:')[1].strip()
            metrics['ED'] = [round(float(v.strip()), 4) for v in vals.split(',') if v.strip()]
    return metrics


def build_cmd(phase: str, seed: int, dataset: str, extra_args: dict = None) -> list:
    cmd = [
        sys.executable, 'run_exp.py',
        f'--p={phase}', f'--dataset={dataset}',
        f'--model_type={MODEL_TYPE}', f'--random_seed={seed}',
    ]
    args = {**DATASET_CONFIGS[dataset], **GPR_BASE}
    if extra_args:
        args.update(extra_args)
    for key, val in args.items():
        cmd.append(f'--{key}={val}')
    return cmd


def run_cmd(cmd: list, label: str = '') -> str:
    print(f'  [{label}] {" ".join(cmd[-6:])}')
    t0 = time.time()
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=PROJECT_DIR)
    elapsed = time.time() - t0
    if result.returncode != 0:
        print(f'  FAILED ({elapsed:.0f}s): {result.stderr[-300:]}')
        return ''
    print(f'  Done ({elapsed:.0f}s)')
    return result.stdout


def save_results(filepath: str, data: dict):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, 'w') as f:
        json.dump(data, f, indent=2)


def load_results(filepath: str) -> dict:
    if os.path.exists(filepath):
        with open(filepath, 'r') as f:
            return json.load(f)
    return {}


def run_config(config_name: str, dataset: str, extra_args: dict,
               results_file: str, results_data: dict,
               phases=('tune-gpr', 'test-gpr')) -> dict:
    """Run tune+test for all seeds on one config. Skip if already in results."""
    if config_name in results_data and all(str(s) in results_data[config_name].get('results', {}) for s in SEEDS):
        print(f'  SKIP (already complete): {config_name}')
        return results_data[config_name]

    if config_name not in results_data:
        results_data[config_name] = {'config': extra_args, 'results': {}}

    for seed in SEEDS:
        seed_key = str(seed)
        if seed_key in results_data[config_name].get('results', {}):
            print(f'  SKIP seed {seed} (already done)')
            continue

        for phase in phases:
            cmd = build_cmd(phase, seed, dataset, extra_args)
            output = run_cmd(cmd, f'{config_name} seed={seed} {phase}')
            if phase == 'test-gpr' and output:
                metrics = parse_metrics(output)
                results_data[config_name]['results'][seed_key] = metrics
                # Incremental save after each seed
                save_results(results_file, results_data)
                print(f'    Metrics: {metrics}')

    return results_data[config_name]


# ── Experiment definitions ──────────────────────────────────────────

def run_baseline(dataset: str):
    """Baseline: train SUR + tune/test GPR for 3 seeds."""
    results_file = os.path.join(RESULTS_DIR, f'baseline_{dataset}.json')
    results_data = load_results(results_file)

    print(f'\n{"#"*60}')
    print(f'# BASELINE | {dataset}')
    print(f'{"#"*60}')

    extra = {'decay': 0.01}

    for seed in SEEDS:
        seed_key = str(seed)
        if seed_key in results_data.get('baseline', {}).get('results', {}):
            print(f'  SKIP baseline seed {seed} (already done)')
            continue

        # Train SUR
        cmd = build_cmd('train-sur', seed, dataset, extra)
        run_cmd(cmd, f'train-sur seed={seed}')

        # Tune GPR
        cmd = build_cmd('tune-gpr', seed, dataset, extra)
        run_cmd(cmd, f'tune-gpr seed={seed}')

        # Test GPR
        cmd = build_cmd('test-gpr', seed, dataset, extra)
        output = run_cmd(cmd, f'test-gpr seed={seed}')

        if output:
            metrics = parse_metrics(output)
            if 'baseline' not in results_data:
                results_data['baseline'] = {'config': extra, 'results': {}}
            results_data['baseline']['results'][seed_key] = metrics
            save_results(results_file, results_data)
            print(f'    Metrics: {metrics}')

    # Also save in the structured format
    results_data['k_values'] = K_VALUES
    results_data['seeds'] = SEEDS
    results_data['dataset'] = dataset
    save_results(results_file, results_data)
    return results_data


def run_ext_a(dataset: str):
    """Extension A: Time-Weighted Observations — tau x decay_type sweep."""
    results_file = os.path.join(RESULTS_DIR, f'ext_a_{dataset}.json')
    results_data = load_results(results_file)

    print(f'\n{"#"*60}')
    print(f'# EXTENSION A | {dataset}')
    print(f'{"#"*60}')

    tau_values = {
        '1day': 86400, '7days': 604800, '30days': 2592000,
        '90days': 7776000, '180days': 15552000,
    }
    decay_types = ['exponential', 'linear', 'none']

    for tau_name, tau_val in tau_values.items():
        for decay_type in decay_types:
            config_name = f'{decay_type}_{tau_name}'
            extra = {
                'time_mode': 'timestamp',
                'tau_seconds': tau_val,
                'decay_type': decay_type,
            }
            run_config(config_name, dataset, extra, results_file, results_data)

    results_data['_meta'] = {'k_values': K_VALUES, 'dataset': dataset, 'extension': 'A'}
    save_results(results_file, results_data)
    return results_data


def run_ext_b(dataset: str):
    """Extension B: Spatio-Temporal Kernels sweep."""
    results_file = os.path.join(RESULTS_DIR, f'ext_b_{dataset}.json')
    results_data = load_results(results_file)

    print(f'\n{"#"*60}')
    print(f'# EXTENSION B | {dataset}')
    print(f'{"#"*60}')

    # tau_kernel is now in [0,1] normalized space (fraction of user's time range)
    tau_values = {
        'tk0.1': 0.1, 'tk0.2': 0.2,
        'tk0.3': 0.3, 'tk0.5': 0.5,
    }
    kernel_configs = [
        {'ext_kernel': 'augmented'},
        {'ext_kernel': 'product'},
        {'ext_kernel': 'additive', 'alpha_additive': 0.001},
        {'ext_kernel': 'additive', 'alpha_additive': 0.01},
        {'ext_kernel': 'additive', 'alpha_additive': 0.05},
        {'ext_kernel': 'additive', 'alpha_additive': 0.1},
    ]

    for kc in kernel_configs:
        for tau_name, tau_val in tau_values.items():
            name_parts = [kc['ext_kernel']]
            if 'alpha_additive' in kc:
                name_parts.append(f"a{kc['alpha_additive']}")
            name_parts.append(tau_name)
            config_name = '_'.join(name_parts)

            extra = {
                'time_mode': 'timestamp',
                'decay_type': 'none',
                'tau_seconds': tau_val,
                'tau_kernel': tau_val,
                **kc,
            }
            run_config(config_name, dataset, extra, results_file, results_data)

    results_data['_meta'] = {'k_values': K_VALUES, 'dataset': dataset, 'extension': 'B'}
    save_results(results_file, results_data)
    return results_data


def run_ext_c(dataset: str):
    """Extension C: Per-User Learned Tau."""
    results_file = os.path.join(RESULTS_DIR, f'ext_c_{dataset}.json')
    results_data = load_results(results_file)

    print(f'\n{"#"*60}')
    print(f'# EXTENSION C | {dataset}')
    print(f'{"#"*60}')

    best_tau = 15552000  # 180 days — best from ML-1M Ext A results

    configs = [
        ('grid_10', {'per_user_tau': 'grid', 'n_tau_candidates': 10}),
        ('bucket_3', {'per_user_tau': 'bucket', 'n_buckets': 3}),
        ('bucket_5', {'per_user_tau': 'bucket', 'n_buckets': 5}),
        ('bucket_10', {'per_user_tau': 'bucket', 'n_buckets': 10}),
    ]

    for config_name, cfg in configs:
        extra = {
            'time_mode': 'timestamp',
            'decay_type': 'exponential',
            'tau_seconds': best_tau,
            **cfg,
        }
        run_config(config_name, dataset, extra, results_file, results_data)

    results_data['_meta'] = {'k_values': K_VALUES, 'dataset': dataset, 'extension': 'C'}
    save_results(results_file, results_data)
    return results_data


# ── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Run all GPR4DUR experiments')
    parser.add_argument('--only', type=str, default=None,
                        choices=['baseline', 'ext_a', 'ext_b', 'ext_c'])
    parser.add_argument('--dataset', type=str, default='ml1m',
                        choices=['ml1m', 'cd', 'ml20m'])
    parser.add_argument('--datasets', type=str, default=None,
                        help='Comma-separated list of datasets (overrides --dataset)')
    args = parser.parse_args()

    datasets = args.datasets.split(',') if args.datasets else [args.dataset]
    os.makedirs(RESULTS_DIR, exist_ok=True)

    runners = {
        'baseline': run_baseline,
        'ext_a': run_ext_a,
        'ext_b': run_ext_b,
        'ext_c': run_ext_c,
    }

    if args.only:
        runners = {args.only: runners[args.only]}

    start_time = time.time()
    for dataset in datasets:
        print(f'\n{"="*60}')
        print(f'  DATASET: {dataset}')
        print(f'{"="*60}')
        for name, runner in runners.items():
            try:
                runner(dataset)
            except Exception as e:
                print(f'\nERROR in {name} ({dataset}): {e}')
                import traceback
                traceback.print_exc()
                continue  # Don't stop — try next experiment

    elapsed = time.time() - start_time
    print(f'\n{"="*60}')
    print(f'ALL EXPERIMENTS COMPLETE ({elapsed/3600:.1f} hours)')
    print(f'Results in: {RESULTS_DIR}/')
    print(f'{"="*60}')


if __name__ == '__main__':
    main()
