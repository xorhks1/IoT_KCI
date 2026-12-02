"""Paired batch-one FP32 inference benchmark, one model resident at a time."""
import argparse
import datetime
import gc
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

from head_variants import ROOT, VARIANT, ALL_VARIANTS, build_model, load_checkpoint, parameter_counts, conv_linear_macs
from run_one import write_json

os.environ.setdefault('TORCH_HOME', str(ROOT / 'cache/torch'))
os.environ.setdefault('MPLBACKEND', 'Agg')


def gpu_state():
    return subprocess.check_output(['nvidia-smi', '-i', '2',
        '--query-gpu=memory.used,memory.free,utilization.gpu,clocks.sm,power.draw',
        '--format=csv,noheader'], text=True).strip()


def own_gpu_processes():
    rows = subprocess.check_output(['nvidia-smi', '-i', '2',
        '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'], text=True)
    return [row for row in rows.splitlines() if row.strip() and row.split(',')[0].strip() != str(os.getpid())]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', choices=['mvtec', 'visa'], default='mvtec')
    parser.add_argument('--category', default='screw')
    parser.add_argument('--structural-only', action='store_true')
    parser.add_argument('--variant', choices=ALL_VARIANTS, default=VARIANT)
    args = parser.parse_args()
    target_variant = args.variant
    import torch
    from resource_sharing import apply_memory_limit
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    policy = json.loads((ROOT/'reports/resource_policy.json').read_text())
    apply_memory_limit(torch, policy['allocator_limit_gib'])
    base_dir = ROOT/'runs/icpr2024_seed42'/args.dataset/args.category
    light_dir = ROOT/'runs'/f'{target_variant}_seed42'/args.dataset/args.category
    config = json.loads((base_dir/'config.json').read_text())['config']
    if not args.structural_only and not (light_dir/'complete.json').exists():
        raise RuntimeError('Trained candidate required for final benchmark')
    all_results = []
    # Reversed block order reduces warm GPU / ordering bias. Duty-cycle pauses
    # occur outside CUDA timing, so other research retains service windows.
    for repetition, variant in enumerate(['original', target_variant, target_variant, 'original']):
        gc.collect()
        torch.cuda.empty_cache()
        external_before = own_gpu_processes()
        state_before = gpu_state()
        torch.manual_seed(42)
        model = build_model(config, variant)
        if variant == 'original':
            load_checkpoint(model, base_dir/'checkpoint/weights.pt')
        elif not args.structural_only:
            load_checkpoint(model, light_dir/'checkpoint/weights.pt')
        model.eval().to('cuda')
        image = torch.zeros(1, 3, *config['image_size'], device='cuda')
        with torch.no_grad():
            costs = conv_linear_macs(model, image)
            for _ in range(20):
                started = time.monotonic()
                output = model(image)
                del output
                torch.cuda.synchronize()
                time.sleep((time.monotonic()-started)*(1/policy['training_duty_cycle']-1))
            torch.cuda.reset_peak_memory_stats()
            timings = []
            walls = []
            for _ in range(100):
                event_start = torch.cuda.Event(enable_timing=True)
                event_end = torch.cuda.Event(enable_timing=True)
                wall_start = time.monotonic()
                event_start.record()
                output = model(image)
                event_end.record()
                torch.cuda.synchronize()
                wall_elapsed = time.monotonic()-wall_start
                timings.append(event_start.elapsed_time(event_end))
                walls.append(wall_elapsed * 1000)
                del output
                time.sleep(wall_elapsed*(1/policy['training_duty_cycle']-1))
        result = {
            'variant': variant, 'block': repetition, 'parameters': parameter_counts(model),
            'conv_linear_macs': costs, 'latency_ms_median': statistics.median(timings),
            'latency_ms_mean': statistics.mean(timings), 'latency_ms_p95': sorted(timings)[94],
            'synchronized_wall_ms_median': statistics.median(walls),
            'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
            'peak_reserved_bytes': torch.cuda.max_memory_reserved(),
            'full_state_tensor_bytes': sum(v.numel()*v.element_size() for v in model.state_dict().values()),
            'gpu_state_before': state_before, 'gpu_state_after': gpu_state(),
            'other_gpu_processes_before': external_before,
            'other_gpu_processes_after': own_gpu_processes(),
            'raw_latency_ms': timings,
        }
        all_results.append(result)
        print('PROFILE', variant, result['latency_ms_median'], result['peak_allocated_bytes'], flush=True)
        del model, image
        gc.collect()
        torch.cuda.empty_cache()
    summary = {}
    for variant in ['original', target_variant]:
        blocks = [r for r in all_results if r['variant'] == variant]
        latencies = [v for r in blocks for v in r['raw_latency_ms']]
        summary[variant] = {
            'latency_ms_median': statistics.median(latencies),
            'latency_ms_mean': statistics.mean(latencies),
            'latency_ms_p95': sorted(latencies)[189],
            'peak_allocated_bytes': max(r['peak_allocated_bytes'] for r in blocks),
            'parameters': blocks[0]['parameters'], 'conv_linear_macs': blocks[0]['conv_linear_macs'],
            'full_state_tensor_bytes': blocks[0]['full_state_tensor_bytes'],
        }
    base = summary['original']; light = summary[target_variant]
    deltas = {
        'latency_reduction_percent': 100*(1-light['latency_ms_median']/base['latency_ms_median']),
        'peak_allocated_reduction_percent': 100*(1-light['peak_allocated_bytes']/base['peak_allocated_bytes']),
        'parameter_reduction_percent': 100*(1-light['parameters']['total']/base['parameters']['total']),
        'conv_linear_mac_reduction_percent': 100*(1-light['conv_linear_macs']['total']/base['conv_linear_macs']['total']),
    }
    report = {
        'updated_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'gpu': torch.cuda.get_device_name(), 'torch_version': torch.__version__,
        'input_size': config['image_size'], 'batch_size': 1, 'precision': 'FP32',
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_tf32': torch.backends.cudnn.allow_tf32,
        'scope': 'Model forward including anomaly-map postprocessing; no decode, transfer, or sharing sleep',
        'warmup_per_block': 20, 'iterations_per_block': 100, 'order': 'original, light, light, original',
        'structural_only': args.structural_only,
        'variant': target_variant,
        'note': 'Candidate untrained: efficiency feasibility only, no accuracy result' if args.structural_only else
                'Both trained checkpoints; shared-server measurements, compare paired blocks',
        'summary': summary, 'reductions': deltas, 'blocks': all_results,
    }
    report_dir = ROOT/'reports/head_ablation' if target_variant == VARIANT else ROOT/'reports/head_followup'/target_variant
    out = report_dir/('structural_profile.json' if args.structural_only else
        f'profile_{args.dataset}_{args.category}.json')
    write_json(out, report)
    print('SUMMARY', json.dumps(summary), json.dumps(deltas), flush=True)


if __name__ == '__main__':
    main()
