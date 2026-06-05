"""Meta script to submit multiple k-shot inference jobs based on experimental config"""

import yaml
import subprocess
import time
import re
import sys
import os
import argparse
from itertools import product
from pathlib import Path

# Get project root from PYTHONPATH
PYTHONPATH = os.getenv("PYTHONPATH")
if not PYTHONPATH:
    raise ValueError("PYTHONPATH environment variable is not set. Please set it before running this script.")

PROJECT_ROOT = Path(PYTHONPATH)
CONFIG_PATH = PROJECT_ROOT / "Config" / "exp_config.yaml"
JOB_SCRIPT = PROJECT_ROOT / "Code" / "script" / "inferencing" / "run_api_inference.job"


def load_config(config_path):
    """Load experimental configuration from YAML file"""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def generate_combinations(config):
    """Generate all combinations of parameters from config"""
    # Extract parameter lists
    models = config.get('model', [])
    seeds = config.get('seed', [])
    orders = config.get('order', [])
    k_shots = config.get('k_shot', [])
    n_samples = config.get('n_sample', [])
    
    # Generate all combinations
    combinations = list(product(models, seeds, orders, k_shots, n_samples))
    
    return combinations


def submit_job(domain, order, k_shot, n_sample, seed, model_name, job_script):
    """Submit a SLURM job and return the job ID"""
    cmd = [
        'sbatch',
        str(job_script),
        str(domain),
        str(order),
        str(k_shot),
        str(n_sample),
        str(seed),
        str(model_name)
    ]
    
    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=True,
            cwd=str(PROJECT_ROOT)
        )
        
        # Parse job ID from output (format: "Submitted batch job 12345")
        match = re.search(r'Submitted batch job (\d+)', result.stdout)
        if match:
            job_id = int(match.group(1))
            return job_id
        else:
            print(f"Warning: Could not parse job ID from output: {result.stdout}")
            return None
            
    except subprocess.CalledProcessError as e:
        print(f"Error submitting job: {e}")
        print(f"stdout: {e.stdout}")
        print(f"stderr: {e.stderr}")
        return None


def is_job_running(job_id):
    """Check if a SLURM job is still running"""
    try:
        result = subprocess.run(
            ['squeue', '-j', str(job_id)],
            capture_output=True,
            text=True,
            check=True
        )
        
        # If job is in queue, squeue will return the job info
        # If job is not in queue, squeue returns empty (job completed or failed)
        return bool(result.stdout.strip() and str(job_id) in result.stdout)
        
    except subprocess.CalledProcessError:
        # If squeue fails, assume job is not running
        return False


def wait_for_job(job_id):
    """Wait for a job to complete"""
    if job_id is None:
        return
    
    print(f"Waiting for job {job_id} to complete...")
    while is_job_running(job_id):
        time.sleep(30)  # Check every 30 seconds
    
    print(f"Job {job_id} has completed.")


def argument_parser():
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="Submit multiple k-shot inference jobs based on experimental config")
    parser.add_argument('--domain', type=str, required=True,
                       help='Domain name (e.g., hatexplain, implicit_hate, latent_hate)')
    return parser.parse_args()


def main():
    """Main function to submit jobs sequentially"""
    args = argument_parser()
    domain = args.domain
    
    print("="*80)
    print("META K-SHOT INFERENCE JOB SUBMISSION")
    print("="*80)
    print(f"Domain: {domain}")
    
    # Load config
    print(f"Loading config from: {CONFIG_PATH}")
    config = load_config(CONFIG_PATH)
    print(f"Config loaded: {config}")
    
    # Generate combinations
    combinations = generate_combinations(config)
    print(f"\nGenerated {len(combinations)} parameter combinations")
    print("="*80)
    
    # Submit jobs sequentially
    for idx, (model, seed, order, k_shot, n_sample) in enumerate(combinations, 1):
        print(f"\n[{idx}/{len(combinations)}] Submitting job with parameters:")
        print(f"  Domain: {domain}")
        print(f"  Order: {order}")
        print(f"  K-shot: {k_shot}")
        print(f"  N-sample: {n_sample}")
        print(f"  Seed: {seed}")
        print(f"  Model: {model}")
        
        # Submit job
        job_id = submit_job(
            domain=domain,
            order=order,
            k_shot=k_shot,
            n_sample=n_sample,
            seed=seed,
            model_name=model,
            job_script=JOB_SCRIPT
        )
        
        if job_id:
            print(f"  ✓ Job submitted successfully! Job ID: {job_id}")
            print(f"  Combination: domain={domain}, order={order}, k_shot={k_shot}, "
                  f"n_sample={n_sample}, seed={seed}, model={model}")
        else:
            print(f"  ✗ Failed to submit job")
            continue
        
        # Wait for job to complete (except for the last one)
        if idx < len(combinations):
            wait_for_job(job_id)
            
            # Wait 60 seconds before submitting next job to avoid rate limits
            print(f"Waiting 60 seconds before submitting next job...")
            time.sleep(60)
        else:
            print(f"Last job submitted. Job ID: {job_id}")
    
    print("\n" + "="*80)
    print("ALL JOBS SUBMITTED")
    print("="*80)


if __name__ == "__main__":
    main()

