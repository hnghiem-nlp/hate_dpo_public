# SMARTER: A Data-efficient Framework to Improve Toxicity Detection with Explanation via Self-augmenting Large Language Models

This repository contains the code for [SMARTER](https://arxiv.org/abs/2509.15174), a data-efficient framework that improves toxicity detection with explanations using self-augmenting LLMs. The approach applies SFT, DPO, and KTO alignment to improve hate speech classification with chain-of-thought explanations.

## Project Structure

```
.
├── Code/
│   ├── analysis/        # Evaluation and result compilation scripts
│   ├── inference/       # Model inference (local models + API)
│   ├── trainer/         # SFT, DPO, KTO training scripts
│   ├── utils/           # Shared utilities (data, prompts, model loading, generation)
│   ├── style/           # Style classification module
│   ├── test/            # Test scripts
│   └── script/          # SLURM job submission scripts
├── Config/              # Training and experiment configurations
├── requirements.txt     # Python dependencies
└── install_packages.sh  # Environment setup script
```

## Setup

### 1. Environment

```bash
conda create -n smarter python=3.10
conda activate smarter
pip install -r requirements.txt
```

### 2. Environment Variables

Set these before running any scripts:

```bash
# Project root (used by SLURM scripts)
export PROJECT_ROOT="/path/to/this/repo"

# HuggingFace cache directory (optional, defaults to ~/.cache/huggingface)
export HF_HOME="/path/to/hf/cache"

# HuggingFace token (required for gated models like Llama)
export HF_TOKEN="your_huggingface_token"

# OpenAI API key (required for GPT-based inference)
export OPENAI_API_KEY="your_openai_api_key"

# Python path
export PYTHONPATH="$PROJECT_ROOT"
```

## Data

This repository does not include the datasets directly. The experiments use the following datasets, which should be obtained from their original sources:

- **HateXplain**: [https://github.com/hate-alert/HateXplain](https://github.com/hate-alert/HateXplain)
- **Implicit Hate Corpus**: [https://github.com/GT-SALT/implicit-hate](https://github.com/GT-SALT/implicit-hate)
- **Latent Hatred**: [https://github.com/GT-SALT/latent-hatred](https://github.com/GT-SALT/latent-hatred)

Place the processed datasets in a `Data/` directory at the project root.

## Usage

### K-Shot Inference (API models)

```bash
python Code/inference/kshot_inference.py \
  --domain hatexplain \
  --k_shot 16 \
  --seed 42 \
  --n_sample 200 \
  --model_name "gpt-4o-mini" \
  --order random
```

### K-Shot Inference (Local models via vLLM)

First, launch a vLLM server:

```bash
python -m vllm.entrypoints.openai.api_server \
  --model "path/to/your/model" \
  --host 0.0.0.0 --port 8500 \
  --max-model-len 2304 --gpu-memory-utilization 0.8
```

Then run inference:

```bash
python Code/inference/kshot_inference.py \
  --domain hatexplain \
  --k_shot 16 \
  --seed 42 \
  --n_sample 0 \
  --model_name "path/to/your/model" \
  --order label \
  --port 8500
```

### Batch Inference (Meta script)

```bash
python Code/inference/meta_kshot_inference.py --domain hatexplain
```

See `Config/exp_config.yaml` for configurable parameters (models, seeds, k-shot values).

### Training

SFT training:
```bash
sbatch Code/script/training/run_sft_trainer.job
```

DPO/KTO alignment:
```bash
sbatch Code/script/training/run_dpo_trainer.job
sbatch Code/script/training/run_kto_trainer.job
```

### Evaluation

```bash
python Code/analysis/run_cls_evaluation.py \
  --data_path Data/testing \
  --model_name "your-model-name" \
  --batch_size 32
```

## Configuration

Training hyperparameters are stored in `Config/`:
- `sft_config.json` — SFT training configurations
- `dpo_config.json` — DPO training configurations
- `kto_config.json` — KTO training configurations
- `lora_config.json` — LoRA adapter settings
- `generation_config.json` — Generation parameters
- `exp_config.yaml` — Experiment grid (models, seeds, k-shot values)

## Citation

If you find this work useful, please cite our paper:
```bibtex
@article{Nghiem2025,
  title={SMARTER: A Data-efficient Framework to Improve Toxicity Detection with Explanation via Self-augmenting Large Language Models},
  author={Nghiem, Huy and Sachdeva, Advik and Daum\'e, Hal},
  year={2025},
  eprint={2509.15174},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for details.
