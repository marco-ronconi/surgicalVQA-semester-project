# Marco's-semester-project - SurgicalGPT & Surgical Visual Question Answering

<div style="text-align: center;">
  <img src="figures/SemesterProject_FinalArchitecture.jpg" width="550">
</div>

**Figure:** Model architecture overview.

This project investigates **Surgical Visual Question Answering (VQA)** through two complementary pipelines:

1. **Classification-based LV-GPT model** – a faithful reimplementation of **SurgicalGPT** [1] (https://github.com/lalithjets/SurgicalGPT), where the input question and surgical image are jointly processed by a decoder-only transformer (GPT-2). This model predicts one of several predefined answer classes across the **EndoVis18-VQA**, **Cholec80-VQA**, and **PSI-AVA-VQA** datasets ([1] and [6]).  
2. **Sentence-generation model** – a multimodal VLM based on **LLaMA-3.1-8B** [3] or **Apertus-8B** [2], extended with CLIP [4] visual encoding, Transformer adapters, cross-modal fusion layers, and QLoRA fine-tuning. This model generates **free-form natural language answers** grounded in the visual content.

Both pipelines are trained end-to-end and evaluated on standard metrics (Accuracy/F1 for classification, ROUGE-L and BLEU-4 for generation). The project demonstrates that decoder-only architectures can bridge the gap between closed-set VQA and grounded language generation in surgery.

---

## Project Structure

```text
surgicalgpt/
│
├── dataloaders/                    # Dataset loaders and VQA preprocessing
├── models/                         # All model architectures (LV-GPT, CLIP encoder, adapters, cross-modal layers)
│
├── .gitignore                      # Git exclusion rules
├── README.md                       # Main project documentation
│
├── evaluation.py                   # Evaluation script (ROUGE, BLEU, accuracy, F1, etc.)
├── metrics.py                      # Metric implementations
├── train.py                        # Unified training (classification + generation)
│
└── utils.py                        # Utility functions (text cleaning, normalization, helpers)
```

## Environment Setup

Before running training or evaluation, you need to install the Python environment using the provided `requirements.txt` file.

You can do this either locally or directly on the Euler cluster.  
Below are the recommended steps for both cases.

---

### 1. Create a Virtual Environment (Recommended)

```bash
python3 -m venv surgicalgpt
source surgicalgpt/bin/activate
```

On Euler, replace the path with your home directory:

```bash
python3 -m venv /cluster/home/$USER/.virtualenvs/surgicalgpt
source /cluster/home/$USER/.virtualenvs/surgicalgpt/bin/activate
```

### 2. Upgrade pip

```bash
pip install --upgrade pip
```

### 3. Install Dependencies

All dependencies are listed in requirements.txt.
Install them with:

```bash
pip install -r requirements.txt
```

If some dependencies require GPU-specific wheels (e.g., PyTorch CUDA), ensure your CUDA modules are loaded before installation on Euler:

```bash
module load eth_proxy
module load cuda/12.6.2
```

## Dataset Download & Preparation

This project uses three surgical VQA datasets: **EndoVis18-VQA**, **PSI-AVA-VQA**, and **Cholec80-VQA** ([1] and [6]). All annotations and metadata used in the original SurgicalGPT implementation can be downloaded from the official repository:

➡️ https://github.com/lalithjets/SurgicalGPT

### EndoVis18-VQA
For EndoVis18-VQA, the **labels** are provided by the SurgicalGPT repository, but you must download the **original EndoVis18 dataset** (including RGB frames) from the official challenge website:

➡️ https://endovissub2018-roboticscenesegmentation.grand-challenge.org/

Once downloaded, organize each sequence under datasets/EndoVis-18-VQA/seq_<sequence_number>/vqa/{Classification,Sentence}/ (for labels and text data) and datasets/EndoVis-18-VQA/seq_<sequence_number>/(left,right)_frames for the images.

### Cholec80-VQA
For Cholec80-VQA, only the **VQA annotations** are provided. The raw **Cholec80 videos** must be downloaded separately from the official dataset source and then converted into frames manually.

Frames can be extracted using `ffmpeg`. In this project, we used **1 frame every 4 seconds**:

Organize the extracted frames and VQA text files under:

datasets/Cholec80-VQA/Classification/<sequence_number>/ (for text) and datasets/Cholec80-VQA/cropped_image/<sequence_number>/ (for images).

### PSI-AVA-VQA

For PSI-AVA-VQA, the SurgicalGPT repository provides annotations but not the original video frames. The frames can be downloaded from the TAPIR dataset release:

https://github.com/BCV-Uniandes/TAPIR?tab=readme-ov-file

After downloading, place the Train/Val split files under:

datasets/PSI-AVA-VQA/Train/*.txt
datasets/PSI-AVA-VQA/Val/*.txt

and ensure the corresponding image files are reachable from the paths specified in those annotation files.

### Further comments

In the case of errors in paths, follow the corresponding folder structure which is reported in the dataloader creation inside train.py


## Training

This project supports two main training modes:

- **Sentence generation** with a LLaMA-based multimodal VQA model.
- **Classification** with an LV-GPT architecture (e.g., ResNet-18 backbone).

You can either:
1. Request interactive resources with `srun` and launch training from a shell, or  
2. Wrap the same commands inside an `sbatch` script.

Below we show the interactive (`srun`) usage; converting to `sbatch` just means putting the same commands in a `.sbatch` file with the appropriate `#SBATCH` header.

---

### 1. Sentence Generation Training

#### 1.1. Request resources (interactive session)

From a login node on Euler:

```bash
srun -A ls_hilli \
     -n 8 \
     --mem-per-cpu=16000 \
     --gpus=a100_80gb:2 \
     --time=02:00:00 \
     --pty bash
```

#### 2.2. Run Code

```bash
# Load modules
module load eth_proxy
module load cuda/12.6.2

# Activate your virtualenv
source path/to/your/env

# Go to project directory (optional if not already there)
cd path/to/your/folder

# Launch multi-GPU training with torchrun
torchrun --nproc_per_node=2 --master_port=29501 train.py  \
  --task generation \
  --model_version llama \
  --dataset m18_generation \
  --save_dir ckpts/m18_LLAMA8B_0.01PLW_0.0Contrastive_8Adapter_4CrossModal_NOCLS \
  --batch_size 16 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.1 \
  --lora_targets q_proj v_proj k_proj o_proj gate_proj up_proj down_proj \
  --epochs 10 \
  --lr 5e-6 \
  --weight_decay 1e-2 \
  --grad_clip 20.0 \
  --max_prompt_len 200 \
  --padding_side left \
  --llama_model_name meta-llama/Meta-Llama-3.1-8B \
  --compute_dtype bfloat16 \
  --grad_accum_steps 4 \
  --save_output True \
  --two_phase_training False \
  --max_new_tokens 40 \
  --num_beams 1 \
  --temperature 0 \
  --top_p 1.0 \
  --do_sample False \
  --lora_lr 5e-6 \
  --vision_lr 1e-5 \
  --use_pooler False \
  --use_adapter True \
  --add_context True \
  --prompt_loss_weight 0.01 \
  --contrastive_loss_weight 0.0 \
  --use_crossmodal True \
  --log_every_steps 1 \
  --num_workers 4 \
  --num_cross_layers 4
```

**Note:** To run this via sbatch, place the module load, source and torchrun ... lines into a train_generation.sbatch file and add the corresponding #SBATCH directives for account, GPUs, time, etc.

### 2. Classification Training

#### 2.1. Request resources (interactive session)

From a login node on Euler:

```bash
srun -A ls_hilli \
     -n 8 \
     --mem-per-cpu=16000 \
     --gpus=a100_80gb:2 \
     --time=02:00:00 \
     --pty bash
```

#### 2.2. Run code

```bash
# Load modules
module load eth_proxy
module load cuda/12.6.2

# Activate your virtualenv
source /cluster/home/mronconi/.virtualenvs/surgicalgpt/bin/activate

# Go to project directory (optional)
cd /cluster/project/hilliges/mronconi/surgicalgpt

# Launch classification training
python train.py \
  --task classification \
  --model_version rs18 \
  --model_subversion v0 \
  --dataset c80 \
  --save_dir ckpts/c80_rs18_v0_btv2 \
  --batch_size 32 \
  --epochs 20 \
  --lr 1e-5 \
  --weight_decay 1e-2 \
  --grad_clip 1.0 \
  --tokenizer_version btv2 \
  --max_length 30 \
  --visual_pos_emb zeros
```

**Note:** As before, to run this non-interactively, copy the commands into an sbatch script such as train_classification.sbatch

## Evaluation

After training, you can evaluate a checkpoint with evaluation.py. Below is an example sbatch script for evaluating a LLaMA-based generation model.

```bash
#!/bin/bash
#SBATCH -A ls_hilli
#SBATCH -n 4
#SBATCH --mem-per-cpu=4000
#SBATCH --gpus=a100_80gb:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x.out
#SBATCH --error=logs/%x.err
#SBATCH --job-name=evaluate_llama_version

set -euo pipefail
source ~/.bashrc

module load eth_proxy
module load cuda/12.6.2

source path/to/your/env

PROJECT_DIR=path/to/your/folder
LOG_DIR=$PWD/logs
mkdir -p "$LOG_DIR"

python "$PROJECT_DIR/evaluation.py" \
  --save_output True \
  --save_dir ckpts/trial2_1611 \
  --checkpoint ckpts/m18_LLaMA8B_0.0PLW_0.0Contrastive_1CrossModal/checkpoint_m18_LLaMA8B_0.0PLW_0.0Contrastive_1CrossModal_llama.pth.tar \
  --batch_size 16 \
  --dataset m18_generation
```

## Checkpoint Evaluation

Once you have trained a model and saved a checkpoint, you can evaluate it using the `evaluation.py` script. The script supports both **classification** (LV-GPT) and **sentence generation** (LLaMA-based VLM) checkpoints and automatically selects the correct evaluation branch based on the configuration stored in the checkpoint.

The main arguments are:

- `--checkpoint`: **(required)** path to the `.pth.tar` checkpoint file.
- `--save_dir`: directory where evaluation outputs (CSV, logs) will be stored.
- `--dataset`: which dataset to evaluate on (`m18`, `c80`, `psi`, `m18_generation`).
- `--batch_size`: batch size for evaluation.
- `--num_workers`: number of dataloader workers.
- `--save_output`: whether to dump predictions and references to disk (as `.txt`/`.csv`).

> **Note:** The dataset folder structure must follow the `datasets/...` paths described in the *Dataset Directory Structure* section, otherwise the dataloaders will not find the `.txt` files or frames.

### 1. Evaluating a Classification Checkpoint (LV-GPT)

Example for evaluating a classification model on **Cholec80-VQA**:

```bash
python evaluation.py \
  --checkpoint ckpts/m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS/checkpoint_m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS_llama.pth.tar \
  --save_dir ckpts/m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS \
  --dataset m18_generation \
  --batch_size 32 \
  --num_workers 4 \
  --save_output True
```

### 2. Resuming Training from a Checkpoint


You can also resume training from a previously saved checkpoint using the train.py script and the --checkpoint argument. This is supported for both classification and sentence generation.

Example: resume LLaMA-based sentence generation on EndoVis18-VQA:

```bash
python train.py \
  --task generation \
  --model_version llama \
  --dataset m18_generation \
  --save_dir ckpts/m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS \
  --checkpoint ckpts/m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS/checkpoint_m18_LLaMA8B_0.0PLW_0.0Contrastive_8Adapter_4CrossModal_NoCLS_llama.pth.tar \
  --epochs 10
```


## References

[1] *SurgicalGPT: End-to-End Language-Vision GPT for Visual Question Answering in Surgery*, Seenivasan et al. (2023) — https://github.com/lalithjets/SurgicalGPT  
[2] *"Apertus: Democratizing Open and Compliant LLMs for Global Language Environments"* (arXiv:2509.14233) — https://arxiv.org/abs/2509.14233  
[3] *"The Llama 3 Herd of Models (arXiv:2407.21783) — https://arxiv.org/abs/2407.21783"*  
[4] *"Learning Transferable Visual Models From Natural Language Supervision*" (arXiv:2103.00020) — https://arxiv.org/pdf/2103.00020  
[5] *"Deep Residual Learning for Image Recognition*" (arXiv:1512.03385) — https://arxiv.org/abs/1512.03385
[6] *"Surgical-VQA: Visual Question Answering in Surgical Scenes using Transformer"* (arXiv:2206.11053) —   https://arxiv.org/abs/2206.11053
