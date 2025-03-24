# Small-Models-Big-Tasks

This repository contains code for running inference with various language models and evaluating their performance on the XLAM dataset for function calling tasks.

## Project Structure

The project consists of the following main files:
- `inference.py`: Run inference using Hugging Face models on GPU
- `edge_inference.py`: Run inference using server-based models (e.g., llama.cpp)
- `evaluate.py`: Evaluate model outputs against ground truth
- `prompt_utils.py`: Contains prompt construction utilities
- `prompt_utils_prompt_injection.py`: Contains prompt injection-based utilities
- `cleaner.py`: Cleans and formats model outputs for evaluation

## Setup and Requirements

### Prerequisites
1. Hugging Face account with API token
2. Required Python packages:
   ```
   datasets
   huggingface_hub
   tqdm
   torch
   transformers
   sklearn
   requests
   ```

3. For `edge_inference.py`, a running llama.cpp server is required

### Installation

```bash
pip install datasets huggingface_hub tqdm torch transformers sklearn requests
```

## Running Inference

### Using Hugging Face models (`inference.py`)

This script loads models from Hugging Face and runs inference on the XLAM dataset:

```bash
# Basic zero-shot inference
python inference.py

# Few-shot inference
python inference.py --few_shot

# With prompt injection
python inference.py --prompt_injection

# Combining flags
python inference.py --few_shot --prompt_injection
```

### Using server models (`edge_inference.py`)

This script connects to a locally running llama.cpp server to run inference:

```bash
# First start a llama.cpp server (example)
# ./path/to/llama-server -m models/7B/ggml-model.gguf -c 4096 --host 127.0.0.1 --port 8080 --no-webui

# Then run inference
python edge_inference.py

# Support same flags as inference.py
python edge_inference.py --few_shot
python edge_inference.py --prompt_injection
```

You can modify the model name and test size directly in the script at the top:
```python
model_name = "deepseek"  # Change to your model name
test_size = 100          # Change test size
```

## Running Evaluation

After running inference, you can evaluate the results:

```bash
python evaluate.py --test_output_file [path_to_output_file] --output_dir [directory_for_results]

# Example
python evaluate.py --test_output_file stablecode3b_xlam/stablecode3b_xlam_zeroshot__100.json --output_dir stablecode3b_xlam/

# Using extra cleaning for model outputs
python evaluate.py --test_output_file stablecode3b_xlam/stablecode3b_xlam_zeroshot__100.json --output_dir stablecode3b_xlam/ --extraclean

# For testing purposes
python evaluate.py --test_output_file stablecode3b_xlam/stablecode3b_xlam_zeroshot__100.json --output_dir stablecode3b_xlam/ --test
```

## Output Structure

Inference outputs are saved as JSON files in the format:
```
{model_prefix}_{dataset_prefix}/{model_prefix}_{dataset_prefix}_{exp_prefix}_{pi_prefix}_{samples}.json
```

Example: `stablecode3b_xlam/stablecode3b_xlam_zeroshot__100.json`

Evaluation results are saved in:
1. Basic metrics: `{output_dir}/{test_output_file_without_extension}_evaluation_results.json`
2. Detailed metrics: `{output_dir}/{test_output_file_without_extension}_Granularevaluation_results.json`

## Customization

- To use different models, modify the model loading section in `inference.py`
- To change the dataset, modify the dataset loading section
- To modify prompts, edit the `prompt_utils.py` or `prompt_utils_prompt_injection.py` files


conda env create -f env.yml