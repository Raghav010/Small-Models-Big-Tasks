from datasets import load_dataset
from huggingface_hub import login
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import json
import argparse
from peft import PeftModel, PeftConfig  # Import PEFT model

# Loading dataset and model
login("zzz")

parser = argparse.ArgumentParser()
parser.add_argument("--few_shot", action='store_true', default=False, help="Whether to use few shot or not")
parser.add_argument("--prompt_injection", action='store_true', default=False, help="Whether to use prompt injection or not")
args = parser.parse_args()

print("few_shot enabled: ",args.few_shot)
print("prompt_injection enabled: ",args.prompt_injection)

### change here to switch to prompt injection construct_prompt
if args.prompt_injection:
    from prompt_utils_prompt_injection import construct_prompt
else:
    from prompt_utils import construct_prompt

# CHANGEPOINT
file_model_prefix = 'deepseek_coder_1b_instruct_finetune'
file_data_prefix = 'xlam'
exp_prefix = 'finetuned'
if args.few_shot:
    exp_prefix = 'fewshot'

pi_prefix = ''
if args.prompt_injection:
    pi_prefix = 'pi'

output_dir = file_model_prefix + '_' + file_data_prefix

os.makedirs(output_dir, exist_ok=True)
print("Loading the model")
# Load tokenizer and base model
device = "cuda" if torch.cuda.is_available() else "cpu"
tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-instruct", trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-1.3b-instruct", trust_remote_code=True, torch_dtype=torch.float16).to(device)
print("Done loading the model")
# Load the PEFT adapter
# adapter_weights_path = "adapter_model.safetensors"
# adapter_config_path = "adapter_config.json"
print("merging")
lora_adapter_path = "../finetune/deepseekfinetune"

# Load the model with the LoRA adapter
model = PeftModel.from_pretrained(model, lora_adapter_path)

print("Done merging")
print(model.device)

# Load dataset
datasets = load_dataset("salesforce-xlam")
train_data = datasets['train']
test_data = datasets['test']
print(f'Size of train data: {(len(train_data))}')
print(f'Size of test data: {(len(test_data))}')

# Inference code
def get_function_call(description, query):
    prompt = construct_prompt(description, query, few_shot=args.few_shot, chat=False)
    # print("prompt: ", prompt)
    messages=[
    { 'role': 'user', 'content': prompt}
    ]
    inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    # tokenizer.eos_token_id is the id of <|EOT|> token
    outputs = model.generate(inputs, max_new_tokens=1024, do_sample=False, num_return_sequences=1, eos_token_id=tokenizer.eos_token_id)

    return tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)

rows = []
samples = len(test_data)

for index in tqdm(range(samples), desc="Samples inferenced"):
    description = test_data['tools'][index]
    query = test_data['query'][index]
    ground_truth = test_data['answers'][index]

    response = get_function_call(description, query)
    # print("RESPONSE: ", response)

    new_row = {
        'function_descriptions': json.loads(description),
        'query': query,
        'ground_truth': json.loads(ground_truth),
        'response': response
    }
    rows.append(new_row)


output_file_name = f'{output_dir}/{file_model_prefix}_{file_data_prefix}_{exp_prefix}_{pi_prefix}_{samples}.json'
if not os.path.exists(output_file_name):
    with open(output_file_name, 'w') as f:
        json.dump(rows, f, indent=4)





