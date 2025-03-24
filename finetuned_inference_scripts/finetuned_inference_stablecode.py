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
file_model_prefix = 'stablecode_finetune'
file_data_prefix = 'xlam'
exp_prefix = 'finetuned'
if args.few_shot:
    exp_prefix = 'fewshot'

pi_prefix = ''
if args.prompt_injection:
    pi_prefix = 'pi'

output_dir = file_model_prefix + '_' + file_data_prefix
print("Output dir: ", output_dir)

os.makedirs(output_dir, exist_ok=True)
print("Loading the model")
# Load tokenizer and base model
device = "cuda" if torch.cuda.is_available() else "cpu"
# tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct", trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained("microsoft/Phi-3-mini-4k-instruct", trust_remote_code=True, torch_dtype=torch.float16, cache_dir='/scratch//scratch')
# model = AutoModelForCausalLM.from_pretrained( 
#    "microsoft/Phi-3-mini-4k-instruct",  
#    device_map="cuda",  
#    torch_dtype="auto",  
#    trust_remote_code=True,  
#    cache_dir='/scratch//scratch'
# )

tokenizer = AutoTokenizer.from_pretrained("stabilityai/stable-code-3b")
model = AutoModelForCausalLM.from_pretrained(
 "stabilityai/stable-code-3b",
  trust_remote_code=True,
 torch_dtype=torch.float16
#   attn_implementation="flash_attention_2,
).to("cuda")
# tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
tokenizer.model_max_length = 4000
tokenizer.pad_token = tokenizer.unk_token  # use unk rather than eos token to prevent endless generation
tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
tokenizer.padding_side = 'right'
print("Done loading the model")
# Load the PEFT adapter

print("merging")
lora_adapter_path = "../finetune/stablecodefinetune"

# Load the model with the LoRA adapter
model = PeftModel.from_pretrained(model, lora_adapter_path)

print("Done merging")
print("Model on: ", model.device)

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

    ################### DEEPSEEK ##################
    messages=[{'role':'user','content':prompt}]
    # inputs = tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(model.device)
    # # tokenizer.eos_token_id is the id of <|EOT|> token
    # outputs = model.generate(inputs, max_new_tokens=1024, do_sample=False, num_return_sequences=1, eos_token_id=tokenizer.eos_token_id)

    # return tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)
    # try:
    #     input_ids = tokenizer.apply_chat_template(messages,  return_attention_mask=False, add_generation_prompt=True, return_tensors="pt").to(model.device)
    #     input_ids = {'input_ids': input_ids}
    #     input_ids1 = tokenizer(prompt, return_tensors="pt", return_attention_mask=False).to(model.device)
    #     # print("chat applied: ", type(input_ids))
    #     # print("regular hf applied: ", type(input_ids1))
    #     outputs = model.generate(**input_ids, do_sample = False, max_new_tokens = 1024)
    #     return tokenizer.decode(outputs[0]).split("[END OF QUERY]")[1]
    # except Exception as e:
    #     print(f'Error occured {e}')
    #     return ""
    # phi2 ------------------------------------------
    try:
        prompt_ = f'Instruct: {prompt}\nOutput: '
        input_ids = tokenizer(prompt_, return_tensors="pt", return_attention_mask=False).to(model.device)
        outputs = model.generate(**input_ids, do_sample = False, max_new_tokens = 1024)
        return tokenizer.decode(outputs[0]).split("Output:")[1]
    except Exception as e:
        print(f'Error occured {e}')
        return ""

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

    # if index==5:
    #     break

output_file_name = f'{output_dir}/{file_model_prefix}_{file_data_prefix}_{exp_prefix}_{pi_prefix}_{samples}.json'
if not os.path.exists(output_file_name):
    with open(output_file_name, 'w') as f:
        json.dump(rows, f, indent=4)




