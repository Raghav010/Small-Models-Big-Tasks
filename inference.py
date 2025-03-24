
from datasets import load_dataset
from huggingface_hub import login
from tqdm import tqdm
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import os
import json 
import argparse




# loading dataset and model------------------------------------------------------------------------------------------------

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
file_model_prefix = 'stablecode3b'
file_data_prefix = 'xlam'
exp_prefix = 'zeroshot'
if args.few_shot:
    exp_prefix = 'fewshot'

pi_prefix = ''
if args.prompt_injection:
    pi_prefix = 'pi'

output_dir = file_model_prefix + '_' + file_data_prefix

os.makedirs(output_dir, exist_ok=True)


# CHANGEPOINT
#tokenizer = AutoTokenizer.from_pretrained("google/gemma-1.1-2b-it")
#model = AutoModelForCausalLM.from_pretrained(
#    "google/gemma-1.1-2b-it",
#    torch_dtype=torch.bfloat16
#)

# tokenizer = AutoTokenizer.from_pretrained("microsoft/Phi-3-mini-4k-instruct", trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained("microsoft/Phi-3-mini-4k-instruct", trust_remote_code=True, cache_dir='/scratch//scratch')

# tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/deepseek-coder-1.3b-instruct", trust_remote_code=True)
# model = AutoModelForCausalLM.from_pretrained("deepseek-ai/deepseek-coder-1.3b-instruct", trust_remote_code=True, torch_dtype=torch.float16).cuda()

# tokenizer = AutoTokenizer.from_pretrained("bigcode/starcoder2-3b")
# model = AutoModelForCausalLM.from_pretrained("bigcode/starcoder2-3b").to("cuda")

# model = AutoModelForCausalLM.from_pretrained("microsoft/phi-2", torch_dtype="auto", trust_remote_code=True).cuda()
# tokenizer = AutoTokenizer.from_pretrained("microsoft/phi-2", trust_remote_code=True)

tokenizer = AutoTokenizer.from_pretrained("stabilityai/stable-code-3b")
model = AutoModelForCausalLM.from_pretrained(
  "stabilityai/stable-code-3b",
#   trust_remote_code=True,
  torch_dtype=torch.float16,
#   attn_implementation="flash_attention_2",
).to("cuda")

print(model.device)

datasets = load_dataset("salesforce-xlam")
train_data = datasets['train']
test_data = datasets['test']
print(f'Size of train data: {(len(train_data))}')
print(f'Size of test data: {(len(test_data))}')






# ineference code ------------------------------------------------------------------------------------------------



def get_function_call(description, query):

    
    # CHANGEPOINT (few_shot, chat)
    prompt = construct_prompt(description, query, few_shot=args.few_shot, chat=False) # set chat to true for deepseek
    # print(prompt)

    # CHANGEPOINT
    # phi2 ------------------------------------------
    # try:
    #     input_ids = tokenizer(prompt, return_tensors="pt", return_attention_mask=False).to(model.device)
    #     outputs = model.generate(**input_ids, do_sample = False, max_new_tokens = 1024)
    #     return tokenizer.decode(outputs[0]).split("[END OF QUERY]")[-1]
    # except Exception as e:
    #     print(f'Error occured {e}')
    #     return ""

    # starcoder2 --------------------------------------
    # try:
    #     inputs = tokenizer.encode(prompt, return_tensors="pt").to("cuda")
    #     outputs = model.generate(inputs, max_new_tokens=1024, do_sample=False)
    #     return tokenizer.decode(outputs[0])
    # except Exception as e:
    #     print(f'Error occured {e}')
    #     return ""

    # # stablecode3b --------------------------------------
    try:
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
        tokens = model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        return tokenizer.decode(tokens[0], skip_special_tokens=True).split("[END OF QUERY]")[-1]
    except Exception as e:
        print(f'Error occured {e}')
        return ""


    # deepseek coder --------------------------------------
    # inputs = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, return_tensors="pt").to(model.device)
    # # tokenizer.eos_token_id is the id of <|EOT|> token
    # outputs = model.generate(inputs, max_new_tokens=1024, do_sample=False, num_return_sequences=1, eos_token_id=tokenizer.eos_token_id)

    # return tokenizer.decode(outputs[0][len(inputs[0]):], skip_special_tokens=True)





rows = []
samples = len(test_data)


for index in tqdm(range(samples), desc="Samples inferenced"):
    # Sample data - replace with your actual data retrieval logic
    description = test_data['tools'][index]
    query = test_data['query'][index]
    ground_truth = test_data['answers'][index]
    

    response = get_function_call(description, query)
    # print(response)

    # Append the new row to the list
    new_row = {
        'function_descriptions': json.loads(description),
        'query': query,
        'ground_truth': json.loads(ground_truth),
        'response': response
    }
    rows.append(new_row)

    # if index % 10 ==0:
    #     output_file_name = f'{output_dir}/{file_model_prefix}_{file_data_prefix}_{index}.json'
    #     with open(output_file_name, 'w') as f:
    #         json.dump(rows, f, indent=4)

       


output_file_name = f'{output_dir}/{file_model_prefix}_{file_data_prefix}_{exp_prefix}_{pi_prefix}_{samples}.json'
# check if this file already exists
if not os.path.exists(output_file_name):
    with open(output_file_name, 'w') as f:
        json.dump(rows, f, indent=4)

