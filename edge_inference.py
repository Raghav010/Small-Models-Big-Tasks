from datasets import load_dataset
from huggingface_hub import login
from tqdm import tqdm
import os
import json 
import argparse
import requests



# setting up llama cpp server
# Server side 
# - `./path/to/llama-server -m models/7B/ggml-model.gguf`
# - -c 4096 (except phi2, its 2048)
# - —host 127.0.0.1
# - —port 8080
# - —no-webui

#change these variables as needed------------------------------------------------------------------
model_name = "deepseek"
test_size = 100


# loading dataset------------------------------------------------------------------------------------------------

login("zzz")

parser = argparse.ArgumentParser()
parser.add_argument("--few_shot", action='store_true', default=False, help="Whether to use few shot or not")
parser.add_argument("--prompt_injection", action='store_true', default=False, help="Whether to use prompt injection or not")
args = parser.parse_args()

print("few_shot enabled: ", args.few_shot)
print("prompt_injection enabled: ", args.prompt_injection)

### change here to switch to prompt injection construct_prompt
if args.prompt_injection:
    from prompt_utils_prompt_injection import construct_prompt
else:
    from prompt_utils import construct_prompt

# CHANGEPOINT
file_model_prefix = f'{model_name}_server'
file_data_prefix = 'xlam'
exp_prefix = 'zeroshot'
if args.few_shot:
    exp_prefix = 'fewshot'

pi_prefix = ''
if args.prompt_injection:
    pi_prefix = 'pi'

output_dir = file_model_prefix + '_' + file_data_prefix

os.makedirs(output_dir, exist_ok=True)


# loading dataset
datasets = load_dataset("salesforce-xlam")
train_data = datasets['train']
test_data = datasets['test']
print(f'Size of train data: {len(train_data)}')
print(f'Size of test data: {len(test_data)}')



# inference code ------------------------------------------------------------------------------------------------

def get_function_call(description, query):

    prompt = construct_prompt(description, query, few_shot=args.few_shot, chat=False) # set chat to true if required

    try:
        # Send request to the server
        response = requests.post(
            "http://127.0.0.1:8080/completion",
            json={"prompt": prompt, "stream": False}
        )

        if response.status_code == 200:
            response_json = response.json()
            return response_json.get("content", "")
        else:
            print(f"Server error: {response.status_code}, {response.text}")
            return ""

    except Exception as e:
        print(f"Error occurred: {e}")
        return ""


rows = []
samples = test_size

for index in tqdm(range(samples), desc="Samples inferenced"):
    # Sample data - replace with your actual data retrieval logic
    description = test_data['tools'][index]
    query = test_data['query'][index]
    ground_truth = test_data['answers'][index]

    response = get_function_call(description, query)

    # Append the new row to the list
    new_row = {
        'function_descriptions': json.loads(description),
        'query': query,
        'ground_truth': json.loads(ground_truth),
        'response': response
    }
    rows.append(new_row)



output_file_name = f'{output_dir}/{file_model_prefix}_{file_data_prefix}_{exp_prefix}_{pi_prefix}_{samples}.json'
# check if this file already exists
if not os.path.exists(output_file_name):
    with open(output_file_name, 'w') as f:
        json.dump(rows, f, indent=4)
