import json
from datasets import load_dataset, Dataset
from prompt_utils import construct_prompt
from tqdm import tqdm
from huggingface_hub import login

login("zzz")

# Load the dataset
datasets = load_dataset("salesforce-xlam")
train_data = datasets['train']

# Reformat the data
reformatted_data_instruct = []
reformatted_data_normal = []
for index in tqdm(range(len(train_data)), desc="Reformatting data"):
    # Get the 'tools' and 'query' fields to construct the instruction
    description = train_data['tools'][index]
    query = train_data['query'][index]
    ground_truth = train_data['answers'][index]

    # Construct the instruction using your function
    instruction = construct_prompt(description, query, few_shot=False, chat=False)  # Set few_shot and chat flags as needed

    output = f'{{"tool_calls": {ground_truth}}}'

    # Combine instruction and output into a single plain text string with two new lines between them
    sample = f'{instruction}\n\n{{"tool_calls": {ground_truth}}}'  

    # Append the formatted sample
    reformatted_data_normal.append({
        "sample": sample
    })

    # Append the formatted data
    reformatted_data_instruct.append({
        "instruction": instruction,
        "output": output  # Assuming ground_truth is a JSON-serialized string
    })




# Convert reformatted data to a Dataset object
reformatted_dataset_normal = Dataset.from_dict({
    "sample": [item["sample"] for item in reformatted_data_normal]
})

# Push the dataset to Hugging Face Hub
reformatted_dataset_normal.push_to_hub("salesforce-xlam-finetune-normal", token = "zzz", private = False, split = 'train')


# save reformatted data to a json file
with open("finetune_data_instruct.json", "w") as f:
    json.dump(reformatted_data_instruct, f, indent=4)
