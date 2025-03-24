import sys
import logging

import os
import wandb
from typing import Optional, Dict, Sequence
import datasets
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import torch
import transformers
from trl import SFTTrainer, DataCollatorForCompletionOnlyLM, SFTConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from dataclasses import dataclass, field



"""
INSTRUCTIONS for running finetune.py
In finetune.sh
Change max_seq_length
Change model name
create model directory and change model directory(OUTPUT_PATH)

In finetune.py
uncomment all the phi2/model_specific config parts
FOR TESTING uncomment the ################## Getting trainable parameters ################## part and the exit(0) to see the number of trainable params, when running comment these parts again
check if the some error is popping up or its saying the "the response template was not found, this instance will be ignored in loss calculation"

run ./finetune.sh
"""





"""
INSTRUCTIONS for setting up the environment
A simple example on using SFTTrainer and Accelerate to finetune Phi-3 models. For
a more advanced example, please follow HF alignment-handbook/scripts/run_sft.py.
This example has utilized DeepSpeed ZeRO3 offload to reduce the memory usage. The
script can be run on V100 or later generation GPUs. Here are some suggestions on 
futher reducing memory consumption:
    - reduce batch size
    - decrease lora dimension
    - restrict lora target modules
Please follow these steps to run the script:
1. Install dependencies: 
    conda install -c conda-forge accelerate
    pip3 install -i https://pypi.org/simple/ bitsandbytes
    pip3 install peft transformers trl datasets
    pip3 install deepspeed
    pip install wandb flash-attn
2. Setup accelerate and deepspeed config based on the machine used (only say yes to the params seen here in the example config):
    accelerate config
Here is a sample config for deepspeed zero3:
    compute_environment: LOCAL_MACHINE
    debug: false
    deepspeed_config:
      gradient_accumulation_steps: 1
      offload_optimizer_device: none
      offload_param_device: none
      zero3_init_flag: true
      zero3_save_16bit_model: true
      zero_stage: 3
    distributed_type: DEEPSPEED
    downcast_bf16: 'no'
    enable_cpu_affinity: false
    machine_rank: 0
    main_training_function: main
    mixed_precision: bf16
    num_machines: 1
    num_processes: 4 -> Number of gpus in parallel
    rdzv_backend: static
    same_network: true
    tpu_env: []
    tpu_use_cluster: false
    tpu_use_sudo: false
    use_cpu: false
3. check accelerate config:
    accelerate env
4. Change the necessary parts of this code for a specific model like data loading/preprocessing/model/tokenizer and wandb API key
5. Run the shell script with the required arguments:
   ./finetune.sh
"""

# put an eval dataset? when to stop finetuning?

logger = logging.getLogger(__name__)

# Set the W&B API key directly
os.environ["WANDB_API_KEY"] = "zz"

# Now initialize W&B
wandb.login()

###################
# Hyper-parameters
###################

# specifies the model in use
@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = field(default="deepseek-ai/deepseek-coder-6.7b-instruct")

# training data path
@dataclass
class DataArguments:
    data_path: str = field(default=None, metadata={"help": "Path to the training data."})


# change this based on your model
# check the percentage of trainable params
peft_config = {
    "r": 8, # 16
    "lora_alpha": 8, # 32
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": "all-linear", # "all-linear", ["q_proj", "v_proj"]
    "modules_to_save": None,
}

parser = transformers.HfArgumentParser((ModelArguments, DataArguments, SFTConfig))
model_args, data_args, training_args = parser.parse_args_into_dataclasses()
peft_conf = LoraConfig(**peft_config)


###############
# Setup logging
###############
logging.basicConfig(
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log_level = training_args.get_process_log_level()
logger.setLevel(log_level)
datasets.utils.logging.set_verbosity(log_level)
transformers.utils.logging.set_verbosity(log_level)
transformers.utils.logging.enable_default_handler()
transformers.utils.logging.enable_explicit_format()

# # Log on each process a small summary
# logger.warning(
#     f"Process rank: {training_args.local_rank}, device: {training_args.device}, n_gpu: {training_args.n_gpu}"
#     + f" distributed training: {bool(training_args.local_rank != -1)}, 16-bits training: {training_args.fp16}"
# )
logger.info(f"Training/evaluation parameters {training_args}")
logger.info(f"PEFT parameters {peft_conf}")


################
# Model and tokenizer Loading
# change this based on the model
################

#################################################### DeepSeek config ####################################################

# # quantized
# # nf4_config = BitsAndBytesConfig(
# #   load_in_4bit=True,
# #   bnb_4bit_quant_type="nf4",
# #   bnb_4bit_use_double_quant=True,
# #   bnb_4bit_compute_dtype=torch.bfloat16
# # )


# # loading at mixed precision (bf16)
# model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path,
#                                              torch_dtype = torch.bfloat16,
#                                             #  quantization_config=nf4_config,
#                                              ) # change this to quantized training?
# # model.gradient_checkpointing_enable(use_reentrant=False)



# # set padding side to right
# tokenizer = AutoTokenizer.from_pretrained(
#         model_args.model_name_or_path,
#         model_max_length=training_args.max_seq_length,
#         padding_side="right",
#         use_fast=True,
#         trust_remote_code=True
#     )



#################################################### Phi3 config ####################################################
# model_kwargs = dict(
#     use_cache=False,
#     trust_remote_code=True,
#     attn_implementation="flash_attention_2",  # loading the model with flash-attenstion support
#     torch_dtype=torch.bfloat16,
#     device_map=None
# )
# model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, **model_kwargs)
# tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
# tokenizer.model_max_length = training_args.max_seq_length
# tokenizer.pad_token = tokenizer.unk_token  # use unk rather than eos token to prevent endless generation
# tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
# tokenizer.padding_side = 'right'


######################### Phi2 config #########################
# model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, torch_dtype=torch.bfloat16, attn_implementation="flash_attention_2", trust_remote_code=True)
# tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
# tokenizer.model_max_length = training_args.max_seq_length
# tokenizer.pad_token = tokenizer.unk_token  # use unk rather than eos token to prevent endless generation
# tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
# tokenizer.padding_side = 'right'



################## Starcoder2 config ##################
model = AutoModelForCausalLM.from_pretrained(model_args.model_name_or_path, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
tokenizer.model_max_length = training_args.max_seq_length
tokenizer.pad_token = tokenizer.unk_token  # use unk rather than eos token to prevent endless generation
tokenizer.pad_token_id = tokenizer.convert_tokens_to_ids(tokenizer.pad_token)
tokenizer.padding_side = 'right'


################## Getting trainable parameters ##################
# peftmodel = get_peft_model(model, peft_conf)
# peftmodel.print_trainable_parameters()


print(tokenizer.model_max_length)
print("PAD Token:", tokenizer.pad_token, tokenizer.pad_token_id)
print("BOS Token", tokenizer.bos_token, tokenizer.bos_token_id)
print("EOS Token", tokenizer.eos_token, tokenizer.eos_token_id)
print(tokenizer.padding_side)
# exit(0)


##################
# Data Processing
# change this based on the model
##################

def format_data(example, tokenizer):
    instruction = example["instruction"]
    output = example["output"]

    ### DeepSeek config ###
    # EOT_TOKEN = "<|EOT|>"
    # example[training_args.dataset_text_field] = f'### Instruction: {instruction}\n ### Response: {output}\n{EOT_TOKEN}'
    
    
    ### Phi3 config ###
    # m = [{'role':'user','content':instruction}, {'role':'assistant','content':output}]
    # example[training_args.dataset_text_field] = tokenizer.apply_chat_template(
    #     m, tokenize=False, add_generation_prompt=False)
    
    ### Phi2 config and starcoder2 config###
    example[training_args.dataset_text_field] = f'Instruct: {instruction}\nOutput: {output}'

    return example


raw_train_datasets = load_dataset(
        'json',
        data_files=data_args.data_path,
        split="train",
    )

# val dataset
splits = raw_train_datasets.train_test_split(test_size=5000, seed=42)
train_dataset = splits['train'].map( # put batch size here?
        format_data,
        num_proc=32, # may not be necessary until batch size is set
        remove_columns=raw_train_datasets.column_names,
        load_from_cache_file=True, # not args.overwrite_cache
        fn_kwargs={"tokenizer": tokenizer},
        desc="Running Encoding for train"
    )
val_dataset = splits['test'].map( # put batch size here?
        format_data,
        num_proc=32, # may not be necessary until batch size is set
        remove_columns=raw_train_datasets.column_names,
        load_from_cache_file=True, # not args.overwrite_cache
        fn_kwargs={"tokenizer": tokenizer},
        desc="Running Encoding for val"
    )


# train_dataset = raw_train_datasets.map( # put batch size here?
#         format_data,
#         num_proc=32, # may not be necessary until batch size is set
#         remove_columns=raw_train_datasets.column_names,
#         load_from_cache_file=True, # not args.overwrite_cache
#         desc="Running Encoding"
#     )

###### DeepSeek config ######
# response_template = "\n ### Response"

###### Phi3 config ######
# response_template = "\n<|assistant|>"

###### Phi2 config and starcoder2 config ######
response_template = "\nOutput:"


response_template_ids = tokenizer.encode(response_template, add_special_tokens=False)[2:]
collator = DataCollatorForCompletionOnlyLM(response_template_ids, tokenizer=tokenizer)


###########
# Training
###########
trainer = SFTTrainer( # add formatting func?
    model=model,
    args=training_args,
    peft_config=peft_conf,
    train_dataset=train_dataset,
    eval_dataset = val_dataset,
    data_collator = collator, 
    # tokenizer = tokenizer # add this if padding side on tokenizer is not being parsed correctly
)
train_result = trainer.train()
metrics = train_result.metrics
trainer.log_metrics("train", metrics)
trainer.save_metrics("train", metrics)
trainer.save_state()


#############
# Evaluation
#############
# tokenizer.padding_side = 'left'
# metrics = trainer.evaluate()
# metrics["eval_samples"] = len(processed_test_dataset)
# trainer.log_metrics("eval", metrics)
# trainer.save_metrics("eval", metrics)


# ############
# # Save model
# ############
trainer.save_model(training_args.output_dir)











