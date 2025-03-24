DATA_PATH="./finetune_data_instruct.json"
OUTPUT_PATH="starcoder2-3b"
#MODEL_PATH="microsoft/Phi-3-mini-4k-instruct"
# MODEL_PATH="deepseek-ai/deepseek-coder-1.3b-instruct"
# MODEL_PATH="microsoft/phi-2" # max_seq_length=2000
MODEL_PATH="bigcode/starcoder2-3b"

export CUDA_VISIBLE_DEVICES=0

python finetune.py \
    --model_name_or_path $MODEL_PATH \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_PATH \
    --num_train_epochs 2 \
    --max_seq_length 4000 \
    --per_device_train_batch_size 2 \
    --per_device_eval_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --save_strategy "steps" \
    --save_steps 500 \
    --save_total_limit 3 \
    --learning_rate 2e-5 \
    --warmup_steps 10 \
    --logging_steps 1 \
    --lr_scheduler_type "cosine" \
    --gradient_checkpointing True \
    --dataset_text_field "sample" \
    --log_level "info" \
    --report_to "wandb" \
    --eval_strategy "steps" \
    --eval_steps 500 \
    --load_best_model_at_end True \
    --metric_for_best_model "loss" \
    --greater_is_better False \
    --bf16 True \
    # --fp16 True \
    # --max_steps -1 \
    # --remove_unused_columns True \
    # --seed 0 \
    


# accelerate launch --gpu_ids "1" finetune.py \
#     --model_name_or_path $MODEL_PATH \
#     --data_path $DATA_PATH \
#     --output_dir $OUTPUT_PATH \
#     --num_train_epochs 3 \
#     --max_seq_length 4096 \
#     --per_device_train_batch_size 8 \
#     --per_device_eval_batch_size 1 \
#     --gradient_accumulation_steps 4 \
#     --evaluation_strategy "no" \
#     --save_strategy "steps" \
#     --save_steps 100 \
#     --save_total_limit 3 \
#     --learning_rate 2e-5 \
#     --warmup_steps 10 \
#     --logging_steps 1 \
#     --lr_scheduler_type "cosine" \
#     --gradient_checkpointing True \
#     --bf16 True \
#     --dataset_text_field "sample" \
    # --log_level "info" \
    # --max_steps -1 \
    # --remove_unused_columns True \
    # --seed 0 \
    # --report_to "wandb" \





###################################################################################################

# deepspeed

# deepspeed --include="localhost:1" finetune_deepseekcoder.py \
#     --model_name_or_path $MODEL_PATH \
#     --data_path $DATA_PATH \
#     --output_dir $OUTPUT_PATH \
#     --num_train_epochs 3 \
#     --model_max_length 4096 \
#     --per_device_train_batch_size 8 \
#     --per_device_eval_batch_size 1 \
#     --gradient_accumulation_steps 4 \
#     --evaluation_strategy "no" \
#     --save_strategy "steps" \
#     --save_steps 100 \
#     --save_total_limit 3 \
#     --learning_rate 2e-5 \
#     --warmup_steps 10 \
#     --logging_steps 1 \
#     --lr_scheduler_type "cosine" \
#     --gradient_checkpointing True \
#     --report_to "tensorboard" \
#     --deepspeed configs/ds_config_zero3.json \
#     --bf16 True

# python finetune_deepseekcoder.py \
#     --model_name_or_path $MODEL_PATH \
#     --data_path $DATA_PATH \
#     --output_dir $OUTPUT_PATH \
#     --num_train_epochs 3 \
#     --model_max_length 4096 \
#     --per_device_train_batch_size 8 \
#     --per_device_eval_batch_size 1 \
#     --gradient_accumulation_steps 4 \
#     --evaluation_strategy "no" \
#     --save_strategy "steps" \
#     --save_steps 100 \
#     --save_total_limit 3 \
#     --learning_rate 2e-5 \
#     --warmup_steps 10 \
#     --logging_steps 1 \
#     --lr_scheduler_type "cosine" \
#     --gradient_checkpointing True \
#     --report_to "tensorboard" \
#     --bf16 True
#     # --deepspeed configs/ds_config_zero3.json \
