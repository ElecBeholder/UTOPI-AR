export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="/home/wang/LVUgaze/TimeChat-Online/eval:$PYTHONPATH"

TASKS=egoschema_subset
NUM_PROCESSES=1
MAIN_PROCESS_PORT=29501

RUN_NAME=subset_lightglue_0d7
CKPT_PATH=Qwen/Qwen2.5-VL-7B-Instruct
RESULT_DIR=eval/result_egoschema_subset

# DTD arguments
DROP_METHOD="lightglue+gaze"    # "feature" or "pixel" or "saliency" or "lightglue" or "lightglue+gaze" or "hybrid" or "gaze" or "none"
DROP_THRESHOLD="0.9|0.1|false"  # Use | separator for multi-value thresholds (not , to avoid conflict with --model_args)

python -m accelerate.commands.launch \
    --num_processes $NUM_PROCESSES \
    --main_process_port $MAIN_PROCESS_PORT \
    -m lmms_eval \
    --model qwen2_5_vl \
    --model_args pretrained=${CKPT_PATH},use_flash_attention_2=True,min_pixels=200704,max_pixels=200704,max_num_frames=1016,fps=1,drop_method=${DROP_METHOD},drop_threshold=${DROP_THRESHOLD},drop_absolute=False,dr_save_path=${RESULT_DIR}/drop/${RUN_NAME}.jsonl \
    --tasks $TASKS \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix $RUN_NAME \
    --output_path ${RESULT_DIR}/log
