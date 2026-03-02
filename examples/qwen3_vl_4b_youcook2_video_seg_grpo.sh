#!/bin/bash
# Video Event Segmentation GRPO Training with Qwen2.5-VL-7B
# Dataset: YouCook2

set -x

MODEL_PATH=/home/xuboshen/models/Qwen3-VL-4B-Instruct  # replace with your local model path

python3 -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files=/home/xuboshen/zgw/EasyR1/proxy_data/youcook2_train_easyr1.jsonl \
    data.val_files=/home/xuboshen/zgw/EasyR1/proxy_data/youcook2_train_easyr1.jsonl \
    data.prompt_key=prompt \
    data.answer_key=answer \
    data.video_key=videos \
    data.video_fps=2.0 \
    data.max_prompt_length=58000 \
    data.max_response_length=1024 \
    data.rollout_batch_size=8 \
    data.format_prompt=null \
    data.min_pixels=37632 \
    data.max_pixels=37632 \
    data.filter_overlong_prompts=false \
    data.filter_overlong_prompts_workers=1 \
    algorithm.adv_estimator=grpo \
    algorithm.use_kl_loss=true \
    algorithm.kl_penalty=low_var_kl \
    algorithm.kl_coef=1.0e-2 \
    worker.actor.global_batch_size=8 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.padding_free=true \
    worker.actor.dynamic_batching=true \
    worker.actor.model.model_path=${MODEL_PATH} \
    worker.actor.model.enable_gradient_checkpointing=true \
    worker.actor.model.freeze_vision_tower=true \
    worker.actor.model.lora.rank=8 \
    worker.actor.model.lora.alpha=32 \
    worker.actor.model.lora.exclude_modules='.*visual.*' \
    worker.actor.optim.lr=1.0e-6 \
    worker.actor.optim.weight_decay=1.0e-2 \
    worker.actor.offload.offload_params=false \
    worker.actor.offload.offload_optimizer=false \
    worker.rollout.n=8 \
    worker.rollout.temperature=1.0 \
    worker.rollout.top_p=1.0 \
    worker.rollout.gpu_memory_utilization=0.45 \
    worker.rollout.tensor_parallel_size=1 \
    worker.rollout.max_model_len=60000 \
    worker.rollout.val_override_config.temperature=0.6 \
    worker.rollout.val_override_config.top_p=0.95 \
    worker.rollout.val_override_config.n=1 \
    worker.reward.reward_function=./examples/reward_function/video_segmentation.py:compute_score \
    trainer.total_epochs=1 \
    trainer.project_name=easy_r1 \
    trainer.experiment_name=qwen3_vl_4b_youcook2_video_seg_grpo \
    trainer.logger='["file"]' \
    trainer.n_gpus_per_node=2
