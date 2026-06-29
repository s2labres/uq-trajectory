#!/bin/bash

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

DATA_PATH="../data"

models=(
  "Qwen/Qwen2.5-7B-Instruct"
  "Qwen/Qwen2.5-14B-Instruct"
  "Qwen/Qwen2.5-72B-Instruct"
  "Qwen/Qwen2-72B-Instruct"
  "meta-llama/Llama-3.2-3B-Instruct"
  "meta-llama/Llama-3.1-8B-Instruct"
  "meta-llama/Llama-3.3-70B-Instruct"
  "deepseek-ai/deepseek-llm-67b-chat"
  "deepseek-ai/deepseek-llm-7b-chat"
)

datasets=(
  "mmlu_10k.json"
  "cosmosqa_10k.json"
  "hellaswag_10k.json"
  "halu_dialogue.json"
  "halu_summarization.json"
)

# Batch size based on model size (conservative for 96GB H100)
get_batch_size() {
  local model_name="$1"
  case "$model_name" in
    *3B*)  echo 16 ;;
    *6B*)  echo 8 ;;
    *7B*|*7b*) echo 8 ;;
    *8B*)  echo 4 ;;
    *9B*)  echo 4 ;;
    *14B*) echo 4 ;;
    *34B*) echo 2 ;;
    *)     echo 1 ;;  # 67B+ models (GPU memory too tight)
  esac
}

for model in "${models[@]}"; do
  # Extract model short name (e.g., "Qwen2.5-7B-Instruct" from "Qwen/Qwen2.5-7B-Instruct")
  model_name="${model##*/}"
  OUTPUT_DIR="../activations/${model_name}"
  BATCH_SIZE=$(get_batch_size "$model_name")

  echo "========================================"
  echo "Model: $model"
  echo "Output: $OUTPUT_DIR"
  echo "Batch size: $BATCH_SIZE"
  echo "========================================"

  # Create output directory
  mkdir -p "$OUTPUT_DIR"

  for dataset in "${datasets[@]}"; do
    echo "  Dataset: $dataset"

    python generate_logits_chat.py \
      --model "$model" \
      --data_path "$DATA_PATH" \
      --file "$dataset" \
      --prompt_method "base" \
      --output_dir "$OUTPUT_DIR" \
      --few_shot 0 \
      --extract_activations \
      --num_options 4 \
      --batch_size $BATCH_SIZE \
      --validate

    if [ $? -eq 0 ]; then
      echo "  -> Done"
    else
      echo "  -> FAILED"
    fi
  done

  echo ""
done

echo "All done!"
