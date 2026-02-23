python -m debugpy --listen 0.0.0.0:5678 --wait-for-client ...

python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ./models/ltx-2-models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ./models/ltx-2-models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ../models/ltx-2-models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "$(cat ./prompts/prompt.txt)" \
    --output-path output/output_prompt.mp4

python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ./models/ltx-2-models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ../models/ltx-2-models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ./models/ltx-2-models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "$(cat ./prompts/prompt.txt)" \
    --negative-prompt "$(cat ./prompts/negative-prompt.txt)" \
    --output-path output/output_prompt.mp4
