
- install `uv` curl -LsSf https://astral.sh/uv/install.sh | sh
- create `venv` : `python3 -m venv ./.venv`
    - source .venv/bin/activate
- https://forums.developer.nvidia.com/t/cant-install-torch-torchaudio-torchcodec/348660/5
    - ``` bash
    # The key here is 'cu130'.  I forgot where I got this from, but works.
    #  I used it to train my own tiny LLM in DGX Spark.
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130
    # Then you can install torchcodec normally
    pip install torchcodec
    ```
    - `pip install uv`
    - `uv sync`
- for `gemma`-Model:
    - `pip install huggingface_hub`
    - https://huggingface.co/google/gemma-3-12b-it-qat-q4_0-unquantized
        - Create a token with `Read access to contents of all public gated repos you can access` enabled
        - Consent to the Model `Gated model
You have been granted access to this model`
            - See those -> https://huggingface.co/settings/gated-repos
        - download repo code `HF_TOKEN=<> hf download google/gemma-3-12b-it-qat-q4_0-unquantized   --local-dir ./gemma-3-12b-it`


- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Union-Control/resolve/main/ltx-2-19b-ic-lora-union-control-ref0.5.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Canny-Control/resolve/main/ltx-2-19b-ic-lora-canny-control.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Depth-Control/resolve/main/ltx-2-19b-ic-lora-depth-control.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Detailer/resolve/main/ltx-2-19b-ic-lora-detailer.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-IC-LoRA-Pose-Control/resolve/main/ltx-2-19b-ic-lora-pose-control.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-In/resolve/main/ltx-2-19b-lora-camera-control-dolly-in.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left/resolve/main/ltx-2-19b-lora-camera-control-dolly-left.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Out/resolve/main/ltx-2-19b-lora-camera-control-dolly-out.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Right/resolve/main/ltx-2-19b-lora-camera-control-dolly-right.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down/resolve/main/ltx-2-19b-lora-camera-control-jib-down.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Up/resolve/main/ltx-2-19b-lora-camera-control-jib-up.safetensors`
- `curl -LO https://huggingface.co/Lightricks/LTX-2-19b-LoRA-Camera-Control-Static/resolve/main/ltx-2-19b-lora-camera-control-static.safetensors`

## Use `tmux` to continue session

👨‍🎓 https://tmuxcheatsheet.com/

### tl;dr
```bash
tmux
 # Enter Command (Ctrl+B, :)
    # Type: kill-session
```


```bash
tmux new -s ltx    # Create
# 1. Run script, redirect all output to file
python script.py > output.log 2>&1 &

# 2. Watch the file in the same session
tail -f output.log

tmux detach -s ltx            # Detach (Ctrl+B, D) or in another temrinal
tmux attach -t ltx # Reattach
```

### Fixes in the Code:

- [`use_fast=True`](https://archive.is/20251028072109/https://louwersj.medium.com/hugging-face-transformers-why-you-should-care-about-use-fast-1baa30e10bcd#selection-541.0-541.162) 
https://huggingface.co/docs/transformers/en/main_classes/image_processor#image-processor
    - [Code](./packages/ltx-core/src/ltx_core/text_encoders/gemma/encoders/base_encoder.py#L232)

#### 🤯 Cuda, pytorch & libs 🤦‍♂️

- 🤦 triton https://arunjitha.medium.com/simplifying-cuda-kernels-with-triton-a-pythonic-approach-to-gpu-programming-79bb7121e974

- `xformer` https://forums.developer.nvidia.com/t/unsloth-2048-rl-training-very-slow/356948
    - https://developer.nvidia.com/blog/train-an-llm-on-an-nvidia-blackwell-desktop-with-unsloth-and-scale-it/#handling_issues_with_xformers%C2%A0
    -  https://raw.githubusercontent.com/unslothai/notebooks/main/Dockerfile_DGX_Spark

## Examples:

python -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ../../DGX-spark/models/ltx-2-19b-distilled-fp8.safetensors \
    --distilled-lora ../../DGX-spark/models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ../../DGX-spark/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ../../DGX-spark/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A beautiful sunset over the ocean" \
    --output-path output.mp4


python -m ltx_pipelines.ti2vid_one_stage  \
    --checkpoint-path ../../DGX-spark/models/ltx-2-19b-distilled-fp8.safetensors  \
    --gemma-root ../../DGX-spark/gemma-3-12b-it-qat-q4_0-unquantized  \
    --prompt "A man and a women passionat"  \  
    --output-path output.mp4

## Inside the Container

python3 -m ltx_pipelines.ti2vid_one_stage \
    --checkpoint-path ./models/models/ltx-2-19b-distilled-fp8.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A man and a women passionat" --output-path output.mp4

### Debug approach

python -m debugpy --listen 0.0.0.0:5678 --wait-for-client -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ./models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ../../DGX-spark/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --temporal-upsampler-path ../../DGX-spark/models/ltx-2-temporal-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A man and a women passionat" --output-path output.mp4

### Copy from a ComfyUI prompts:

```bash
PROMPT='A bird-eye shot of cheerful boy fabric puppet and a fabric mouth with shaggy, shoulder-length brown yarn hair peeking out from under a dark green beanie. He has simple, friendly features and a fabric mouth that reveals a distinct gap between his two front upper teeth. He wears a well-worn, oversized black hoodie. He confidently holds a cheap, silver plastic microphone up to his mouth.

He starts to freestyle rap with infectious, slightly awkward joy in English: "Hey fans, my name is Little Skull." 
"My ideas are sometimes a bit dull." 
"Give me your money when you watch me playing Minecraft every day, ..." 
"do not say I am gay." 

As he raps, his head bobs with the beat, and his free hand gestures emphatically. The camera stays focused on his face as he continues, 

"I dream of a lambo in my garage, but currently just in G-T-A." 

During him now slinging his school-backbag he continues with his final rap verse.
"Now shut up, I need to go to school." 

"Because in reality, I am not really as cool." 

On the last line, he delivers a cheeky, self-aware grin directly at the lens.

After the final word, he dramatically drops the vintage microphone, which bounces once on a small wooden table in front of him. He holds up a peace sign with his fingers and says, "Peace out," as his eyes dart to the side, as if he has just heard his mom calling him. The lighting is warm and cozy, like a kid is bedroom.'

python -m debugpy --listen 0.0.0.0:5678 --wait-for-client -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ./models/models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ../../DGX-spark/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "$PROMPT" \
    --output-path output.mp4
```


python3 -m ltx_pipelines.ti2vid_two_stages \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ./models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ./models/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --prompt "A man and a women passionat" --output-path output.mp4


python ltx_pipelines.distilled --help

python3 -m ltx_pipelines.distilled \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --lora ./models/models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --image ./assets/dictator_speech.jpg 0 0.9 \
    --spatial-upsampler-path ./models/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --num-frames 250 \
    --prompt "The great dicator speeks to the audience, his speech is passionate and very emotional, he gestures wildly with his hands and his face shows intense emotion. He says: 'The time is now to A.C.T (screams). Let s GO' The camera rotats slowly from left to left in a cinematic style just a few degrees during his speech. Once he stops his sentence the mass erupts in cheers and applause, waving flags and banners enthusiastically. The image style should be kept, especially black and white (image 1) across the entire video sequence " --output-path output.mp4

python ltx_pipelines.ic_lora --help

python3 -m ltx_pipelines.ic_lora  \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --lora ./models/models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --spatial-upsampler-path ./models/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --num-frames 250 \
    --video-conditioning ./output.mp4 0.9 \
    --prompt "The great dicator speeks to the audience, his speech is passionate and very emotional, he gestures wildly with his hands and his face shows intense emotion. He says: 'The time is now to A.C.T (screams). Let s GO' The camera rotats slowly from left to left in a cinematic style just a few degrees during his speech. Once he stops his sentence the mass erupts in cheers and applause, waving flags and banners enthusiastically. The image style should be kept, especially black and white (image 1) across the entire video sequence" --output-path output.mp4

`pip install debugpy`
python -m debugpy --listen 0.0.0.0:5678 --wait-for-client -m ltx_pipelines.keyframe_interpolation --help

python3 -m ltx_pipelines.keyframe_interpolation \
    --checkpoint-path ./models/models/ltx-2-19b-distilled.safetensors \
    --distilled-lora ./models/models/ltx-2-19b-distilled-lora-384.safetensors 0.8 \
    --image ./assets/dictator_speech.jpg 0 0.9 \
    --image ./assets/dictator_speech_2.jpg 125 0.9 \
    --spatial-upsampler-path ../models/models/ltx-2-spatial-upscaler-x2-1.0.safetensors \
    --gemma-root ./models/gemma-3-12b-it-qat-q4_0-unquantized \
    --num-frames 250 \
    --prompt "The great dicator speeks to the audience, his speech is passionate and very emotional, he gestures wildly with his hands and his face shows intense emotion. He says: 'The time is now to ACT. Let s GO' The camera rotats slowly from left to right in a cinematic style just a few degrees during his speech. It also zooms to the middle of the sequence a little bit away. Once he stops his sentence the mass erupts in cheers and applause, waving flags and banners enthusiastically. The image style should be kept, across the entire video sequence " --output-path output_keyframe.mp4

Given:
- Video: 250 frames (at 24 fps, this is ~10.4 seconds)
- Target: Middle frame = frame 125
- [LTX-2 T_latents = 160 (from the issue)](https://github.com/Lightricks/LTX-2/issues/38)

Formula:
The formula is $latent\_frame\_idx = \frac{video\_frame\_num \times T_{latents}}{total\_video\_frames}$

```python
latent_frame_idx = int((125 * 160) / 250)
latent_frame_idx = int(20000 / 250)
latent_frame_idx = 80
```
Quick Reference Table

| **Video Frame** | **Latent Index** | **Notes** |
|-------------|:------------:|:------|
| 0 (start) | 0 | Works directly |
| 62 (~25%) | 40 | |
| **125 (50%)** | **80** | **Your target** |
| 187 (~75%) | 120 | |
| 250 (end) | 160 | Out of bounds (max 159), use 159 |
​
 
​
  



## Run on host directly

python -m ltx_pipelines.ti2vid_one_stage \
  --checkpoint-path "../../DGX-spark/models/ltx-2-19b-distilled-fp8.safetensors" \
  --gemma-root ../../DGX-spark/gemma-3-12b-it-qat-q4_0-unquantized  \
    --prompt "A woman in a deep crimson silk kimono walks gracefully across an arched wooden bridge in a traditional Japanese garden at dawn. The camera executes a steady dolly-in from 3 meters away, maintaining a medium shot that gradually transitions to a medium close-up. Cherry blossom petals drift lazily through the air, some catching in her carefully styled hair. Morning mist rolls across the still koi pond below, partially obscuring the water's surface. Her wooden geta sandals create soft rhythmic clicks against the weathered bridge planks. Golden sunrise light filters through the blooming sakura canopy, casting dappled pink shadows across her serene expression. A gentle breeze causes the branches to sway, releasing a fresh cascade of petals. In the background, a bamboo water fountain creates a steady tok-tok sound. The scene maintains 180-degree shutter motion blur, natural film grain, and cinematic color grading with lifted shadows and warm highlights. No text overlays, no artificial UI elements, no watermarks, avoid high-frequency patterns in fabric textures." \
  --negative-prompt "blurry, distorted anatomy, multiple limbs, watermark, text overlay, artificial interface, oversaturated colors, stuttering motion, judder, strobing effects, chaotic camera movement, micro-jitter, warping artifacts, moiré patterns, high-frequency checkered textures, deformed hands, inconsistent lighting" \
  --height 2176 \
  --width 3840 \
  --num-frames 257 \
  --frame-rate 25.0 \
  --num-inference-steps 30 \
  --video-cfg-guidance-scale 4.0 \
  --video-stg-guidance-scale 1.0 \
  --video-rescale-scale 0.7 \
  --a2v-guidance-scale 0.8 \
  --video-skip-step 0 \
  --audio-cfg-guidance-scale 3.0 \
  --audio-stg-guidance-scale 1.0 \
  --audio-rescale-scale 0.0 \
  --v2a-guidance-scale 0.8 \
  --audio-skip-step 0 \
  --seed 42 \
  --output-path "japanese_garden_4k.mp4" \
  --quantization fp8-cast


python -m ltx_pipelines.ti2vid_one_stage   --checkpoint-path "../../DGX-spark/models/ltx-2-19b-distilled-fp8.safetensors"   --gemma-root ../../DGX-spark/gemma-3-12b-it-qat-q4_0-unquantized     --prompt "A father with distinct modern croatian 40 year old men holds his newborn baby in his arms in a modern hospital delivery room. His expression shows pure awe and gentle protectiveness as he cradles the tiny wrapped infant against his chest. The camera begins a slow 180-degree orbit around him, revealing the exhausted mother lying in the hospital bed behind him. She has dark hair back with some grey but she is still a young women, tear-streaked cheeks, and a radiant smile of pure joy mixed with relief as he breaths heavy. Her eyes glisten with happy tears as she watches father and child. In the background and you hear hospital noise and the parents breathing. Warm skin tones, hospital tv show style, shallow depth of field, soft focus on background, natural skin textures that are smooth, avoid distorted hands & face distrotion during camera movement." --num-frames 650   --output-path "newborn_family_moment_3.mp4"


  Examples:

  https://github.com/Lightricks/LTX-2/issues/24#issuecomment-3724409985

  python -m ltx_pipelines.ti2vid_two_stages --checkpoint-path "ltx-2-19b-dev-fp8.safetensors" --distilled-lora "ltx-2-19b-distilled-lora-384.safetensors" --spatial-upsampler-path "ltx-2-spatial-upscaler-x2-1.0.safetensors" --gemma-root .huggingfacecache\hub\models--google--gemma-3-12b-it-qat-q4_0-unquantized\snapshots\68f7ee4fbd59087436ada77ed2d62f373fdd4482 --output-path tmp-test.mp4 --enable-fp8 --prompt-file prompts/stolen_potter.txt (its the prompt above but read from file) --num-frames 240 --frame-rate 24 --height 768 --width 1280 --image "model_from_complaint.jpg" 0 0.8 --negative-prompt "static image, blurry, tilted camera, unnatural transitions, inconsistent perspective, camera shake, incorrect depth of field, jittery movement, awkward pauses, missing facial features, extra limbs, disfigured hands, wrong hand count"