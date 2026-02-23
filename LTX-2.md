
Using Kimi K2.5 to improve quality:

https://www.kimi.com/chat/19c7bea8-1172-85ac-8000-095687e91810

[A more detailed approach on where to fix or test certain params] (https://www.kimi.com/chat/19c89a9a-f9f2-8413-8000-09566f9b1c76)

```python
# The TI2VidTwoStagesPipeline class should contain:
class TI2VidTwoStagesPipeline:
    def __init__(
        self,
        checkpoint_path: str,
        distilled_lora_path: str,
        spatial_upsampler_path: str,  # <-- CRITICAL: Spatial upscaler
        temporal_upsampler_path: str, # <-- CRITICAL: Temporal upscaler  
        gemma_root: str,
        loras: list = None,
        fp8transformer: bool = False,
    ):
...
```
### How to:

```python
from ltx_pipelines.ti2vid_two_stages import TI2VidTwoStagesPipeline

# CRITICAL: Ensure BOTH upscalers are provided
pipeline = TI2VidTwoStagesPipeline(
    checkpoint_path="ltx-2-19b-dev-fp8.safetensors",
    distilled_lora_path="ltx-2-19b-distilled-lora-384.safetensors",
    spatial_upsampler_path="ltx-2-spatial-upscaler-x2-1.0.safetensors",
    temporal_upsampler_path="ltx-2-temporal-upscaler-x2-1.0.safetensors",  # DON'T SKIP!
    gemma_root="gemma-3-12b-it-qat-q4_0-unquantized",
    # CRITICAL: Ensure dimensions are pre-padded to 32×32×8+1
)

# CRITICAL: Verify VAE decode parameters
result = pipeline(
    prompt="...",
    height=512,  # Will be padded to 512 (divisible by 32)
    width=768,   # Will be padded to 768 (divisible by 32)
    num_frames=121,  # Will be padded to 121 (15*8 + 1)
    # VAE decode_timestep should default to 0.05 in proper implementation
)
...
```

[Already preset](https://github.com/Lightricks/LTX-2/blob/28c3c73fe557666c3de176e1e50a5220152ccfca/packages/ltx-core/src/ltx_core/model/video_vae/video_vae.py#L612-L613)
```python
...
         # Noise and timestep parameters for decoder conditioning
        self.decode_noise_scale = 0.025
        self.decode_timestep = 0.05
...
```    