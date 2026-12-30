# SDXL Turbo on the ThinkPad T431s

Powered by Stability AI

The laptop generated a 512×512 RGB lighthouse illustration from text.
We opened the PNG to check the result. The one-step trial took **102.80 s**
from process launch to exit, including 80.44 s sampling and 11.51 s
decoding. Linux reported 2,120,960 KiB (2.02 GiB) peak RSS via
`getrusage(RUSAGE_CHILDREN)` in a fresh Python process.

This is a separate CPU feasibility test with the Ivy Bridge backend of
[stable-diffusion.cpp 400a530](https://github.com/leejet/stable-diffusion.cpp/releases/tag/master-1352-400a530).
It did not load the HelixCore llama.cpp plugin. It does not measure
iGPU performance, full SDXL Base, or multi-step image quality.

The [exact command and timing](sdxl.json) use seed 42, four threads,
Euler ancestral sampling, CFG 1, memory mapping, and these local files.
Check the upstream license terms before using either model.

* [SDXL Turbo Q4_0](https://huggingface.co/FraserB-dev/sdxl-turbo-gguf/blob/f21f506a6b590a7b5a016bc4c0e99c9e4643d3c0/sdxl_turbo-q4_0.gguf)
  as `turbo.gguf`, SHA-256 `e4fa4a391d04c482031623e11d688f64b9cefe39ad1780ed4be16caf54c31fbb`.
* [TAESDXL](https://huggingface.co/madebyollin/taesdxl/blob/b20258aaef75ef61e659c1e0f14f251cf0ad153e/diffusion_pytorch_model.safetensors)
  as `tae.safetensors`, SHA-256 `ff4824aca94dd6111e0340fa749347fb74101060d9712cb5ef1ca8f1cf17502f`.
