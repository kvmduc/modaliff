# Third-party notices

## denoising-diffusion-pytorch

The diffusion utilities in `modaliff/diffusion.py` started from
[denoising-diffusion-pytorch](https://github.com/lucidrains/denoising-diffusion-pytorch), distributed under the
following license:

```
MIT License

Copyright (c) 2020 Phil Wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Model weights downloaded at run time

The code downloads, but does not include, pretrained models that keep their own licenses:

| model | source | license |
|---|---|---|
| AudioLDM-S full v2 checkpoint (audio decoder) | unmodified copy in [kvmduc3/modaliff](https://huggingface.co/kvmduc3/modaliff) (`audioldm/`), from [AudioLDM](https://github.com/haoheliu/AudioLDM) | [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) |
| CLIP ViT-L/14 | [openai/clip-vit-large-patch14](https://huggingface.co/openai/clip-vit-large-patch14) | see the model card |
| Stable unCLIP-small | [sd2-community/stable-diffusion-2-1-unclip-small](https://huggingface.co/sd2-community/stable-diffusion-2-1-unclip-small) | see the model card |
| Qwen3-Embedding-0.6B, Qwen3-1.7B | [Qwen](https://huggingface.co/Qwen) | see the model cards |
