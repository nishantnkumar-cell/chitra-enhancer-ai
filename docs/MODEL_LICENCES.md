# Licences of the model files

The ONNX files offered by `chitra-enhance models get` are format conversions
(weights unchanged, FP32 and FP16) of four openly licensed networks. Their
licences are given here as they require.

## 4x Nomos8k_span_otf_weak

"4x Nomos8k_span_otf_weak" by Helaman, licensed under CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/). Source:
https://openmodeldb.info/models/4x-Nomos8k-span-otf-weak (the author's ONNX
files, opset 17, FP16 and FP32, redistributed unchanged:
`4xNomos8k_span_otf_weak_fp16_opset17.onnx` and
`4xNomos8k_span_otf_weak_fp32_opset17.onnx`). No changes were made.

## 4x_NERVE_OTF_fidelity ("Natural", the default upscaler)

NERVE by Philip Hofmann, https://huggingface.co/Phips/NERVE, licensed under the Apache License,
Version 2.0 (full text in `APACHE-2.0.txt`). The model card states
that the licence covers the code and the trained weights.

Changes made: converted from `4x_NERVE_OTF_fidelity.safetensors` to ONNX with
`scripts/export_nerve.py`. The trained weights are unchanged in the FP32 file and
rounded to half precision in the FP16 file. The fixed bicubic enlargement that
the network adds to its result is written as a convolution.

## realesr-general-x4v3 (Real-ESRGAN "compact", https://github.com/xinntao/Real-ESRGAN)

BSD 3-Clause License

Copyright (c) 2021, Xintao Wang
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## FastDVDnet (https://github.com/m-tassano/fastdvdnet)

Copyright 2024 Matias Tassano mtassano@meta.com

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the “Software”), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.


This project (AGPL-3.0-or-later) does not change those terms for the model files.
