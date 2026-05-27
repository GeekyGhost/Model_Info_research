# Universal Model Architecture Report v3
**Model:** qwen_image_edit_2511_fp8_e4m3fn_scaled
**Generated:** 2026-05-27 12:46:08
**Total Parameters:** 20,435,930,688
**Total Tensors:** 2772

## Inferred Architecture
- **Type:** Diffusion Transformer
- **Layers:** 60
- **Hidden Size:** 3072
- **Attention Heads:** 24
- **Head Dimension:** 128
- **Cross Attention:** No
- **Audio/Lyric Support:** No
- **Quantization:** FP8_E4M3 + scales

## Recommended Forward Pass Order
```python
# High-level inference skeleton
x = decoder.proj_in(latents)
x = decoder.time_embed(x)  # timestep conditioning

for layer in decoder.layers:
    x = layer.self_attn(x)
    x = layer.cross_attn(x, encoder_out)   # cross-attention
    x = layer.mlp(x)

output = decoder.proj_out(x)
```

## Detailed Hierarchy (Depth 6)
├── **img_in**
│   ├── **bias** (3,072 params) (3072,)
│   └── **weight** (196,608 params) (3072, 64)
├── **norm_out**
│   └── **linear**
│       ├── **bias** (6,144 params) (6144,)
│       └── **weight** (18,874,368 params) (6144, 3072)
├── **proj_out**
│   ├── **bias** (64 params) (64,)
│   └── **weight** (196,608 params) (64, 3072)
├── **time_text_embed**
│   └── **timestep_embedder**
│       ├── **linear_1**
│       │   ├── **bias** (3,072 params) (3072,)
│       │   └── **weight** (786,432 params) (3072, 256)
│       └── **linear_2**
│           ├── **bias** (3,072 params) (3072,)
│           └── **weight** (9,437,184 params) (3072, 3072)
├── **transformer_blocks**
│   ├── **0**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **1**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **10**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **11**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **12**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **13**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **14**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **15**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **16**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **17**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **18**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **19**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **2**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **20**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **21**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **22**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **23**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **24**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **25**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **26**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **27**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **28**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **29**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **3**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **30**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **31**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **32**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **33**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **34**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **35**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **36**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **37**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **38**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **39**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **4**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **40**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **41**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **42**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **43**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **44**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **45**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **46**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **47**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **48**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **49**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **5**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **50**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **51**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **52**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **53**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **54**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **55**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **56**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **57**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **58**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **59**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **6**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **7**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   ├── **8**
│   │   ├── **attn**
│   │   │   ├── **add_k_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_q_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **add_v_proj**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **norm_added_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_added_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_k**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **norm_q**
│   │   │   │   └── **weight** (128 params) (128,)
│   │   │   ├── **to_add_out**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_k**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_out**
│   │   │   │   └── **0**
│   │   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   ├── **to_q**
│   │   │   │   ├── **bias** (3,072 params) (3072,)
│   │   │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │   │   └── **weight_scale** (3,072 params) (3072, 1)
│   │   │   └── **to_v**
│   │   │       ├── **bias** (3,072 params) (3072,)
│   │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│   │   │       └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   ├── **img_mod**
│   │   │   └── **1**
│   │   │       ├── **bias** (18,432 params) (18432,)
│   │   │       ├── **weight** (56,623,104 params) (18432, 3072)
│   │   │       └── **weight_scale** (18,432 params) (18432, 1)
│   │   ├── **txt_mlp**
│   │   │   └── **net**
│   │   │       ├── **0**
│   │   │       │   └── **proj**
│   │   │       │       ├── **bias** (12,288 params) (12288,)
│   │   │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│   │   │       │       └── **weight_scale** (12,288 params) (12288, 1)
│   │   │       └── **2**
│   │   │           ├── **bias** (3,072 params) (3072,)
│   │   │           ├── **weight** (37,748,736 params) (3072, 12288)
│   │   │           └── **weight_scale** (3,072 params) (3072, 1)
│   │   └── **txt_mod**
│   │       └── **1**
│   │           ├── **bias** (18,432 params) (18432,)
│   │           ├── **weight** (56,623,104 params) (18432, 3072)
│   │           └── **weight_scale** (18,432 params) (18432, 1)
│   └── **9**
│       ├── **attn**
│       │   ├── **add_k_proj**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **add_q_proj**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **add_v_proj**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **norm_added_k**
│       │   │   └── **weight** (128 params) (128,)
│       │   ├── **norm_added_q**
│       │   │   └── **weight** (128 params) (128,)
│       │   ├── **norm_k**
│       │   │   └── **weight** (128 params) (128,)
│       │   ├── **norm_q**
│       │   │   └── **weight** (128 params) (128,)
│       │   ├── **to_add_out**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **to_k**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **to_out**
│       │   │   └── **0**
│       │   │       ├── **bias** (3,072 params) (3072,)
│       │   │       ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │       └── **weight_scale** (3,072 params) (3072, 1)
│       │   ├── **to_q**
│       │   │   ├── **bias** (3,072 params) (3072,)
│       │   │   ├── **weight** (9,437,184 params) (3072, 3072)
│       │   │   └── **weight_scale** (3,072 params) (3072, 1)
│       │   └── **to_v**
│       │       ├── **bias** (3,072 params) (3072,)
│       │       ├── **weight** (9,437,184 params) (3072, 3072)
│       │       └── **weight_scale** (3,072 params) (3072, 1)
│       ├── **img_mlp**
│       │   └── **net**
│       │       ├── **0**
│       │       │   └── **proj**
│       │       │       ├── **bias** (12,288 params) (12288,)
│       │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│       │       │       └── **weight_scale** (12,288 params) (12288, 1)
│       │       └── **2**
│       │           ├── **bias** (3,072 params) (3072,)
│       │           ├── **weight** (37,748,736 params) (3072, 12288)
│       │           └── **weight_scale** (3,072 params) (3072, 1)
│       ├── **img_mod**
│       │   └── **1**
│       │       ├── **bias** (18,432 params) (18432,)
│       │       ├── **weight** (56,623,104 params) (18432, 3072)
│       │       └── **weight_scale** (18,432 params) (18432, 1)
│       ├── **txt_mlp**
│       │   └── **net**
│       │       ├── **0**
│       │       │   └── **proj**
│       │       │       ├── **bias** (12,288 params) (12288,)
│       │       │       ├── **weight** (37,748,736 params) (12288, 3072)
│       │       │       └── **weight_scale** (12,288 params) (12288, 1)
│       │       └── **2**
│       │           ├── **bias** (3,072 params) (3072,)
│       │           ├── **weight** (37,748,736 params) (3072, 12288)
│       │           └── **weight_scale** (3,072 params) (3072, 1)
│       └── **txt_mod**
│           └── **1**
│               ├── **bias** (18,432 params) (18432,)
│               ├── **weight** (56,623,104 params) (18432, 3072)
│               └── **weight_scale** (18,432 params) (18432, 1)
├── **txt_in**
│   ├── **bias** (3,072 params) (3072,)
│   └── **weight** (11,010,048 params) (3072, 3584)
└── **txt_norm**
    └── **weight** (3,584 params) (3584,)

---

## Full Tensor List (First 800)
- `img_in.bias`
- `img_in.weight`
- `norm_out.linear.bias`
- `norm_out.linear.weight`
- `proj_out.bias`
- `proj_out.weight`
- `time_text_embed.timestep_embedder.linear_1.bias`
- `time_text_embed.timestep_embedder.linear_1.weight`
- `time_text_embed.timestep_embedder.linear_2.bias`
- `time_text_embed.timestep_embedder.linear_2.weight`
- `transformer_blocks.0.attn.add_k_proj.bias`
- `transformer_blocks.0.attn.add_k_proj.weight`
- `transformer_blocks.0.attn.add_k_proj.weight_scale`
- `transformer_blocks.0.attn.add_q_proj.bias`
- `transformer_blocks.0.attn.add_q_proj.weight`
- `transformer_blocks.0.attn.add_q_proj.weight_scale`
- `transformer_blocks.0.attn.add_v_proj.bias`
- `transformer_blocks.0.attn.add_v_proj.weight`
- `transformer_blocks.0.attn.add_v_proj.weight_scale`
- `transformer_blocks.0.attn.norm_added_k.weight`
- `transformer_blocks.0.attn.norm_added_q.weight`
- `transformer_blocks.0.attn.norm_k.weight`
- `transformer_blocks.0.attn.norm_q.weight`
- `transformer_blocks.0.attn.to_add_out.bias`
- `transformer_blocks.0.attn.to_add_out.weight`
- `transformer_blocks.0.attn.to_add_out.weight_scale`
- `transformer_blocks.0.attn.to_k.bias`
- `transformer_blocks.0.attn.to_k.weight`
- `transformer_blocks.0.attn.to_k.weight_scale`
- `transformer_blocks.0.attn.to_out.0.bias`
- `transformer_blocks.0.attn.to_out.0.weight`
- `transformer_blocks.0.attn.to_out.0.weight_scale`
- `transformer_blocks.0.attn.to_q.bias`
- `transformer_blocks.0.attn.to_q.weight`
- `transformer_blocks.0.attn.to_q.weight_scale`
- `transformer_blocks.0.attn.to_v.bias`
- `transformer_blocks.0.attn.to_v.weight`
- `transformer_blocks.0.attn.to_v.weight_scale`
- `transformer_blocks.0.img_mlp.net.0.proj.bias`
- `transformer_blocks.0.img_mlp.net.0.proj.weight`
- `transformer_blocks.0.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.0.img_mlp.net.2.bias`
- `transformer_blocks.0.img_mlp.net.2.weight`
- `transformer_blocks.0.img_mlp.net.2.weight_scale`
- `transformer_blocks.0.img_mod.1.bias`
- `transformer_blocks.0.img_mod.1.weight`
- `transformer_blocks.0.img_mod.1.weight_scale`
- `transformer_blocks.0.txt_mlp.net.0.proj.bias`
- `transformer_blocks.0.txt_mlp.net.0.proj.weight`
- `transformer_blocks.0.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.0.txt_mlp.net.2.bias`
- `transformer_blocks.0.txt_mlp.net.2.weight`
- `transformer_blocks.0.txt_mlp.net.2.weight_scale`
- `transformer_blocks.0.txt_mod.1.bias`
- `transformer_blocks.0.txt_mod.1.weight`
- `transformer_blocks.0.txt_mod.1.weight_scale`
- `transformer_blocks.1.attn.add_k_proj.bias`
- `transformer_blocks.1.attn.add_k_proj.weight`
- `transformer_blocks.1.attn.add_k_proj.weight_scale`
- `transformer_blocks.1.attn.add_q_proj.bias`
- `transformer_blocks.1.attn.add_q_proj.weight`
- `transformer_blocks.1.attn.add_q_proj.weight_scale`
- `transformer_blocks.1.attn.add_v_proj.bias`
- `transformer_blocks.1.attn.add_v_proj.weight`
- `transformer_blocks.1.attn.add_v_proj.weight_scale`
- `transformer_blocks.1.attn.norm_added_k.weight`
- `transformer_blocks.1.attn.norm_added_q.weight`
- `transformer_blocks.1.attn.norm_k.weight`
- `transformer_blocks.1.attn.norm_q.weight`
- `transformer_blocks.1.attn.to_add_out.bias`
- `transformer_blocks.1.attn.to_add_out.weight`
- `transformer_blocks.1.attn.to_add_out.weight_scale`
- `transformer_blocks.1.attn.to_k.bias`
- `transformer_blocks.1.attn.to_k.weight`
- `transformer_blocks.1.attn.to_k.weight_scale`
- `transformer_blocks.1.attn.to_out.0.bias`
- `transformer_blocks.1.attn.to_out.0.weight`
- `transformer_blocks.1.attn.to_out.0.weight_scale`
- `transformer_blocks.1.attn.to_q.bias`
- `transformer_blocks.1.attn.to_q.weight`
- `transformer_blocks.1.attn.to_q.weight_scale`
- `transformer_blocks.1.attn.to_v.bias`
- `transformer_blocks.1.attn.to_v.weight`
- `transformer_blocks.1.attn.to_v.weight_scale`
- `transformer_blocks.1.img_mlp.net.0.proj.bias`
- `transformer_blocks.1.img_mlp.net.0.proj.weight`
- `transformer_blocks.1.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.1.img_mlp.net.2.bias`
- `transformer_blocks.1.img_mlp.net.2.weight`
- `transformer_blocks.1.img_mlp.net.2.weight_scale`
- `transformer_blocks.1.img_mod.1.bias`
- `transformer_blocks.1.img_mod.1.weight`
- `transformer_blocks.1.img_mod.1.weight_scale`
- `transformer_blocks.1.txt_mlp.net.0.proj.bias`
- `transformer_blocks.1.txt_mlp.net.0.proj.weight`
- `transformer_blocks.1.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.1.txt_mlp.net.2.bias`
- `transformer_blocks.1.txt_mlp.net.2.weight`
- `transformer_blocks.1.txt_mlp.net.2.weight_scale`
- `transformer_blocks.1.txt_mod.1.bias`
- `transformer_blocks.1.txt_mod.1.weight`
- `transformer_blocks.1.txt_mod.1.weight_scale`
- `transformer_blocks.10.attn.add_k_proj.bias`
- `transformer_blocks.10.attn.add_k_proj.weight`
- `transformer_blocks.10.attn.add_k_proj.weight_scale`
- `transformer_blocks.10.attn.add_q_proj.bias`
- `transformer_blocks.10.attn.add_q_proj.weight`
- `transformer_blocks.10.attn.add_q_proj.weight_scale`
- `transformer_blocks.10.attn.add_v_proj.bias`
- `transformer_blocks.10.attn.add_v_proj.weight`
- `transformer_blocks.10.attn.add_v_proj.weight_scale`
- `transformer_blocks.10.attn.norm_added_k.weight`
- `transformer_blocks.10.attn.norm_added_q.weight`
- `transformer_blocks.10.attn.norm_k.weight`
- `transformer_blocks.10.attn.norm_q.weight`
- `transformer_blocks.10.attn.to_add_out.bias`
- `transformer_blocks.10.attn.to_add_out.weight`
- `transformer_blocks.10.attn.to_add_out.weight_scale`
- `transformer_blocks.10.attn.to_k.bias`
- `transformer_blocks.10.attn.to_k.weight`
- `transformer_blocks.10.attn.to_k.weight_scale`
- `transformer_blocks.10.attn.to_out.0.bias`
- `transformer_blocks.10.attn.to_out.0.weight`
- `transformer_blocks.10.attn.to_out.0.weight_scale`
- `transformer_blocks.10.attn.to_q.bias`
- `transformer_blocks.10.attn.to_q.weight`
- `transformer_blocks.10.attn.to_q.weight_scale`
- `transformer_blocks.10.attn.to_v.bias`
- `transformer_blocks.10.attn.to_v.weight`
- `transformer_blocks.10.attn.to_v.weight_scale`
- `transformer_blocks.10.img_mlp.net.0.proj.bias`
- `transformer_blocks.10.img_mlp.net.0.proj.weight`
- `transformer_blocks.10.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.10.img_mlp.net.2.bias`
- `transformer_blocks.10.img_mlp.net.2.weight`
- `transformer_blocks.10.img_mlp.net.2.weight_scale`
- `transformer_blocks.10.img_mod.1.bias`
- `transformer_blocks.10.img_mod.1.weight`
- `transformer_blocks.10.img_mod.1.weight_scale`
- `transformer_blocks.10.txt_mlp.net.0.proj.bias`
- `transformer_blocks.10.txt_mlp.net.0.proj.weight`
- `transformer_blocks.10.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.10.txt_mlp.net.2.bias`
- `transformer_blocks.10.txt_mlp.net.2.weight`
- `transformer_blocks.10.txt_mlp.net.2.weight_scale`
- `transformer_blocks.10.txt_mod.1.bias`
- `transformer_blocks.10.txt_mod.1.weight`
- `transformer_blocks.10.txt_mod.1.weight_scale`
- `transformer_blocks.11.attn.add_k_proj.bias`
- `transformer_blocks.11.attn.add_k_proj.weight`
- `transformer_blocks.11.attn.add_k_proj.weight_scale`
- `transformer_blocks.11.attn.add_q_proj.bias`
- `transformer_blocks.11.attn.add_q_proj.weight`
- `transformer_blocks.11.attn.add_q_proj.weight_scale`
- `transformer_blocks.11.attn.add_v_proj.bias`
- `transformer_blocks.11.attn.add_v_proj.weight`
- `transformer_blocks.11.attn.add_v_proj.weight_scale`
- `transformer_blocks.11.attn.norm_added_k.weight`
- `transformer_blocks.11.attn.norm_added_q.weight`
- `transformer_blocks.11.attn.norm_k.weight`
- `transformer_blocks.11.attn.norm_q.weight`
- `transformer_blocks.11.attn.to_add_out.bias`
- `transformer_blocks.11.attn.to_add_out.weight`
- `transformer_blocks.11.attn.to_add_out.weight_scale`
- `transformer_blocks.11.attn.to_k.bias`
- `transformer_blocks.11.attn.to_k.weight`
- `transformer_blocks.11.attn.to_k.weight_scale`
- `transformer_blocks.11.attn.to_out.0.bias`
- `transformer_blocks.11.attn.to_out.0.weight`
- `transformer_blocks.11.attn.to_out.0.weight_scale`
- `transformer_blocks.11.attn.to_q.bias`
- `transformer_blocks.11.attn.to_q.weight`
- `transformer_blocks.11.attn.to_q.weight_scale`
- `transformer_blocks.11.attn.to_v.bias`
- `transformer_blocks.11.attn.to_v.weight`
- `transformer_blocks.11.attn.to_v.weight_scale`
- `transformer_blocks.11.img_mlp.net.0.proj.bias`
- `transformer_blocks.11.img_mlp.net.0.proj.weight`
- `transformer_blocks.11.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.11.img_mlp.net.2.bias`
- `transformer_blocks.11.img_mlp.net.2.weight`
- `transformer_blocks.11.img_mlp.net.2.weight_scale`
- `transformer_blocks.11.img_mod.1.bias`
- `transformer_blocks.11.img_mod.1.weight`
- `transformer_blocks.11.img_mod.1.weight_scale`
- `transformer_blocks.11.txt_mlp.net.0.proj.bias`
- `transformer_blocks.11.txt_mlp.net.0.proj.weight`
- `transformer_blocks.11.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.11.txt_mlp.net.2.bias`
- `transformer_blocks.11.txt_mlp.net.2.weight`
- `transformer_blocks.11.txt_mlp.net.2.weight_scale`
- `transformer_blocks.11.txt_mod.1.bias`
- `transformer_blocks.11.txt_mod.1.weight`
- `transformer_blocks.11.txt_mod.1.weight_scale`
- `transformer_blocks.12.attn.add_k_proj.bias`
- `transformer_blocks.12.attn.add_k_proj.weight`
- `transformer_blocks.12.attn.add_k_proj.weight_scale`
- `transformer_blocks.12.attn.add_q_proj.bias`
- `transformer_blocks.12.attn.add_q_proj.weight`
- `transformer_blocks.12.attn.add_q_proj.weight_scale`
- `transformer_blocks.12.attn.add_v_proj.bias`
- `transformer_blocks.12.attn.add_v_proj.weight`
- `transformer_blocks.12.attn.add_v_proj.weight_scale`
- `transformer_blocks.12.attn.norm_added_k.weight`
- `transformer_blocks.12.attn.norm_added_q.weight`
- `transformer_blocks.12.attn.norm_k.weight`
- `transformer_blocks.12.attn.norm_q.weight`
- `transformer_blocks.12.attn.to_add_out.bias`
- `transformer_blocks.12.attn.to_add_out.weight`
- `transformer_blocks.12.attn.to_add_out.weight_scale`
- `transformer_blocks.12.attn.to_k.bias`
- `transformer_blocks.12.attn.to_k.weight`
- `transformer_blocks.12.attn.to_k.weight_scale`
- `transformer_blocks.12.attn.to_out.0.bias`
- `transformer_blocks.12.attn.to_out.0.weight`
- `transformer_blocks.12.attn.to_out.0.weight_scale`
- `transformer_blocks.12.attn.to_q.bias`
- `transformer_blocks.12.attn.to_q.weight`
- `transformer_blocks.12.attn.to_q.weight_scale`
- `transformer_blocks.12.attn.to_v.bias`
- `transformer_blocks.12.attn.to_v.weight`
- `transformer_blocks.12.attn.to_v.weight_scale`
- `transformer_blocks.12.img_mlp.net.0.proj.bias`
- `transformer_blocks.12.img_mlp.net.0.proj.weight`
- `transformer_blocks.12.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.12.img_mlp.net.2.bias`
- `transformer_blocks.12.img_mlp.net.2.weight`
- `transformer_blocks.12.img_mlp.net.2.weight_scale`
- `transformer_blocks.12.img_mod.1.bias`
- `transformer_blocks.12.img_mod.1.weight`
- `transformer_blocks.12.img_mod.1.weight_scale`
- `transformer_blocks.12.txt_mlp.net.0.proj.bias`
- `transformer_blocks.12.txt_mlp.net.0.proj.weight`
- `transformer_blocks.12.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.12.txt_mlp.net.2.bias`
- `transformer_blocks.12.txt_mlp.net.2.weight`
- `transformer_blocks.12.txt_mlp.net.2.weight_scale`
- `transformer_blocks.12.txt_mod.1.bias`
- `transformer_blocks.12.txt_mod.1.weight`
- `transformer_blocks.12.txt_mod.1.weight_scale`
- `transformer_blocks.13.attn.add_k_proj.bias`
- `transformer_blocks.13.attn.add_k_proj.weight`
- `transformer_blocks.13.attn.add_k_proj.weight_scale`
- `transformer_blocks.13.attn.add_q_proj.bias`
- `transformer_blocks.13.attn.add_q_proj.weight`
- `transformer_blocks.13.attn.add_q_proj.weight_scale`
- `transformer_blocks.13.attn.add_v_proj.bias`
- `transformer_blocks.13.attn.add_v_proj.weight`
- `transformer_blocks.13.attn.add_v_proj.weight_scale`
- `transformer_blocks.13.attn.norm_added_k.weight`
- `transformer_blocks.13.attn.norm_added_q.weight`
- `transformer_blocks.13.attn.norm_k.weight`
- `transformer_blocks.13.attn.norm_q.weight`
- `transformer_blocks.13.attn.to_add_out.bias`
- `transformer_blocks.13.attn.to_add_out.weight`
- `transformer_blocks.13.attn.to_add_out.weight_scale`
- `transformer_blocks.13.attn.to_k.bias`
- `transformer_blocks.13.attn.to_k.weight`
- `transformer_blocks.13.attn.to_k.weight_scale`
- `transformer_blocks.13.attn.to_out.0.bias`
- `transformer_blocks.13.attn.to_out.0.weight`
- `transformer_blocks.13.attn.to_out.0.weight_scale`
- `transformer_blocks.13.attn.to_q.bias`
- `transformer_blocks.13.attn.to_q.weight`
- `transformer_blocks.13.attn.to_q.weight_scale`
- `transformer_blocks.13.attn.to_v.bias`
- `transformer_blocks.13.attn.to_v.weight`
- `transformer_blocks.13.attn.to_v.weight_scale`
- `transformer_blocks.13.img_mlp.net.0.proj.bias`
- `transformer_blocks.13.img_mlp.net.0.proj.weight`
- `transformer_blocks.13.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.13.img_mlp.net.2.bias`
- `transformer_blocks.13.img_mlp.net.2.weight`
- `transformer_blocks.13.img_mlp.net.2.weight_scale`
- `transformer_blocks.13.img_mod.1.bias`
- `transformer_blocks.13.img_mod.1.weight`
- `transformer_blocks.13.img_mod.1.weight_scale`
- `transformer_blocks.13.txt_mlp.net.0.proj.bias`
- `transformer_blocks.13.txt_mlp.net.0.proj.weight`
- `transformer_blocks.13.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.13.txt_mlp.net.2.bias`
- `transformer_blocks.13.txt_mlp.net.2.weight`
- `transformer_blocks.13.txt_mlp.net.2.weight_scale`
- `transformer_blocks.13.txt_mod.1.bias`
- `transformer_blocks.13.txt_mod.1.weight`
- `transformer_blocks.13.txt_mod.1.weight_scale`
- `transformer_blocks.14.attn.add_k_proj.bias`
- `transformer_blocks.14.attn.add_k_proj.weight`
- `transformer_blocks.14.attn.add_k_proj.weight_scale`
- `transformer_blocks.14.attn.add_q_proj.bias`
- `transformer_blocks.14.attn.add_q_proj.weight`
- `transformer_blocks.14.attn.add_q_proj.weight_scale`
- `transformer_blocks.14.attn.add_v_proj.bias`
- `transformer_blocks.14.attn.add_v_proj.weight`
- `transformer_blocks.14.attn.add_v_proj.weight_scale`
- `transformer_blocks.14.attn.norm_added_k.weight`
- `transformer_blocks.14.attn.norm_added_q.weight`
- `transformer_blocks.14.attn.norm_k.weight`
- `transformer_blocks.14.attn.norm_q.weight`
- `transformer_blocks.14.attn.to_add_out.bias`
- `transformer_blocks.14.attn.to_add_out.weight`
- `transformer_blocks.14.attn.to_add_out.weight_scale`
- `transformer_blocks.14.attn.to_k.bias`
- `transformer_blocks.14.attn.to_k.weight`
- `transformer_blocks.14.attn.to_k.weight_scale`
- `transformer_blocks.14.attn.to_out.0.bias`
- `transformer_blocks.14.attn.to_out.0.weight`
- `transformer_blocks.14.attn.to_out.0.weight_scale`
- `transformer_blocks.14.attn.to_q.bias`
- `transformer_blocks.14.attn.to_q.weight`
- `transformer_blocks.14.attn.to_q.weight_scale`
- `transformer_blocks.14.attn.to_v.bias`
- `transformer_blocks.14.attn.to_v.weight`
- `transformer_blocks.14.attn.to_v.weight_scale`
- `transformer_blocks.14.img_mlp.net.0.proj.bias`
- `transformer_blocks.14.img_mlp.net.0.proj.weight`
- `transformer_blocks.14.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.14.img_mlp.net.2.bias`
- `transformer_blocks.14.img_mlp.net.2.weight`
- `transformer_blocks.14.img_mlp.net.2.weight_scale`
- `transformer_blocks.14.img_mod.1.bias`
- `transformer_blocks.14.img_mod.1.weight`
- `transformer_blocks.14.img_mod.1.weight_scale`
- `transformer_blocks.14.txt_mlp.net.0.proj.bias`
- `transformer_blocks.14.txt_mlp.net.0.proj.weight`
- `transformer_blocks.14.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.14.txt_mlp.net.2.bias`
- `transformer_blocks.14.txt_mlp.net.2.weight`
- `transformer_blocks.14.txt_mlp.net.2.weight_scale`
- `transformer_blocks.14.txt_mod.1.bias`
- `transformer_blocks.14.txt_mod.1.weight`
- `transformer_blocks.14.txt_mod.1.weight_scale`
- `transformer_blocks.15.attn.add_k_proj.bias`
- `transformer_blocks.15.attn.add_k_proj.weight`
- `transformer_blocks.15.attn.add_k_proj.weight_scale`
- `transformer_blocks.15.attn.add_q_proj.bias`
- `transformer_blocks.15.attn.add_q_proj.weight`
- `transformer_blocks.15.attn.add_q_proj.weight_scale`
- `transformer_blocks.15.attn.add_v_proj.bias`
- `transformer_blocks.15.attn.add_v_proj.weight`
- `transformer_blocks.15.attn.add_v_proj.weight_scale`
- `transformer_blocks.15.attn.norm_added_k.weight`
- `transformer_blocks.15.attn.norm_added_q.weight`
- `transformer_blocks.15.attn.norm_k.weight`
- `transformer_blocks.15.attn.norm_q.weight`
- `transformer_blocks.15.attn.to_add_out.bias`
- `transformer_blocks.15.attn.to_add_out.weight`
- `transformer_blocks.15.attn.to_add_out.weight_scale`
- `transformer_blocks.15.attn.to_k.bias`
- `transformer_blocks.15.attn.to_k.weight`
- `transformer_blocks.15.attn.to_k.weight_scale`
- `transformer_blocks.15.attn.to_out.0.bias`
- `transformer_blocks.15.attn.to_out.0.weight`
- `transformer_blocks.15.attn.to_out.0.weight_scale`
- `transformer_blocks.15.attn.to_q.bias`
- `transformer_blocks.15.attn.to_q.weight`
- `transformer_blocks.15.attn.to_q.weight_scale`
- `transformer_blocks.15.attn.to_v.bias`
- `transformer_blocks.15.attn.to_v.weight`
- `transformer_blocks.15.attn.to_v.weight_scale`
- `transformer_blocks.15.img_mlp.net.0.proj.bias`
- `transformer_blocks.15.img_mlp.net.0.proj.weight`
- `transformer_blocks.15.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.15.img_mlp.net.2.bias`
- `transformer_blocks.15.img_mlp.net.2.weight`
- `transformer_blocks.15.img_mlp.net.2.weight_scale`
- `transformer_blocks.15.img_mod.1.bias`
- `transformer_blocks.15.img_mod.1.weight`
- `transformer_blocks.15.img_mod.1.weight_scale`
- `transformer_blocks.15.txt_mlp.net.0.proj.bias`
- `transformer_blocks.15.txt_mlp.net.0.proj.weight`
- `transformer_blocks.15.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.15.txt_mlp.net.2.bias`
- `transformer_blocks.15.txt_mlp.net.2.weight`
- `transformer_blocks.15.txt_mlp.net.2.weight_scale`
- `transformer_blocks.15.txt_mod.1.bias`
- `transformer_blocks.15.txt_mod.1.weight`
- `transformer_blocks.15.txt_mod.1.weight_scale`
- `transformer_blocks.16.attn.add_k_proj.bias`
- `transformer_blocks.16.attn.add_k_proj.weight`
- `transformer_blocks.16.attn.add_k_proj.weight_scale`
- `transformer_blocks.16.attn.add_q_proj.bias`
- `transformer_blocks.16.attn.add_q_proj.weight`
- `transformer_blocks.16.attn.add_q_proj.weight_scale`
- `transformer_blocks.16.attn.add_v_proj.bias`
- `transformer_blocks.16.attn.add_v_proj.weight`
- `transformer_blocks.16.attn.add_v_proj.weight_scale`
- `transformer_blocks.16.attn.norm_added_k.weight`
- `transformer_blocks.16.attn.norm_added_q.weight`
- `transformer_blocks.16.attn.norm_k.weight`
- `transformer_blocks.16.attn.norm_q.weight`
- `transformer_blocks.16.attn.to_add_out.bias`
- `transformer_blocks.16.attn.to_add_out.weight`
- `transformer_blocks.16.attn.to_add_out.weight_scale`
- `transformer_blocks.16.attn.to_k.bias`
- `transformer_blocks.16.attn.to_k.weight`
- `transformer_blocks.16.attn.to_k.weight_scale`
- `transformer_blocks.16.attn.to_out.0.bias`
- `transformer_blocks.16.attn.to_out.0.weight`
- `transformer_blocks.16.attn.to_out.0.weight_scale`
- `transformer_blocks.16.attn.to_q.bias`
- `transformer_blocks.16.attn.to_q.weight`
- `transformer_blocks.16.attn.to_q.weight_scale`
- `transformer_blocks.16.attn.to_v.bias`
- `transformer_blocks.16.attn.to_v.weight`
- `transformer_blocks.16.attn.to_v.weight_scale`
- `transformer_blocks.16.img_mlp.net.0.proj.bias`
- `transformer_blocks.16.img_mlp.net.0.proj.weight`
- `transformer_blocks.16.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.16.img_mlp.net.2.bias`
- `transformer_blocks.16.img_mlp.net.2.weight`
- `transformer_blocks.16.img_mlp.net.2.weight_scale`
- `transformer_blocks.16.img_mod.1.bias`
- `transformer_blocks.16.img_mod.1.weight`
- `transformer_blocks.16.img_mod.1.weight_scale`
- `transformer_blocks.16.txt_mlp.net.0.proj.bias`
- `transformer_blocks.16.txt_mlp.net.0.proj.weight`
- `transformer_blocks.16.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.16.txt_mlp.net.2.bias`
- `transformer_blocks.16.txt_mlp.net.2.weight`
- `transformer_blocks.16.txt_mlp.net.2.weight_scale`
- `transformer_blocks.16.txt_mod.1.bias`
- `transformer_blocks.16.txt_mod.1.weight`
- `transformer_blocks.16.txt_mod.1.weight_scale`
- `transformer_blocks.17.attn.add_k_proj.bias`
- `transformer_blocks.17.attn.add_k_proj.weight`
- `transformer_blocks.17.attn.add_k_proj.weight_scale`
- `transformer_blocks.17.attn.add_q_proj.bias`
- `transformer_blocks.17.attn.add_q_proj.weight`
- `transformer_blocks.17.attn.add_q_proj.weight_scale`
- `transformer_blocks.17.attn.add_v_proj.bias`
- `transformer_blocks.17.attn.add_v_proj.weight`
- `transformer_blocks.17.attn.add_v_proj.weight_scale`
- `transformer_blocks.17.attn.norm_added_k.weight`
- `transformer_blocks.17.attn.norm_added_q.weight`
- `transformer_blocks.17.attn.norm_k.weight`
- `transformer_blocks.17.attn.norm_q.weight`
- `transformer_blocks.17.attn.to_add_out.bias`
- `transformer_blocks.17.attn.to_add_out.weight`
- `transformer_blocks.17.attn.to_add_out.weight_scale`
- `transformer_blocks.17.attn.to_k.bias`
- `transformer_blocks.17.attn.to_k.weight`
- `transformer_blocks.17.attn.to_k.weight_scale`
- `transformer_blocks.17.attn.to_out.0.bias`
- `transformer_blocks.17.attn.to_out.0.weight`
- `transformer_blocks.17.attn.to_out.0.weight_scale`
- `transformer_blocks.17.attn.to_q.bias`
- `transformer_blocks.17.attn.to_q.weight`
- `transformer_blocks.17.attn.to_q.weight_scale`
- `transformer_blocks.17.attn.to_v.bias`
- `transformer_blocks.17.attn.to_v.weight`
- `transformer_blocks.17.attn.to_v.weight_scale`
- `transformer_blocks.17.img_mlp.net.0.proj.bias`
- `transformer_blocks.17.img_mlp.net.0.proj.weight`
- `transformer_blocks.17.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.17.img_mlp.net.2.bias`
- `transformer_blocks.17.img_mlp.net.2.weight`
- `transformer_blocks.17.img_mlp.net.2.weight_scale`
- `transformer_blocks.17.img_mod.1.bias`
- `transformer_blocks.17.img_mod.1.weight`
- `transformer_blocks.17.img_mod.1.weight_scale`
- `transformer_blocks.17.txt_mlp.net.0.proj.bias`
- `transformer_blocks.17.txt_mlp.net.0.proj.weight`
- `transformer_blocks.17.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.17.txt_mlp.net.2.bias`
- `transformer_blocks.17.txt_mlp.net.2.weight`
- `transformer_blocks.17.txt_mlp.net.2.weight_scale`
- `transformer_blocks.17.txt_mod.1.bias`
- `transformer_blocks.17.txt_mod.1.weight`
- `transformer_blocks.17.txt_mod.1.weight_scale`
- `transformer_blocks.18.attn.add_k_proj.bias`
- `transformer_blocks.18.attn.add_k_proj.weight`
- `transformer_blocks.18.attn.add_k_proj.weight_scale`
- `transformer_blocks.18.attn.add_q_proj.bias`
- `transformer_blocks.18.attn.add_q_proj.weight`
- `transformer_blocks.18.attn.add_q_proj.weight_scale`
- `transformer_blocks.18.attn.add_v_proj.bias`
- `transformer_blocks.18.attn.add_v_proj.weight`
- `transformer_blocks.18.attn.add_v_proj.weight_scale`
- `transformer_blocks.18.attn.norm_added_k.weight`
- `transformer_blocks.18.attn.norm_added_q.weight`
- `transformer_blocks.18.attn.norm_k.weight`
- `transformer_blocks.18.attn.norm_q.weight`
- `transformer_blocks.18.attn.to_add_out.bias`
- `transformer_blocks.18.attn.to_add_out.weight`
- `transformer_blocks.18.attn.to_add_out.weight_scale`
- `transformer_blocks.18.attn.to_k.bias`
- `transformer_blocks.18.attn.to_k.weight`
- `transformer_blocks.18.attn.to_k.weight_scale`
- `transformer_blocks.18.attn.to_out.0.bias`
- `transformer_blocks.18.attn.to_out.0.weight`
- `transformer_blocks.18.attn.to_out.0.weight_scale`
- `transformer_blocks.18.attn.to_q.bias`
- `transformer_blocks.18.attn.to_q.weight`
- `transformer_blocks.18.attn.to_q.weight_scale`
- `transformer_blocks.18.attn.to_v.bias`
- `transformer_blocks.18.attn.to_v.weight`
- `transformer_blocks.18.attn.to_v.weight_scale`
- `transformer_blocks.18.img_mlp.net.0.proj.bias`
- `transformer_blocks.18.img_mlp.net.0.proj.weight`
- `transformer_blocks.18.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.18.img_mlp.net.2.bias`
- `transformer_blocks.18.img_mlp.net.2.weight`
- `transformer_blocks.18.img_mlp.net.2.weight_scale`
- `transformer_blocks.18.img_mod.1.bias`
- `transformer_blocks.18.img_mod.1.weight`
- `transformer_blocks.18.img_mod.1.weight_scale`
- `transformer_blocks.18.txt_mlp.net.0.proj.bias`
- `transformer_blocks.18.txt_mlp.net.0.proj.weight`
- `transformer_blocks.18.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.18.txt_mlp.net.2.bias`
- `transformer_blocks.18.txt_mlp.net.2.weight`
- `transformer_blocks.18.txt_mlp.net.2.weight_scale`
- `transformer_blocks.18.txt_mod.1.bias`
- `transformer_blocks.18.txt_mod.1.weight`
- `transformer_blocks.18.txt_mod.1.weight_scale`
- `transformer_blocks.19.attn.add_k_proj.bias`
- `transformer_blocks.19.attn.add_k_proj.weight`
- `transformer_blocks.19.attn.add_k_proj.weight_scale`
- `transformer_blocks.19.attn.add_q_proj.bias`
- `transformer_blocks.19.attn.add_q_proj.weight`
- `transformer_blocks.19.attn.add_q_proj.weight_scale`
- `transformer_blocks.19.attn.add_v_proj.bias`
- `transformer_blocks.19.attn.add_v_proj.weight`
- `transformer_blocks.19.attn.add_v_proj.weight_scale`
- `transformer_blocks.19.attn.norm_added_k.weight`
- `transformer_blocks.19.attn.norm_added_q.weight`
- `transformer_blocks.19.attn.norm_k.weight`
- `transformer_blocks.19.attn.norm_q.weight`
- `transformer_blocks.19.attn.to_add_out.bias`
- `transformer_blocks.19.attn.to_add_out.weight`
- `transformer_blocks.19.attn.to_add_out.weight_scale`
- `transformer_blocks.19.attn.to_k.bias`
- `transformer_blocks.19.attn.to_k.weight`
- `transformer_blocks.19.attn.to_k.weight_scale`
- `transformer_blocks.19.attn.to_out.0.bias`
- `transformer_blocks.19.attn.to_out.0.weight`
- `transformer_blocks.19.attn.to_out.0.weight_scale`
- `transformer_blocks.19.attn.to_q.bias`
- `transformer_blocks.19.attn.to_q.weight`
- `transformer_blocks.19.attn.to_q.weight_scale`
- `transformer_blocks.19.attn.to_v.bias`
- `transformer_blocks.19.attn.to_v.weight`
- `transformer_blocks.19.attn.to_v.weight_scale`
- `transformer_blocks.19.img_mlp.net.0.proj.bias`
- `transformer_blocks.19.img_mlp.net.0.proj.weight`
- `transformer_blocks.19.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.19.img_mlp.net.2.bias`
- `transformer_blocks.19.img_mlp.net.2.weight`
- `transformer_blocks.19.img_mlp.net.2.weight_scale`
- `transformer_blocks.19.img_mod.1.bias`
- `transformer_blocks.19.img_mod.1.weight`
- `transformer_blocks.19.img_mod.1.weight_scale`
- `transformer_blocks.19.txt_mlp.net.0.proj.bias`
- `transformer_blocks.19.txt_mlp.net.0.proj.weight`
- `transformer_blocks.19.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.19.txt_mlp.net.2.bias`
- `transformer_blocks.19.txt_mlp.net.2.weight`
- `transformer_blocks.19.txt_mlp.net.2.weight_scale`
- `transformer_blocks.19.txt_mod.1.bias`
- `transformer_blocks.19.txt_mod.1.weight`
- `transformer_blocks.19.txt_mod.1.weight_scale`
- `transformer_blocks.2.attn.add_k_proj.bias`
- `transformer_blocks.2.attn.add_k_proj.weight`
- `transformer_blocks.2.attn.add_k_proj.weight_scale`
- `transformer_blocks.2.attn.add_q_proj.bias`
- `transformer_blocks.2.attn.add_q_proj.weight`
- `transformer_blocks.2.attn.add_q_proj.weight_scale`
- `transformer_blocks.2.attn.add_v_proj.bias`
- `transformer_blocks.2.attn.add_v_proj.weight`
- `transformer_blocks.2.attn.add_v_proj.weight_scale`
- `transformer_blocks.2.attn.norm_added_k.weight`
- `transformer_blocks.2.attn.norm_added_q.weight`
- `transformer_blocks.2.attn.norm_k.weight`
- `transformer_blocks.2.attn.norm_q.weight`
- `transformer_blocks.2.attn.to_add_out.bias`
- `transformer_blocks.2.attn.to_add_out.weight`
- `transformer_blocks.2.attn.to_add_out.weight_scale`
- `transformer_blocks.2.attn.to_k.bias`
- `transformer_blocks.2.attn.to_k.weight`
- `transformer_blocks.2.attn.to_k.weight_scale`
- `transformer_blocks.2.attn.to_out.0.bias`
- `transformer_blocks.2.attn.to_out.0.weight`
- `transformer_blocks.2.attn.to_out.0.weight_scale`
- `transformer_blocks.2.attn.to_q.bias`
- `transformer_blocks.2.attn.to_q.weight`
- `transformer_blocks.2.attn.to_q.weight_scale`
- `transformer_blocks.2.attn.to_v.bias`
- `transformer_blocks.2.attn.to_v.weight`
- `transformer_blocks.2.attn.to_v.weight_scale`
- `transformer_blocks.2.img_mlp.net.0.proj.bias`
- `transformer_blocks.2.img_mlp.net.0.proj.weight`
- `transformer_blocks.2.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.2.img_mlp.net.2.bias`
- `transformer_blocks.2.img_mlp.net.2.weight`
- `transformer_blocks.2.img_mlp.net.2.weight_scale`
- `transformer_blocks.2.img_mod.1.bias`
- `transformer_blocks.2.img_mod.1.weight`
- `transformer_blocks.2.img_mod.1.weight_scale`
- `transformer_blocks.2.txt_mlp.net.0.proj.bias`
- `transformer_blocks.2.txt_mlp.net.0.proj.weight`
- `transformer_blocks.2.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.2.txt_mlp.net.2.bias`
- `transformer_blocks.2.txt_mlp.net.2.weight`
- `transformer_blocks.2.txt_mlp.net.2.weight_scale`
- `transformer_blocks.2.txt_mod.1.bias`
- `transformer_blocks.2.txt_mod.1.weight`
- `transformer_blocks.2.txt_mod.1.weight_scale`
- `transformer_blocks.20.attn.add_k_proj.bias`
- `transformer_blocks.20.attn.add_k_proj.weight`
- `transformer_blocks.20.attn.add_k_proj.weight_scale`
- `transformer_blocks.20.attn.add_q_proj.bias`
- `transformer_blocks.20.attn.add_q_proj.weight`
- `transformer_blocks.20.attn.add_q_proj.weight_scale`
- `transformer_blocks.20.attn.add_v_proj.bias`
- `transformer_blocks.20.attn.add_v_proj.weight`
- `transformer_blocks.20.attn.add_v_proj.weight_scale`
- `transformer_blocks.20.attn.norm_added_k.weight`
- `transformer_blocks.20.attn.norm_added_q.weight`
- `transformer_blocks.20.attn.norm_k.weight`
- `transformer_blocks.20.attn.norm_q.weight`
- `transformer_blocks.20.attn.to_add_out.bias`
- `transformer_blocks.20.attn.to_add_out.weight`
- `transformer_blocks.20.attn.to_add_out.weight_scale`
- `transformer_blocks.20.attn.to_k.bias`
- `transformer_blocks.20.attn.to_k.weight`
- `transformer_blocks.20.attn.to_k.weight_scale`
- `transformer_blocks.20.attn.to_out.0.bias`
- `transformer_blocks.20.attn.to_out.0.weight`
- `transformer_blocks.20.attn.to_out.0.weight_scale`
- `transformer_blocks.20.attn.to_q.bias`
- `transformer_blocks.20.attn.to_q.weight`
- `transformer_blocks.20.attn.to_q.weight_scale`
- `transformer_blocks.20.attn.to_v.bias`
- `transformer_blocks.20.attn.to_v.weight`
- `transformer_blocks.20.attn.to_v.weight_scale`
- `transformer_blocks.20.img_mlp.net.0.proj.bias`
- `transformer_blocks.20.img_mlp.net.0.proj.weight`
- `transformer_blocks.20.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.20.img_mlp.net.2.bias`
- `transformer_blocks.20.img_mlp.net.2.weight`
- `transformer_blocks.20.img_mlp.net.2.weight_scale`
- `transformer_blocks.20.img_mod.1.bias`
- `transformer_blocks.20.img_mod.1.weight`
- `transformer_blocks.20.img_mod.1.weight_scale`
- `transformer_blocks.20.txt_mlp.net.0.proj.bias`
- `transformer_blocks.20.txt_mlp.net.0.proj.weight`
- `transformer_blocks.20.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.20.txt_mlp.net.2.bias`
- `transformer_blocks.20.txt_mlp.net.2.weight`
- `transformer_blocks.20.txt_mlp.net.2.weight_scale`
- `transformer_blocks.20.txt_mod.1.bias`
- `transformer_blocks.20.txt_mod.1.weight`
- `transformer_blocks.20.txt_mod.1.weight_scale`
- `transformer_blocks.21.attn.add_k_proj.bias`
- `transformer_blocks.21.attn.add_k_proj.weight`
- `transformer_blocks.21.attn.add_k_proj.weight_scale`
- `transformer_blocks.21.attn.add_q_proj.bias`
- `transformer_blocks.21.attn.add_q_proj.weight`
- `transformer_blocks.21.attn.add_q_proj.weight_scale`
- `transformer_blocks.21.attn.add_v_proj.bias`
- `transformer_blocks.21.attn.add_v_proj.weight`
- `transformer_blocks.21.attn.add_v_proj.weight_scale`
- `transformer_blocks.21.attn.norm_added_k.weight`
- `transformer_blocks.21.attn.norm_added_q.weight`
- `transformer_blocks.21.attn.norm_k.weight`
- `transformer_blocks.21.attn.norm_q.weight`
- `transformer_blocks.21.attn.to_add_out.bias`
- `transformer_blocks.21.attn.to_add_out.weight`
- `transformer_blocks.21.attn.to_add_out.weight_scale`
- `transformer_blocks.21.attn.to_k.bias`
- `transformer_blocks.21.attn.to_k.weight`
- `transformer_blocks.21.attn.to_k.weight_scale`
- `transformer_blocks.21.attn.to_out.0.bias`
- `transformer_blocks.21.attn.to_out.0.weight`
- `transformer_blocks.21.attn.to_out.0.weight_scale`
- `transformer_blocks.21.attn.to_q.bias`
- `transformer_blocks.21.attn.to_q.weight`
- `transformer_blocks.21.attn.to_q.weight_scale`
- `transformer_blocks.21.attn.to_v.bias`
- `transformer_blocks.21.attn.to_v.weight`
- `transformer_blocks.21.attn.to_v.weight_scale`
- `transformer_blocks.21.img_mlp.net.0.proj.bias`
- `transformer_blocks.21.img_mlp.net.0.proj.weight`
- `transformer_blocks.21.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.21.img_mlp.net.2.bias`
- `transformer_blocks.21.img_mlp.net.2.weight`
- `transformer_blocks.21.img_mlp.net.2.weight_scale`
- `transformer_blocks.21.img_mod.1.bias`
- `transformer_blocks.21.img_mod.1.weight`
- `transformer_blocks.21.img_mod.1.weight_scale`
- `transformer_blocks.21.txt_mlp.net.0.proj.bias`
- `transformer_blocks.21.txt_mlp.net.0.proj.weight`
- `transformer_blocks.21.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.21.txt_mlp.net.2.bias`
- `transformer_blocks.21.txt_mlp.net.2.weight`
- `transformer_blocks.21.txt_mlp.net.2.weight_scale`
- `transformer_blocks.21.txt_mod.1.bias`
- `transformer_blocks.21.txt_mod.1.weight`
- `transformer_blocks.21.txt_mod.1.weight_scale`
- `transformer_blocks.22.attn.add_k_proj.bias`
- `transformer_blocks.22.attn.add_k_proj.weight`
- `transformer_blocks.22.attn.add_k_proj.weight_scale`
- `transformer_blocks.22.attn.add_q_proj.bias`
- `transformer_blocks.22.attn.add_q_proj.weight`
- `transformer_blocks.22.attn.add_q_proj.weight_scale`
- `transformer_blocks.22.attn.add_v_proj.bias`
- `transformer_blocks.22.attn.add_v_proj.weight`
- `transformer_blocks.22.attn.add_v_proj.weight_scale`
- `transformer_blocks.22.attn.norm_added_k.weight`
- `transformer_blocks.22.attn.norm_added_q.weight`
- `transformer_blocks.22.attn.norm_k.weight`
- `transformer_blocks.22.attn.norm_q.weight`
- `transformer_blocks.22.attn.to_add_out.bias`
- `transformer_blocks.22.attn.to_add_out.weight`
- `transformer_blocks.22.attn.to_add_out.weight_scale`
- `transformer_blocks.22.attn.to_k.bias`
- `transformer_blocks.22.attn.to_k.weight`
- `transformer_blocks.22.attn.to_k.weight_scale`
- `transformer_blocks.22.attn.to_out.0.bias`
- `transformer_blocks.22.attn.to_out.0.weight`
- `transformer_blocks.22.attn.to_out.0.weight_scale`
- `transformer_blocks.22.attn.to_q.bias`
- `transformer_blocks.22.attn.to_q.weight`
- `transformer_blocks.22.attn.to_q.weight_scale`
- `transformer_blocks.22.attn.to_v.bias`
- `transformer_blocks.22.attn.to_v.weight`
- `transformer_blocks.22.attn.to_v.weight_scale`
- `transformer_blocks.22.img_mlp.net.0.proj.bias`
- `transformer_blocks.22.img_mlp.net.0.proj.weight`
- `transformer_blocks.22.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.22.img_mlp.net.2.bias`
- `transformer_blocks.22.img_mlp.net.2.weight`
- `transformer_blocks.22.img_mlp.net.2.weight_scale`
- `transformer_blocks.22.img_mod.1.bias`
- `transformer_blocks.22.img_mod.1.weight`
- `transformer_blocks.22.img_mod.1.weight_scale`
- `transformer_blocks.22.txt_mlp.net.0.proj.bias`
- `transformer_blocks.22.txt_mlp.net.0.proj.weight`
- `transformer_blocks.22.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.22.txt_mlp.net.2.bias`
- `transformer_blocks.22.txt_mlp.net.2.weight`
- `transformer_blocks.22.txt_mlp.net.2.weight_scale`
- `transformer_blocks.22.txt_mod.1.bias`
- `transformer_blocks.22.txt_mod.1.weight`
- `transformer_blocks.22.txt_mod.1.weight_scale`
- `transformer_blocks.23.attn.add_k_proj.bias`
- `transformer_blocks.23.attn.add_k_proj.weight`
- `transformer_blocks.23.attn.add_k_proj.weight_scale`
- `transformer_blocks.23.attn.add_q_proj.bias`
- `transformer_blocks.23.attn.add_q_proj.weight`
- `transformer_blocks.23.attn.add_q_proj.weight_scale`
- `transformer_blocks.23.attn.add_v_proj.bias`
- `transformer_blocks.23.attn.add_v_proj.weight`
- `transformer_blocks.23.attn.add_v_proj.weight_scale`
- `transformer_blocks.23.attn.norm_added_k.weight`
- `transformer_blocks.23.attn.norm_added_q.weight`
- `transformer_blocks.23.attn.norm_k.weight`
- `transformer_blocks.23.attn.norm_q.weight`
- `transformer_blocks.23.attn.to_add_out.bias`
- `transformer_blocks.23.attn.to_add_out.weight`
- `transformer_blocks.23.attn.to_add_out.weight_scale`
- `transformer_blocks.23.attn.to_k.bias`
- `transformer_blocks.23.attn.to_k.weight`
- `transformer_blocks.23.attn.to_k.weight_scale`
- `transformer_blocks.23.attn.to_out.0.bias`
- `transformer_blocks.23.attn.to_out.0.weight`
- `transformer_blocks.23.attn.to_out.0.weight_scale`
- `transformer_blocks.23.attn.to_q.bias`
- `transformer_blocks.23.attn.to_q.weight`
- `transformer_blocks.23.attn.to_q.weight_scale`
- `transformer_blocks.23.attn.to_v.bias`
- `transformer_blocks.23.attn.to_v.weight`
- `transformer_blocks.23.attn.to_v.weight_scale`
- `transformer_blocks.23.img_mlp.net.0.proj.bias`
- `transformer_blocks.23.img_mlp.net.0.proj.weight`
- `transformer_blocks.23.img_mlp.net.0.proj.weight_scale`
- `transformer_blocks.23.img_mlp.net.2.bias`
- `transformer_blocks.23.img_mlp.net.2.weight`
- `transformer_blocks.23.img_mlp.net.2.weight_scale`
- `transformer_blocks.23.img_mod.1.bias`
- `transformer_blocks.23.img_mod.1.weight`
- `transformer_blocks.23.img_mod.1.weight_scale`
- `transformer_blocks.23.txt_mlp.net.0.proj.bias`
- `transformer_blocks.23.txt_mlp.net.0.proj.weight`
- `transformer_blocks.23.txt_mlp.net.0.proj.weight_scale`
- `transformer_blocks.23.txt_mlp.net.2.bias`
- `transformer_blocks.23.txt_mlp.net.2.weight`
- `transformer_blocks.23.txt_mlp.net.2.weight_scale`
- `transformer_blocks.23.txt_mod.1.bias`
- `transformer_blocks.23.txt_mod.1.weight`
- `transformer_blocks.23.txt_mod.1.weight_scale`
- `transformer_blocks.24.attn.add_k_proj.bias`
- `transformer_blocks.24.attn.add_k_proj.weight`
- `transformer_blocks.24.attn.add_k_proj.weight_scale`
- `transformer_blocks.24.attn.add_q_proj.bias`
- `transformer_blocks.24.attn.add_q_proj.weight`
- `transformer_blocks.24.attn.add_q_proj.weight_scale`
- `transformer_blocks.24.attn.add_v_proj.bias`
- `transformer_blocks.24.attn.add_v_proj.weight`
... and 1973 more tensors