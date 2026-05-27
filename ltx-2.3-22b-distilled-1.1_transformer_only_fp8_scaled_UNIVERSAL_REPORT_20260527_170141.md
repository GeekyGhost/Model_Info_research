# Universal Model Architecture Report v3
**Model:** ltx-2.3-22b-distilled-1.1_transformer_only_fp8_scaled
**Generated:** 2026-05-27 17:01:41
**Total Parameters:** 21,005,081,016
**Total Tensors:** 6820

## Inferred Architecture
- **Type:** Diffusion Transformer
- **Layers:** 48
- **Hidden Size:** 4096
- **Attention Heads:** 16
- **Head Dimension:** 128
- **Cross Attention:** Yes
- **Audio/Lyric Support:** Yes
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
└── **model**
    └── **diffusion_model**
        ├── **adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (4,096 params) (4096,)
        │   │       │   └── **weight** (1,048,576 params) (4096, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (4,096 params) (4096,)
        │   │           └── **weight** (16,777,216 params) (4096, 4096)
        │   └── **linear**
        │       ├── **bias** (36,864 params) (36864,)
        │       └── **weight** (150,994,944 params) (36864, 4096)
        ├── **audio_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (524,288 params) (2048, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (4,194,304 params) (2048, 2048)
        │   └── **linear**
        │       ├── **bias** (18,432 params) (18432,)
        │       └── **weight** (37,748,736 params) (18432, 2048)
        ├── **audio_embeddings_connector**
        │   ├── **learnable_registers** (262,144 params) (128, 2048)
        │   └── **transformer_1d_blocks**
        │       ├── **0**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **1**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **2**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **3**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **4**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **5**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       ├── **6**
        │       │   ├── **attn1**
        │       │   │   ├── **k_norm**
        │       │   │   ├── **q_norm**
        │       │   │   ├── **to_gate_logits**
        │       │   │   ├── **to_k**
        │       │   │   ├── **to_out**
        │       │   │   ├── **to_q**
        │       │   │   └── **to_v**
        │       │   └── **ff**
        │       │       └── **net**
        │       └── **7**
        │           ├── **attn1**
        │           │   ├── **k_norm**
        │           │   ├── **q_norm**
        │           │   ├── **to_gate_logits**
        │           │   ├── **to_k**
        │           │   ├── **to_out**
        │           │   ├── **to_q**
        │           │   └── **to_v**
        │           └── **ff**
        │               └── **net**
        ├── **audio_patchify_proj**
        │   ├── **bias** (2,048 params) (2048,)
        │   └── **weight** (262,144 params) (2048, 128)
        ├── **audio_proj_out**
        │   ├── **bias** (128 params) (128,)
        │   └── **weight** (262,144 params) (128, 2048)
        ├── **audio_prompt_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (524,288 params) (2048, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (4,194,304 params) (2048, 2048)
        │   └── **linear**
        │       ├── **bias** (4,096 params) (4096,)
        │       └── **weight** (8,388,608 params) (4096, 2048)
        ├── **audio_scale_shift_table** (4,096 params) (2, 2048)
        ├── **av_ca_a2v_gate_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (4,096 params) (4096,)
        │   │       │   └── **weight** (1,048,576 params) (4096, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (4,096 params) (4096,)
        │   │           └── **weight** (16,777,216 params) (4096, 4096)
        │   └── **linear**
        │       ├── **bias** (4,096 params) (4096,)
        │       └── **weight** (16,777,216 params) (4096, 4096)
        ├── **av_ca_audio_scale_shift_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (524,288 params) (2048, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (4,194,304 params) (2048, 2048)
        │   └── **linear**
        │       ├── **bias** (8,192 params) (8192,)
        │       └── **weight** (16,777,216 params) (8192, 2048)
        ├── **av_ca_v2a_gate_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (524,288 params) (2048, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (4,194,304 params) (2048, 2048)
        │   └── **linear**
        │       ├── **bias** (2,048 params) (2048,)
        │       └── **weight** (4,194,304 params) (2048, 2048)
        ├── **av_ca_video_scale_shift_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (4,096 params) (4096,)
        │   │       │   └── **weight** (1,048,576 params) (4096, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (4,096 params) (4096,)
        │   │           └── **weight** (16,777,216 params) (4096, 4096)
        │   └── **linear**
        │       ├── **bias** (16,384 params) (16384,)
        │       └── **weight** (67,108,864 params) (16384, 4096)
        ├── **patchify_proj**
        │   ├── **bias** (4,096 params) (4096,)
        │   └── **weight** (524,288 params) (4096, 128)
        ├── **proj_out**
        │   ├── **bias** (128 params) (128,)
        │   └── **weight** (524,288 params) (128, 4096)
        ├── **prompt_adaln_single**
        │   ├── **emb**
        │   │   └── **timestep_embedder**
        │   │       ├── **linear_1**
        │   │       │   ├── **bias** (4,096 params) (4096,)
        │   │       │   └── **weight** (1,048,576 params) (4096, 256)
        │   │       └── **linear_2**
        │   │           ├── **bias** (4,096 params) (4096,)
        │   │           └── **weight** (16,777,216 params) (4096, 4096)
        │   └── **linear**
        │       ├── **bias** (8,192 params) (8192,)
        │       └── **weight** (33,554,432 params) (8192, 4096)
        ├── **scale_shift_table** (8,192 params) (2, 4096)
        ├── **transformer_blocks**
        │   ├── **0**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (8,388,608 params) (2048, 4096)
        │   ├── **1**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (8,388,608 params) (2048, 4096)
        │   ├── **10**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **11**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **12**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **13**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **14**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **15**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **16**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **17**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **18**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **19**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **2**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **20**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **21**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **22**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **23**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **24**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **25**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **26**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **27**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **28**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **29**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **3**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **30**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **31**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **32**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **33**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **34**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **35**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **36**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **37**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **38**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **39**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **4**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **40**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **41**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **42**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **43**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **44**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **45**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **46**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (8,388,608 params) (2048, 4096)
        │   ├── **47**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   └── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       └── **weight** (16,777,216 params) (4096, 4096)
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       └── **weight** (4,194,304 params) (2048, 2048)
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (8,388,608 params) (2048, 4096)
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   └── **weight** (4,194,304 params) (2048, 2048)
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           └── **weight** (8,388,608 params) (2048, 4096)
        │   ├── **5**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **6**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **7**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   ├── **8**
        │   │   ├── **attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (4,096 params) (4096,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (4,096 params) (4096,)
        │   │   │   │   ├── **comfy_quant** (64 params) (64,)
        │   │   │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (4,096 params) (4096,)
        │   │   │       ├── **comfy_quant** (64 params) (64,)
        │   │   │       ├── **weight** (16,777,216 params) (4096, 4096)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn1**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_attn2**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (65,536 params) (32, 2048)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **audio_ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │   │   ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │   │   ├── **audio_to_video_attn**
        │   │   │   ├── **k_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **q_norm**
        │   │   │   │   └── **weight** (2,048 params) (2048,)
        │   │   │   ├── **to_gate_logits**
        │   │   │   │   ├── **bias** (32 params) (32,)
        │   │   │   │   └── **weight** (131,072 params) (32, 4096)
        │   │   │   ├── **to_k**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   ├── **to_out**
        │   │   │   │   └── **0**
        │   │   │   ├── **to_q**
        │   │   │   │   ├── **bias** (2,048 params) (2048,)
        │   │   │   │   ├── **comfy_quant** (63 params) (63,)
        │   │   │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │   │   │   └── **weight_scale** (1 params) ()
        │   │   │   └── **to_v**
        │   │   │       ├── **bias** (2,048 params) (2048,)
        │   │   │       ├── **comfy_quant** (63 params) (63,)
        │   │   │       ├── **weight** (4,194,304 params) (2048, 2048)
        │   │   │       └── **weight_scale** (1 params) ()
        │   │   ├── **ff**
        │   │   │   └── **net**
        │   │   │       ├── **0**
        │   │   │       └── **2**
        │   │   ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │   │   ├── **scale_shift_table** (36,864 params) (9, 4096)
        │   │   ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │   │   ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │   │   └── **video_to_audio_attn**
        │   │       ├── **k_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **q_norm**
        │   │       │   └── **weight** (2,048 params) (2048,)
        │   │       ├── **to_gate_logits**
        │   │       │   ├── **bias** (32 params) (32,)
        │   │       │   └── **weight** (65,536 params) (32, 2048)
        │   │       ├── **to_k**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (8,388,608 params) (2048, 4096)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       ├── **to_out**
        │   │       │   └── **0**
        │   │       ├── **to_q**
        │   │       │   ├── **bias** (2,048 params) (2048,)
        │   │       │   ├── **comfy_quant** (63 params) (63,)
        │   │       │   ├── **weight** (4,194,304 params) (2048, 2048)
        │   │       │   └── **weight_scale** (1 params) ()
        │   │       └── **to_v**
        │   │           ├── **bias** (2,048 params) (2048,)
        │   │           ├── **comfy_quant** (63 params) (63,)
        │   │           ├── **weight** (8,388,608 params) (2048, 4096)
        │   │           └── **weight_scale** (1 params) ()
        │   └── **9**
        │       ├── **attn1**
        │       │   ├── **k_norm**
        │       │   │   └── **weight** (4,096 params) (4096,)
        │       │   ├── **q_norm**
        │       │   │   └── **weight** (4,096 params) (4096,)
        │       │   ├── **to_gate_logits**
        │       │   │   ├── **bias** (32 params) (32,)
        │       │   │   └── **weight** (131,072 params) (32, 4096)
        │       │   ├── **to_k**
        │       │   │   ├── **bias** (4,096 params) (4096,)
        │       │   │   ├── **comfy_quant** (64 params) (64,)
        │       │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   ├── **to_out**
        │       │   │   └── **0**
        │       │   ├── **to_q**
        │       │   │   ├── **bias** (4,096 params) (4096,)
        │       │   │   ├── **comfy_quant** (64 params) (64,)
        │       │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   └── **to_v**
        │       │       ├── **bias** (4,096 params) (4096,)
        │       │       ├── **comfy_quant** (64 params) (64,)
        │       │       ├── **weight** (16,777,216 params) (4096, 4096)
        │       │       └── **weight_scale** (1 params) ()
        │       ├── **attn2**
        │       │   ├── **k_norm**
        │       │   │   └── **weight** (4,096 params) (4096,)
        │       │   ├── **q_norm**
        │       │   │   └── **weight** (4,096 params) (4096,)
        │       │   ├── **to_gate_logits**
        │       │   │   ├── **bias** (32 params) (32,)
        │       │   │   └── **weight** (131,072 params) (32, 4096)
        │       │   ├── **to_k**
        │       │   │   ├── **bias** (4,096 params) (4096,)
        │       │   │   ├── **comfy_quant** (64 params) (64,)
        │       │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   ├── **to_out**
        │       │   │   └── **0**
        │       │   ├── **to_q**
        │       │   │   ├── **bias** (4,096 params) (4096,)
        │       │   │   ├── **comfy_quant** (64 params) (64,)
        │       │   │   ├── **weight** (16,777,216 params) (4096, 4096)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   └── **to_v**
        │       │       ├── **bias** (4,096 params) (4096,)
        │       │       ├── **comfy_quant** (64 params) (64,)
        │       │       ├── **weight** (16,777,216 params) (4096, 4096)
        │       │       └── **weight_scale** (1 params) ()
        │       ├── **audio_attn1**
        │       │   ├── **k_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **q_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **to_gate_logits**
        │       │   │   ├── **bias** (32 params) (32,)
        │       │   │   └── **weight** (65,536 params) (32, 2048)
        │       │   ├── **to_k**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   ├── **to_out**
        │       │   │   └── **0**
        │       │   ├── **to_q**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   └── **to_v**
        │       │       ├── **bias** (2,048 params) (2048,)
        │       │       ├── **comfy_quant** (63 params) (63,)
        │       │       ├── **weight** (4,194,304 params) (2048, 2048)
        │       │       └── **weight_scale** (1 params) ()
        │       ├── **audio_attn2**
        │       │   ├── **k_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **q_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **to_gate_logits**
        │       │   │   ├── **bias** (32 params) (32,)
        │       │   │   └── **weight** (65,536 params) (32, 2048)
        │       │   ├── **to_k**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   ├── **to_out**
        │       │   │   └── **0**
        │       │   ├── **to_q**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   └── **to_v**
        │       │       ├── **bias** (2,048 params) (2048,)
        │       │       ├── **comfy_quant** (63 params) (63,)
        │       │       ├── **weight** (4,194,304 params) (2048, 2048)
        │       │       └── **weight_scale** (1 params) ()
        │       ├── **audio_ff**
        │       │   └── **net**
        │       │       ├── **0**
        │       │       └── **2**
        │       ├── **audio_prompt_scale_shift_table** (4,096 params) (2, 2048)
        │       ├── **audio_scale_shift_table** (18,432 params) (9, 2048)
        │       ├── **audio_to_video_attn**
        │       │   ├── **k_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **q_norm**
        │       │   │   └── **weight** (2,048 params) (2048,)
        │       │   ├── **to_gate_logits**
        │       │   │   ├── **bias** (32 params) (32,)
        │       │   │   └── **weight** (131,072 params) (32, 4096)
        │       │   ├── **to_k**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (4,194,304 params) (2048, 2048)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   ├── **to_out**
        │       │   │   └── **0**
        │       │   ├── **to_q**
        │       │   │   ├── **bias** (2,048 params) (2048,)
        │       │   │   ├── **comfy_quant** (63 params) (63,)
        │       │   │   ├── **weight** (8,388,608 params) (2048, 4096)
        │       │   │   └── **weight_scale** (1 params) ()
        │       │   └── **to_v**
        │       │       ├── **bias** (2,048 params) (2048,)
        │       │       ├── **comfy_quant** (63 params) (63,)
        │       │       ├── **weight** (4,194,304 params) (2048, 2048)
        │       │       └── **weight_scale** (1 params) ()
        │       ├── **ff**
        │       │   └── **net**
        │       │       ├── **0**
        │       │       └── **2**
        │       ├── **prompt_scale_shift_table** (8,192 params) (2, 4096)
        │       ├── **scale_shift_table** (36,864 params) (9, 4096)
        │       ├── **scale_shift_table_a2v_ca_audio** (10,240 params) (5, 2048)
        │       ├── **scale_shift_table_a2v_ca_video** (20,480 params) (5, 4096)
        │       └── **video_to_audio_attn**
        │           ├── **k_norm**
        │           │   └── **weight** (2,048 params) (2048,)
        │           ├── **q_norm**
        │           │   └── **weight** (2,048 params) (2048,)
        │           ├── **to_gate_logits**
        │           │   ├── **bias** (32 params) (32,)
        │           │   └── **weight** (65,536 params) (32, 2048)
        │           ├── **to_k**
        │           │   ├── **bias** (2,048 params) (2048,)
        │           │   ├── **comfy_quant** (63 params) (63,)
        │           │   ├── **weight** (8,388,608 params) (2048, 4096)
        │           │   └── **weight_scale** (1 params) ()
        │           ├── **to_out**
        │           │   └── **0**
        │           ├── **to_q**
        │           │   ├── **bias** (2,048 params) (2048,)
        │           │   ├── **comfy_quant** (63 params) (63,)
        │           │   ├── **weight** (4,194,304 params) (2048, 2048)
        │           │   └── **weight_scale** (1 params) ()
        │           └── **to_v**
        │               ├── **bias** (2,048 params) (2048,)
        │               ├── **comfy_quant** (63 params) (63,)
        │               ├── **weight** (8,388,608 params) (2048, 4096)
        │               └── **weight_scale** (1 params) ()
        └── **video_embeddings_connector**
            ├── **learnable_registers** (524,288 params) (128, 4096)
            └── **transformer_1d_blocks**
                ├── **0**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **1**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **2**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **3**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **4**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **5**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                ├── **6**
                │   ├── **attn1**
                │   │   ├── **k_norm**
                │   │   ├── **q_norm**
                │   │   ├── **to_gate_logits**
                │   │   ├── **to_k**
                │   │   ├── **to_out**
                │   │   ├── **to_q**
                │   │   └── **to_v**
                │   └── **ff**
                │       └── **net**
                └── **7**
                    ├── **attn1**
                    │   ├── **k_norm**
                    │   ├── **q_norm**
                    │   ├── **to_gate_logits**
                    │   ├── **to_k**
                    │   ├── **to_out**
                    │   ├── **to_q**
                    │   └── **to_v**
                    └── **ff**
                        └── **net**

---

## Full Tensor List (First 800)
- `model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.adaln_single.linear.bias`
- `model.diffusion_model.adaln_single.linear.weight`
- `model.diffusion_model.audio_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.audio_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.audio_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.audio_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.audio_adaln_single.linear.bias`
- `model.diffusion_model.audio_adaln_single.linear.weight`
- `model.diffusion_model.audio_embeddings_connector.learnable_registers`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.0.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.1.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.2.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.3.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.4.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.5.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.6.ff.net.2.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.k_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.q_norm.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_gate_logits.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_gate_logits.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_k.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_k.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_out.0.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_out.0.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_q.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_q.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_v.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.attn1.to_v.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.ff.net.0.proj.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.ff.net.0.proj.weight`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.ff.net.2.bias`
- `model.diffusion_model.audio_embeddings_connector.transformer_1d_blocks.7.ff.net.2.weight`
- `model.diffusion_model.audio_patchify_proj.bias`
- `model.diffusion_model.audio_patchify_proj.weight`
- `model.diffusion_model.audio_proj_out.bias`
- `model.diffusion_model.audio_proj_out.weight`
- `model.diffusion_model.audio_prompt_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.audio_prompt_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.audio_prompt_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.audio_prompt_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.audio_prompt_adaln_single.linear.bias`
- `model.diffusion_model.audio_prompt_adaln_single.linear.weight`
- `model.diffusion_model.audio_scale_shift_table`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.linear.bias`
- `model.diffusion_model.av_ca_a2v_gate_adaln_single.linear.weight`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.linear.bias`
- `model.diffusion_model.av_ca_audio_scale_shift_adaln_single.linear.weight`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.linear.bias`
- `model.diffusion_model.av_ca_v2a_gate_adaln_single.linear.weight`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.linear.bias`
- `model.diffusion_model.av_ca_video_scale_shift_adaln_single.linear.weight`
- `model.diffusion_model.patchify_proj.bias`
- `model.diffusion_model.patchify_proj.weight`
- `model.diffusion_model.proj_out.bias`
- `model.diffusion_model.proj_out.weight`
- `model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_1.bias`
- `model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_1.weight`
- `model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_2.bias`
- `model.diffusion_model.prompt_adaln_single.emb.timestep_embedder.linear_2.weight`
- `model.diffusion_model.prompt_adaln_single.linear.bias`
- `model.diffusion_model.prompt_adaln_single.linear.weight`
- `model.diffusion_model.scale_shift_table`
- `model.diffusion_model.transformer_blocks.0.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.audio_attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.0.audio_ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.0.audio_ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.0.audio_ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.0.audio_ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.0.audio_prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.0.audio_scale_shift_table`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.audio_to_video_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.0.ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.0.ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.0.ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.0.ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.0.prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.0.scale_shift_table`
- `model.diffusion_model.transformer_blocks.0.scale_shift_table_a2v_ca_audio`
- `model.diffusion_model.transformer_blocks.0.scale_shift_table_a2v_ca_video`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.0.video_to_audio_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.audio_attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.audio_ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.1.audio_ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.1.audio_ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.1.audio_ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.1.audio_prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.1.audio_scale_shift_table`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.audio_to_video_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.1.ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.1.ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.1.ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.1.ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.1.prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.1.scale_shift_table`
- `model.diffusion_model.transformer_blocks.1.scale_shift_table_a2v_ca_audio`
- `model.diffusion_model.transformer_blocks.1.scale_shift_table_a2v_ca_video`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.1.video_to_audio_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.attn2.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.audio_attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.10.audio_ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.10.audio_scale_shift_table`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.audio_to_video_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.10.ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.10.ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.10.ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.10.ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.10.ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.10.ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.10.prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.10.scale_shift_table`
- `model.diffusion_model.transformer_blocks.10.scale_shift_table_a2v_ca_audio`
- `model.diffusion_model.transformer_blocks.10.scale_shift_table_a2v_ca_video`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.10.video_to_audio_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.attn2.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.audio_attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.11.audio_ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.11.audio_scale_shift_table`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.audio_to_video_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.11.ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.11.ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.11.ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.11.ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.11.ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.11.ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.11.prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.11.scale_shift_table`
- `model.diffusion_model.transformer_blocks.11.scale_shift_table_a2v_ca_audio`
- `model.diffusion_model.transformer_blocks.11.scale_shift_table_a2v_ca_video`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.11.video_to_audio_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.attn2.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.audio_attn2.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.12.audio_ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.12.audio_scale_shift_table`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.audio_to_video_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.12.ff.net.0.proj.bias`
- `model.diffusion_model.transformer_blocks.12.ff.net.0.proj.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.ff.net.0.proj.weight`
- `model.diffusion_model.transformer_blocks.12.ff.net.0.proj.weight_scale`
- `model.diffusion_model.transformer_blocks.12.ff.net.2.bias`
- `model.diffusion_model.transformer_blocks.12.ff.net.2.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.ff.net.2.weight`
- `model.diffusion_model.transformer_blocks.12.ff.net.2.weight_scale`
- `model.diffusion_model.transformer_blocks.12.prompt_scale_shift_table`
- `model.diffusion_model.transformer_blocks.12.scale_shift_table`
- `model.diffusion_model.transformer_blocks.12.scale_shift_table_a2v_ca_audio`
- `model.diffusion_model.transformer_blocks.12.scale_shift_table_a2v_ca_video`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.k_norm.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.q_norm.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_k.bias`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_k.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_q.bias`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_q.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_v.bias`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_v.weight`
- `model.diffusion_model.transformer_blocks.12.video_to_audio_attn.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.13.attn1.k_norm.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.q_norm.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_gate_logits.bias`
- `model.diffusion_model.transformer_blocks.13.attn1.to_gate_logits.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_k.bias`
- `model.diffusion_model.transformer_blocks.13.attn1.to_k.comfy_quant`
- `model.diffusion_model.transformer_blocks.13.attn1.to_k.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_k.weight_scale`
- `model.diffusion_model.transformer_blocks.13.attn1.to_out.0.bias`
- `model.diffusion_model.transformer_blocks.13.attn1.to_out.0.comfy_quant`
- `model.diffusion_model.transformer_blocks.13.attn1.to_out.0.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_out.0.weight_scale`
- `model.diffusion_model.transformer_blocks.13.attn1.to_q.bias`
- `model.diffusion_model.transformer_blocks.13.attn1.to_q.comfy_quant`
- `model.diffusion_model.transformer_blocks.13.attn1.to_q.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_q.weight_scale`
- `model.diffusion_model.transformer_blocks.13.attn1.to_v.bias`
- `model.diffusion_model.transformer_blocks.13.attn1.to_v.comfy_quant`
- `model.diffusion_model.transformer_blocks.13.attn1.to_v.weight`
- `model.diffusion_model.transformer_blocks.13.attn1.to_v.weight_scale`
- `model.diffusion_model.transformer_blocks.13.attn2.k_norm.weight`
... and 6020 more tensors