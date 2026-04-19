#!/usr/bin/env python3
"""
Generate high-quality training pairs from pipeline prompts.
Each pair is a real user prompt → correct NML code, manually crafted
to match what the model should produce for pipeline UI requests.

Output: domain/output/training/nml_pipeline_pairs.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_pipeline_pairs.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

# ═══════════════════════════════════════════════════════════════
# Training Pipelines
# ═══════════════════════════════════════════════════════════════

PAIRS = [
    # --- Training Pipelines ---
    pair(
        "Train a 2-layer neural network: forward pass with ReLU, compute cross-entropy loss, backpropagate, update weights",
        """; 2-layer MLP training loop with backprop
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #100
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  SIGM  R6 R6
  LOSS  RA R6 R9 #2
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  BKWD  RH RG R5
  WUPD  R1 RH RJ
ENDP
ST    RA @final_loss
HALT"""),

    pair(
        "Train a CNN: convolution, pooling, ReLU activation, loss, backward pass through all layers, weight update",
        """; CNN training: conv -> pool -> relu -> loss -> backward -> update
LD    R0 @images
LD    R9 @labels
LD    R1 @kernel
LEAF  RJ #0.001
LOOP  #50
  CONV  R3 R0 R1
  POOL  R4 R3 #2 #2
  RELU  R4 R4
  LOSS  RA R4 R9 #0
  BKWD  RG RA R4
  CONVBK R7 R8 RG R0 R1
  WUPD  R1 R8 RJ
ENDP
ST    RA @loss
HALT"""),

    pair(
        "Config-driven training loop with weight decay and logging every 10 epochs",
        """; Config-driven TRAIN with weight decay and logging
LD    RV @architecture
LD    RU @train_config
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TLOG  #10
WDECAY R1 #0.001
WDECAY R3 #0.001
TRAIN RU
ST    R8 @loss
HALT"""),

    pair(
        "Train a transformer block: multi-head attention, layer norm, forward pass, backward pass",
        """; Transformer block training
LD    R0 @sequence
LD    R9 @target
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
LD    R4 @gamma
LD    R5 @beta
LEAF  RJ #0.0001
LOOP  #200
  MMUL  R6 R0 R1
  MMUL  R7 R0 R2
  MMUL  R8 R0 R3
  ATTN  RA R6 R7 R8
  MADD  RA RA R0
  NORM  RA RA R4 R5
  LOSS  RG RA R9 #0
  ATTNBK RH RG R6 R7 R8
  WUPD  R1 RH RJ
  WUPD  R2 RH RJ
  WUPD  R3 RH RJ
ENDP
ST    RG @loss
HALT"""),

    pair(
        "Train a network using TRAIN with 500 epochs, learning rate 0.001, and Adam optimizer. Use INFER for predictions.",
        """; TRAIN with Adam + INFER
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @training_data
LD    R9 @labels
TRAIN RU
LD    R0 @test_input
INFER R8 R0
ST    R8 @predictions
HALT"""),

    pair(
        "Train a 3-layer MLP with batch normalization after each hidden layer and dropout rate 0.2",
        """; 3-layer MLP with BN + dropout
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R5 @w3
LD    R6 @b3
LD    R7 @gamma1
LD    R8 @gamma2
LEAF  RJ #0.001
LOOP  #200
  MMUL  RA R0 R1
  MADD  RA RA R2
  BN    RA RA R7
  RELU  RA RA
  DROP  RA RA #0.2
  MMUL  RB RA R3
  MADD  RB RB R4
  BN    RB RB R8
  RELU  RB RB
  DROP  RB RB #0.2
  MMUL  RC RB R5
  MADD  RC RC R6
  SIGM  RC RC
  LOSS  RG RC R9 #0
  BKWD  RH RG RC
  WUPD  R5 RH RJ
  BKWD  RI RH RB
  WUPD  R3 RI RJ
  BKWD  RK RI RA
  WUPD  R1 RK RJ
ENDP
ST    RG @loss
HALT"""),

    pair(
        "Train with BN and DROP: forward pass, batch normalize hidden activations, apply dropout, compute loss, backprop",
        """; BN + DROP training
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R5 @gamma
LD    R6 @beta
LEAF  RJ #0.01
LOOP  #100
  MMUL  R7 R0 R1
  MADD  R7 R7 R2
  BN    R7 R7 R5 R6
  RELU  R7 R7
  DROP  R7 R7 #0.3
  MMUL  R8 R7 R3
  MADD  R8 R8 R4
  SIGM  R8 R8
  LOSS  RA R8 R9 #2
  BKWD  RG RA R8
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @loss
HALT"""),

    # --- Inference ---
    pair(
        "Run inference on input data through a trained model, apply softmax to get probabilities",
        """; Inference with softmax
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
SOFT  R6 R6
ST    R6 @probabilities
HALT"""),

    pair(
        "Forward pass only: embedding lookup, attention, layer norm, output projection",
        """; Transformer forward pass
LD    R0 @token_ids
LD    R1 @embed_table
LD    R2 @pos_encoding
LD    R3 @wq
LD    R4 @wk
LD    R5 @wv
LD    R6 @gamma
LD    R7 @beta
EMBD  R0 R1 R0
MADD  R0 R0 R2
MMUL  RA R0 R3
MMUL  RB R0 R4
MMUL  RC R0 R5
ATTN  RD RA RB RC
MADD  RD RD R0
NORM  RD RD R6 R7
ST    RD @output
HALT"""),

    pair(
        "Run INFER on input, apply softmax, return top prediction",
        """; INFER + softmax
LD    RV @architecture
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @input
INFER R8 R0
SOFT  R8 R8
ST    R8 @prediction
HALT"""),

    pair(
        "Normalize input, run inference, return predictions without updating weights",
        """; Normalize + inference (frozen weights)
LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
BN    R0 R0 R1 R2
LD    R3 @w1
LD    R4 @b1
LD    R5 @w2
LD    R6 @b2
MMUL  R7 R0 R3
MADD  R7 R7 R4
RELU  R7 R7
MMUL  R8 R7 R5
MADD  R8 R8 R6
ST    R8 @predictions
HALT"""),

    pair(
        "Inference with batch normalization: load input, BN normalize, linear layer, softmax (DROP rate 0.0 to disable)",
        """; BN inference (dropout disabled)
LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
LD    R3 @w1
LD    R4 @b1
BN    R0 R0 R1 R2
DROP  R0 R0 #0.0
MMUL  R5 R0 R3
MADD  R5 R5 R4
SOFT  R5 R5
ST    R5 @output
HALT"""),

    # --- Backward Passes ---
    pair(
        "Backpropagate through a softmax layer",
        """; Softmax backward
LD    R0 @logits
LD    R1 @upstream_grad
SOFTBK R2 R1 R0
ST    R2 @grad_logits
HALT"""),

    pair(
        "Backpropagate through a convolution layer, get input gradient and kernel gradient",
        """; Conv backward
LD    R0 @input
LD    R1 @kernel
LD    R2 @upstream_grad
CONVBK R3 R4 R2 R0 R1
ST    R3 @grad_input
ST    R4 @grad_kernel
HALT"""),

    pair(
        "Full backward pass through a 3-layer network: ReLU, sigmoid, softmax",
        """; 3-layer mixed backward: softmax -> sigmoid -> relu
LD    R0 @upstream_grad
LD    R1 @softmax_input
LD    R2 @sigmoid_input
LD    R3 @relu_input
SOFTBK R4 R0 R1
SIGMBK R5 R4 R2
RELUBK R6 R5 R3
ST    R6 @grad_input
HALT"""),

    pair(
        "Compute input and weight gradients for a linear layer using MMULBK",
        """; Linear layer backward with MMULBK
LD    R0 @upstream_grad
LD    R1 @input
LD    R2 @weights
MMULBK R3 R4 R0 R1 R2
ST    R3 @grad_input
ST    R4 @grad_weights
HALT"""),

    pair(
        "Attention backward pass: compute Q, K, V gradients",
        """; Attention backward
LD    R0 @upstream_grad
LD    R1 @queries
LD    R2 @keys
LD    R3 @values
ATTNBK R4 R0 R1 R2 R3
ST    R4 @grad_queries
HALT"""),

    # --- Vision ---
    pair(
        "CNN forward pass: zero-pad input, apply convolution, max pool, ReLU",
        """; Pad + conv + pool + ReLU
LD    R0 @image
LD    R1 @kernel
PADZ  R2 R0 #1
CONV  R3 R2 R1
POOL  R4 R3 #2 #2
RELU  R4 R4
ST    R4 @features
HALT"""),

    pair(
        "Image classification: convolution, pooling, flatten, linear layer, softmax",
        """; Image classification pipeline
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
SOFT  R6 R6
ST    R6 @class_probs
HALT"""),

    pair(
        "Apply convolution with stride, then upscale output back to original size",
        """; Conv + upscale
LD    R0 @image
LD    R1 @kernel
CONV  R2 R0 R1 #2
UPSC  R3 R2 #2
ST    R3 @upscaled
HALT"""),

    pair(
        "Grouped convolution forward pass with bias addition",
        """; Grouped convolution with bias
LD    R0 @input
LD    R1 @kernel
LD    R2 @bias
CONV  R3 R0 R1
MADD  R3 R3 R2
RELU  R3 R3
ST    R3 @output
HALT"""),

    pair(
        "4D NCHW vision pipeline: load batch of images, CONV with 4D kernel, POOL, BN, ReLU, flatten, classify",
        """; 4D NCHW pipeline
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @gamma
LD    R4 @beta
LD    R5 @w2
LD    R6 @b2
MMUL  R7 R0 R1
MADD  R7 R7 R2
BN    R7 R7 R3 R4
RELU  R7 R7
MMUL  R8 R7 R5
MADD  R8 R8 R6
SOFT  R8 R8
ST    R8 @predictions
HALT"""),

    # --- Transformers ---
    pair(
        "Transformer encoder block: multi-head attention, residual connection, layer norm, feed-forward",
        """; Transformer encoder block
LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
LD    R4 @gamma1
LD    R5 @beta1
LD    R6 @ff_w1
LD    R7 @ff_w2
LD    R8 @gamma2
LD    R9 @beta2
; Self-attention
MMUL  RA R0 R1
MMUL  RB R0 R2
MMUL  RC R0 R3
ATTN  RD RA RB RC
; Residual + layer norm
MADD  RD RD R0
NORM  RD RD R4 R5
; Feed-forward
MMUL  RE RD R6
GELU  RE RE
MMUL  RE RE R7
; Residual + layer norm
MADD  RE RE RD
NORM  RE RE R8 R9
ST    RE @output
HALT"""),

    pair(
        "Embedding lookup for token IDs, add positional encoding, apply attention",
        """; Embedding + positional + attention
LD    R0 @token_ids
LD    R1 @embed_table
LD    R2 @pos_embed
LD    R3 @wq
LD    R4 @wk
LD    R5 @wv
EMBD  R6 R1 R0
MADD  R6 R6 R2
MMUL  R7 R6 R3
MMUL  R8 R6 R4
MMUL  R9 R6 R5
ATTN  RA R7 R8 R9
ST    RA @attended
HALT"""),

    pair(
        "Self-attention forward pass with Q, K, V projections",
        """; Self-attention QKV
LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
MMUL  R4 R0 R1
MMUL  R5 R0 R2
MMUL  R6 R0 R3
ATTN  R7 R4 R5 R6
ST    R7 @attention_out
HALT"""),

    pair(
        "Layer norm followed by GELU activation and linear projection",
        """; LayerNorm + GELU + linear
LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
LD    R3 @weights
LD    R4 @bias
NORM  R5 R0 R1 R2
GELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
ST    R6 @output
HALT"""),

    # --- Arithmetic & Control ---
    pair(
        "Matrix multiply A and B, add bias, apply ReLU, store result",
        """; MatMul + bias + ReLU
LD    R0 @input
LD    R1 @weights
LD    R2 @bias
MMUL  R3 R0 R1
MADD  R3 R3 R2
RELU  R3 R3
ST    R3 @result
HALT"""),

    pair(
        "Loop 100 times: accumulate gradients, update weights every 10 steps",
        """; Gradient accumulation loop
LD    R0 @input
LD    R1 @weights
LD    R9 @target
LEAF  RJ #0.01
LEAF  RD #100
LOOP  RD
  MMUL  R2 R0 R1
  LOSS  R3 R2 R9 #0
  BKWD  R4 R3 R2
  TACC  R5 R5 R4
  WUPD  R1 R5 RJ
ENDP
ST    R1 @updated_weights
HALT"""),

    pair(
        "Compare loss to threshold, jump to early stopping if converged",
        """; Early stopping check
LD    R0 @loss
CMPI  RE R0 #0.01
JMPT  #2
JUMP  #1
ST    R0 @converged_loss
HALT"""),

    pair(
        "Compute dot product, scale by learning rate, subtract from weights",
        """; Manual SGD step: w = w - lr * grad
LD    R0 @gradients
LD    R1 @weights
SDOT  R2 R0 R0
SCLR  R3 R2 #0.01
MSUB  R1 R1 R0
ST    R1 @updated_weights
HALT"""),

    pair(
        "Add two vectors element-wise using MADD, store the result",
        """; Vector addition
LD    R0 @vec_a
LD    R1 @vec_b
MADD  R2 R0 R1
ST    R2 @result
HALT"""),

    pair(
        "Scalar add a bias to every element using SADD, then scalar subtract a mean using SSUB",
        """; SADD bias + SSUB mean centering
LD    R0 @sensor_data
SADD  R1 R0 #2.5
SSUB  R2 R1 #0.75
ST    R2 @centered
HALT"""),

    # --- Reduction & Signal ---
    pair(
        "Reduce a tensor: sum all elements with RDUC mode 0, compute mean with mode 1",
        """; Sum + mean reduction
LD    R0 @data
RDUC  R1 R0 #0 #0
RDUC  R2 R0 #0 #1
ST    R1 @sum
ST    R2 @mean
HALT"""),

    pair(
        "Clamp activations between -1 and 1 using CLMP",
        """; Clamp activations
LD    R0 @activations
CLMP  R1 R0 #-1.0 #1.0
ST    R1 @clamped
HALT"""),

    pair(
        "Conditional select: use WHER to pick values above threshold",
        """; Conditional select
LD    R0 @values
LD    R1 @mask
LD    R2 @zeros
WHER  R3 R1 R0 R2
ST    R3 @filtered
HALT"""),

    pair(
        "Create a comparison mask with CMPR, then use WHER to zero out low-confidence predictions",
        """; CMPR mask + WHER filter
LD    R0 @predictions
LD    R1 @zeros
CMPR  R2 R0 #1 #0.5
WHER  R3 R2 R0 R1
ST    R3 @filtered_preds
HALT"""),

    pair(
        "Apply FFT to a signal, filter in frequency domain with FILT, then reconstruct",
        """; FFT + frequency filter
LD    R0 @signal
LD    R1 @twiddle
LD    R2 @filter_kernel
FFT   R3 R0 R1
FILT  R4 R3 R2
ST    R4 @filtered
HALT"""),

    # --- M2M & Fragments ---
    pair(
        "Create a reusable FRAG for a linear layer (MMUL + MADD + RELU), call it with LINK",
        """; Reusable linear layer fragment
LD    R0 @input
LD    R1 @weights
LD    R2 @bias
FRAG  linear_relu
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
ENDF
LINK  @linear_relu
ST    R5 @output
HALT"""),

    pair(
        "Sign a program with SIGN, verify with VRFY before execution",
        """; Sign + verify
SIGN  @self @key
VRFY  @self @key
LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
ST    R2 @output
HALT"""),

    pair(
        "Gather embeddings from a lookup table using GATH, scatter results back with SCAT",
        """; GATH + SCAT
LD    R0 @embed_table
LD    R1 @indices
GATH  R3 R0 R1
ST    R3 @gathered
HALT"""),

    pair(
        "Compute cosine distance between two vectors using PROJ and DIST",
        """; Cosine distance
LD    R0 @vec_a
LD    R1 @vec_b
SDOT  R2 R0 R1
DIST  R3 R0 R1
ST    R2 @dot_product
ST    R3 @distance
HALT"""),

    pair(
        "Add META annotations for model name, version, and author",
        """; META annotations
META  @name "fraud_detector"
META  @version "1.0"
META  @author "nml_team"
LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
ST    R2 @output
HALT"""),

    # --- v0.9 Opcodes ---
    pair(
        "Set training log interval to every 10 epochs, then run config-driven training",
        """; TLOG + TRAIN
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @input
LD    R9 @labels
TLOG  #10
TRAIN RU
ST    R8 @loss
HALT"""),

    pair(
        "Apply weight decay to all weight matrices before each training step",
        """; Weight decay on all weight registers
LD    R1 @w1
LD    R3 @w2
LD    R5 @w3
WDECAY R1 #0.001
WDECAY R3 #0.001
WDECAY R5 #0.001
ST    R1 @w1_decayed
ST    R3 @w2_decayed
ST    R5 @w3_decayed
HALT"""),

    pair(
        "Run model inference on test input without updating weights, return softmax probabilities",
        """; Frozen inference with softmax
LD    RV @architecture
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @test_input
INFER R8 R0
SOFT  R8 R8
ST    R8 @probabilities
HALT"""),

    pair(
        "Full v0.9 training pipeline: TRAIN opcode with config tensor, TLOG, WDECAY, INFER",
        """; Full v0.9 pipeline: train + regularize + infer
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @training_data
LD    R9 @labels
TLOG  #10
WDECAY R1 #0.0005
WDECAY R3 #0.0005
TRAIN RU
LD    R0 @test_data
INFER R8 R0
ST    R8 @predictions
HALT"""),

    # --- v0.10 Opcodes ---
    pair(
        "Apply batch normalization (BN) to hidden layer activations with learned gamma and beta",
        """; Batch normalization
LD    R0 @activations
LD    R1 @gamma
LD    R2 @beta
BN    R3 R0 R1 R2
ST    R3 @normalized
HALT"""),

    pair(
        "Add dropout (DROP) with rate 0.3 after each hidden layer during training",
        """; Dropout after hidden layers
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
DROP  R5 R5 #0.3
MMUL  R6 R5 R3
MADD  R6 R6 R4
RELU  R6 R6
DROP  R6 R6 #0.3
SIGM  R6 R6
ST    R6 @output
HALT"""),

    pair(
        "Training pipeline with BN + DROP: forward pass, BN after MMUL+MADD, DROP before output, loss, backprop",
        """; BN + DROP training pipeline
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R5 @gamma
LD    R6 @beta
LEAF  RJ #0.001
LOOP  #100
  MMUL  R7 R0 R1
  MADD  R7 R7 R2
  BN    R7 R7 R5 R6
  RELU  R7 R7
  DROP  R7 R7 #0.3
  MMUL  R8 R7 R3
  MADD  R8 R8 R4
  SIGM  R8 R8
  LOSS  RA R8 R9 #2
  BKWD  RG RA R8
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @loss
HALT"""),

    pair(
        "Inference with BN but dropout disabled: BN R5 R5 R6 R7, DROP R5 R5 #0.0",
        """; BN inference (dropout off)
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @gamma
LD    R4 @beta
MMUL  R5 R0 R1
MADD  R5 R5 R2
BN    R5 R5 R3 R4
DROP  R5 R5 #0.0
RELU  R5 R5
ST    R5 @output
HALT"""),

    pair(
        "Train a 4-layer MLP using TRAIN with RV architecture descriptor and Adam optimizer, then run INFER",
        """; 4-layer TRAIN + INFER
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @training_data
LD    R9 @labels
TRAIN RU
LD    R0 @test_input
INFER R8 R0
ST    R8 @predictions
HALT"""),

    # --- General Purpose ---
    pair(
        "Convert integer tensor to float with ITOF, perform computation, convert back with FTOI",
        """; ITOF + compute + FTOI
LD    R0 @int_weights
ITOF  R1 R0
SCLR  R2 R1 #2.5
FTOI  R3 R2
ST    R3 @int_output
HALT"""),

    pair(
        "Compute modulo with MOD for cyclic indexing",
        """; MOD cyclic indexing
LD    R0 @indices
LD    R1 @buffer_size
MOD   R2 R0 R1
ST    R2 @cyclic_indices
HALT"""),

    pair(
        "Bitwise NOT with BNOT for mask inversion",
        """; BNOT mask inversion
LD    R0 @padding_mask
BNOT  R1 R0
ST    R1 @attention_mask
HALT"""),

    pair(
        "System call with SYS to print intermediate values during debugging",
        """; SYS debug print
LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
SYS   R2 #0
RELU  R3 R2
SYS   R3 #0
ST    R3 @output
HALT"""),

    # --- Real-world: fraud detection with TRAIN ---
    pair(
        "Train a fraud detection model on 1000 transactions with 6 features, then score a new transaction",
        """; Fraud detection: TRAIN + INFER + threshold
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @transactions
LD    R9 @fraud_labels
TRAIN RU
LD    R0 @new_transaction
INFER R8 R0
SIGM  R8 R8
ST    R8 @fraud_score
CMPI  RE R8 #0.5
JMPF  #2
LEAF  RB #1.0
JUMP  #1
LEAF  RB #0.0
ST    RB @fraud_flag
HALT"""),

    # --- Real-world: house price ---
    pair(
        "I have a dataset of 5,000 houses with square footage, number of bedrooms, age, and neighborhood. I need to predict the sale price.",
        """; House price regression
LD    R0 @house_features
LD    R9 @prices
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.001
LOOP  #500
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
LD    R0 @new_house
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
ST    R6 @predicted_price
HALT"""),

    # --- Real-world: customer churn ---
    pair(
        "I have 10,000 customer records with features like tenure, monthly charges, contract type, and payment method. I want to predict which customers will cancel their subscription next month.",
        """; Customer churn prediction
LD    RV @architecture
LD    RU @train_config
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @customer_data
LD    R9 @churn_labels
TLOG  #50
TRAIN RU
LD    R0 @current_customers
INFER R8 R0
SIGM  R8 R8
ST    R8 @churn_risk
HALT"""),

    # --- Scoring + threshold ---
    pair(
        "I have historical audit outcomes for 2,000 payroll filings. I want to score new filings on their audit risk.",
        """; Audit risk scoring
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LD    R0 @filing_data
LD    R9 @audit_flags
TNET  #500 #0.01 #0
LD    R0 @new_filing
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
SIGM  RA R6
ST    RA @risk_score
CMPI  RE RA #0.3
JMPF  #2
LEAF  RB #1.0
JUMP  #1
LEAF  RB #0.0
ST    RB @high_risk_flag
HALT"""),
]


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    # Validate each pair
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from nml_grammar import validate_grammar

    valid = 0
    invalid = 0
    for i, p in enumerate(PAIRS):
        code = p["messages"][2]["content"]
        prompt = p["messages"][1]["content"][:60]
        try:
            r = validate_grammar(code)
            if r.valid:
                valid += 1
            else:
                errs = "; ".join(e.message for e in r.errors[:2])
                print(f"  INVALID [{i}] {prompt}... -> {errs}")
                invalid += 1
        except Exception as e:
            print(f"  ERROR [{i}] {prompt}... -> {e}")
            invalid += 1

    print(f"\nValidation: {valid}/{len(PAIRS)} valid, {invalid} invalid")

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for p in PAIRS:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Written {len(PAIRS)} pairs to: {OUTPUT}")


if __name__ == "__main__":
    main()
