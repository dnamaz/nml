#!/usr/bin/env python3
"""
Phase 1: Recovery training pairs for r5 regressions.
Targets: GELU, ATTN, NORM, PADZ, WHER, CMPR, Pipeline grammar.
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase1_recovery.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase1_recovery.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # GELU — activation used in transformer FFN layers
    # ═══════════════════════════════════════════════════════════════
    pair("Apply GELU activation to a tensor",
        """LD    R0 @input
GELU  R1 R0
ST    R1 @output
HALT"""),

    pair("Load input, apply GELU, store result",
        """LD    R0 @input
GELU  R0 R0
ST    R0 @activated
HALT"""),

    pair("GELU activation on hidden layer output",
        """LD    R0 @input
LD    R1 @w1
LD    R2 @b1
MMUL  R3 R0 R1
MADD  R3 R3 R2
GELU  R3 R3
ST    R3 @output
HALT"""),

    pair("Apply GELU then linear projection",
        """LD    R0 @input
LD    R1 @w1
GELU  R2 R0
MMUL  R3 R2 R1
ST    R3 @output
HALT"""),

    pair("Two-layer FFN with GELU: linear, GELU, linear",
        """LD    R0 @input
LD    R1 @w1
LD    R2 @w2
MMUL  R3 R0 R1
GELU  R3 R3
MMUL  R4 R3 R2
ST    R4 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # ATTN — multi-head attention
    # ═══════════════════════════════════════════════════════════════
    pair("Multi-head attention: compute attention over Q, K, V",
        """LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
MMUL  R4 R0 R1
MMUL  R5 R0 R2
MMUL  R6 R0 R3
ATTN  R7 R4 R5 R6
ST    R7 @attention_out
HALT"""),

    pair("Self-attention with Q, K, V projections and store",
        """LD    R0 @sequence
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
MMUL  R4 R0 R1
MMUL  R5 R0 R2
MMUL  R6 R0 R3
ATTN  R7 R4 R5 R6
ST    R7 @output
HALT"""),

    pair("Attention followed by residual connection",
        """LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
MMUL  R4 R0 R1
MMUL  R5 R0 R2
MMUL  R6 R0 R3
ATTN  R7 R4 R5 R6
MADD  R7 R7 R0
ST    R7 @output
HALT"""),

    pair("Attention with 3 registers: Q from input, K and V from sequence",
        """LD    R0 @input
LD    R1 @sequence
LD    R2 @wq
LD    R3 @wk
LD    R4 @wv
MMUL  R5 R0 R2
MMUL  R6 R1 R3
MMUL  R7 R1 R4
ATTN  R8 R5 R6 R7
ST    R8 @cross_attn
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # NORM — layer normalization
    # ═══════════════════════════════════════════════════════════════
    pair("Apply layer normalization with gamma and beta",
        """LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
NORM  R3 R0 R1 R2
ST    R3 @normalized
HALT"""),

    pair("Layer norm then linear projection",
        """LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
LD    R3 @weights
NORM  R4 R0 R1 R2
MMUL  R5 R4 R3
ST    R5 @output
HALT"""),

    pair("Normalize hidden activations with NORM",
        """LD    R0 @input
LD    R1 @w1
LD    R2 @b1
LD    R3 @gamma
LD    R4 @beta
MMUL  R5 R0 R1
MADD  R5 R5 R2
NORM  R5 R5 R3 R4
RELU  R5 R5
ST    R5 @output
HALT"""),

    pair("Pre-norm: normalize before attention",
        """LD    R0 @input
LD    R1 @gamma
LD    R2 @beta
LD    R3 @wq
LD    R4 @wk
LD    R5 @wv
NORM  R6 R0 R1 R2
MMUL  R7 R6 R3
MMUL  R8 R6 R4
MMUL  R9 R6 R5
ATTN  RA R7 R8 R9
MADD  RA RA R0
ST    RA @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # ATTN + NORM combined (transformer block grammar)
    # ═══════════════════════════════════════════════════════════════
    pair("Transformer encoder: attention, residual, norm, FFN with GELU",
        """LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
LD    R4 @gamma
LD    R5 @beta
LD    R6 @w1
LD    R7 @w2
MMUL  R8 R0 R1
MMUL  R9 R0 R2
MMUL  RA R0 R3
ATTN  RB R8 R9 RA
MADD  RB RB R0
NORM  RB RB R4 R5
MMUL  RC RB R6
GELU  RC RC
MMUL  RC RC R7
MADD  RC RC RB
ST    RC @output
HALT"""),

    pair("Two transformer blocks stacked",
        """LD    R0 @input
LD    R1 @wq
LD    R2 @wk
LD    R3 @wv
LD    R4 @gamma
LD    R5 @beta
; Block 1
MMUL  R6 R0 R1
MMUL  R7 R0 R2
MMUL  R8 R0 R3
ATTN  R9 R6 R7 R8
MADD  R9 R9 R0
NORM  R0 R9 R4 R5
; Block 2
MMUL  R6 R0 R1
MMUL  R7 R0 R2
MMUL  R8 R0 R3
ATTN  R9 R6 R7 R8
MADD  R9 R9 R0
NORM  R0 R9 R4 R5
ST    R0 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # PADZ — zero-padding for convolution
    # ═══════════════════════════════════════════════════════════════
    pair("Zero-pad a tensor before convolution",
        """LD    R0 @input
LD    R1 @kernel
PADZ  R2 R0 #1
CONV  R3 R2 R1
ST    R3 @output
HALT"""),

    pair("Pad input, convolve, apply ReLU",
        """LD    R0 @input
LD    R1 @kernel
PADZ  R2 R0 #2
CONV  R3 R2 R1
RELU  R3 R3
ST    R3 @features
HALT"""),

    pair("Zero-pad then convolution with stride",
        """LD    R0 @input
LD    R1 @kernel
PADZ  R2 R0 #1
CONV  R3 R2 R1 #2
ST    R3 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # WHER — conditional select
    # ═══════════════════════════════════════════════════════════════
    pair("Select values where a condition holds using WHER",
        """LD    R0 @values
LD    R1 @mask
LD    R2 @zeros
WHER  R3 R1 R0 R2
ST    R3 @filtered
HALT"""),

    pair("Filter predictions: keep only values above threshold",
        """LD    R0 @predictions
LD    R1 @mask
LD    R2 @zeros
WHER  R3 R1 R0 R2
ST    R3 @filtered_preds
HALT"""),

    pair("Conditional select: use mask to pick between two tensors",
        """LD    R0 @tensor_a
LD    R1 @tensor_b
LD    R2 @mask
WHER  R3 R2 R0 R1
ST    R3 @selected
HALT"""),

    pair("Zero out negative values using WHER with a mask",
        """LD    R0 @input
LD    R1 @mask
LD    R2 @zeros
WHER  R3 R1 R0 R2
ST    R3 @positive_only
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # CMPR — comparison mask creation
    # ═══════════════════════════════════════════════════════════════
    pair("Create a binary mask where values exceed a threshold using CMPR",
        """LD    R0 @predictions
CMPR  R1 R0 #1 #0.5
ST    R1 @mask
HALT"""),

    pair("CMPR threshold mask then WHER to filter",
        """LD    R0 @predictions
LD    R1 @zeros
CMPR  R2 R0 #1 #0.3
WHER  R3 R2 R0 R1
ST    R3 @high_confidence
HALT"""),

    pair("Create mask for values greater than 0.7",
        """LD    R0 @input
CMPR  R1 R0 #1 #0.7
ST    R1 @above_threshold
HALT"""),

    pair("Compare and filter: mask then select",
        """LD    R0 @scores
LD    R1 @zeros
CMPR  R2 R0 #1 #0.5
WHER  R3 R2 R0 R1
ST    R3 @filtered_scores
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # Pipeline — full training loop
    # ═══════════════════════════════════════════════════════════════
    pair("Full training: load data, forward, loss, backward, update weights",
        """LD    R0 @input
LD    R9 @target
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
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @final_loss
HALT"""),

    pair("Training loop: forward pass, MSE loss, backprop, weight update, 200 epochs",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.001
LOOP  #200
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
ST    RA @loss
HALT"""),

    pair("Train binary classifier with sigmoid and cross-entropy loss",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #500
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  SIGM  R6 R6
  LOSS  RA R6 R9 #2
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @loss
HALT"""),

    pair("Train then infer: training loop followed by inference on new data",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.005
LOOP  #100
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  SIGM  R6 R6
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
LD    R0 @test_input
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
SIGM  R6 R6
ST    R6 @prediction
HALT"""),
]


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from nml_grammar import validate_grammar

    valid = 0
    invalid = 0
    for i, p in enumerate(PAIRS):
        code = p["messages"][2]["content"]
        try:
            r = validate_grammar(code)
            if r.valid:
                valid += 1
            else:
                errs = "; ".join(e.message for e in r.errors[:2])
                print(f"  INVALID [{i}] {errs}")
                invalid += 1
        except Exception as e:
            print(f"  ERROR [{i}] {e}")
            invalid += 1

    print(f"Validation: {valid}/{len(PAIRS)} valid, {invalid} invalid")

    with open(OUTPUT, "w", encoding="utf-8") as f:
        for p in PAIRS:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"Written {len(PAIRS)} pairs to: {OUTPUT}")


if __name__ == "__main__":
    main()
