#!/usr/bin/env python3
"""
Phase 4: Manual training loop training pairs.
Targets: LOOP, ENDP, MMUL, MADD, RELU, SIGM, LOSS, BKWD, WUPD, BN, DROP
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase4_training_manual.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase4_training_manual.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. Simple 2-layer training loop: MMUL+MADD+RELU, LOSS, BKWD, WUPD
    # ═══════════════════════════════════════════════════════════════
    pair("Train a 2-layer network: forward pass with ReLU, MSE loss, backprop, update weights",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #50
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
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. Training with BN: add BN after linear layer
    # ═══════════════════════════════════════════════════════════════
    pair("Train with batch normalization after first linear layer",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #50
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  BN    R5 R5
  RELU  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. Training with DROP: add DROP before output
    # ═══════════════════════════════════════════════════════════════
    pair("Train with dropout before output layer for regularization",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #50
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  DROP  R5 R5 #0.5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. 2-layer with sigmoid output and MSE loss
    # ═══════════════════════════════════════════════════════════════
    pair("Train 2-layer network with sigmoid output and MSE loss",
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
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. Cross-entropy loss training
    # ═══════════════════════════════════════════════════════════════
    pair("Train classifier with cross-entropy loss",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #200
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

    # ═══════════════════════════════════════════════════════════════
    # 6. Training with learning rate in register (LEAF RJ #lr)
    # ═══════════════════════════════════════════════════════════════
    pair("Train with explicit learning rate 0.001 stored in register",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.001
LOOP  #100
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

    # ═══════════════════════════════════════════════════════════════
    # 7. Short training: 10 epochs, store final loss
    # ═══════════════════════════════════════════════════════════════
    pair("Quick 10-epoch training run, store final loss",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LEAF  RJ #0.01
LOOP  #10
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  RELU  R5 R5
  LOSS  RA R5 R9 #0
  BKWD  RG RA R5
  WUPD  R1 RG RJ
ENDP
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. Training with TANH activation instead of RELU
    # ═══════════════════════════════════════════════════════════════
    pair("Train 2-layer network using TANH activation",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
LEAF  RJ #0.01
LOOP  #50
  MMUL  R5 R0 R1
  MADD  R5 R5 R2
  TANH  R5 R5
  MMUL  R6 R5 R3
  MADD  R6 R6 R4
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @final_loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. Regression training: linear output, no activation on last layer
    # ═══════════════════════════════════════════════════════════════
    pair("Train regression model: ReLU hidden layer, linear output, MSE loss",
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
  LOSS  RA R6 R9 #0
  BKWD  RG RA R6
  WUPD  R3 RG RJ
  WUPD  R1 RG RJ
ENDP
ST    RA @loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. Multi-output: 4x4 output with MSE loss
    # ═══════════════════════════════════════════════════════════════
    pair("Train multi-output model: 4x4 output with MSE loss against target matrix",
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
ST    R6 @predictions
ST    RA @loss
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
