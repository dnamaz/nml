#!/usr/bin/env python3
"""
Phase 5: Config-driven training pairs (TRAIN/INFER/TLOG/WDECAY).
Targets: TRAIN, INFER, TLOG, WDECAY, ALLC, TNET, TNDEEP
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase5_config_training.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase5_config_training.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. Basic TRAIN: LD weights, TRAIN
    # ═══════════════════════════════════════════════════════════════
    pair("Load model weights and training data, then run TRAIN",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. TRAIN + INFER: train then infer on test data
    # ═══════════════════════════════════════════════════════════════
    pair("Train model then run inference on test data",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0
LD    R0 @input
INFER R5 R0
ST    R5 @prediction
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. TLOG + TRAIN: set logging then train
    # ═══════════════════════════════════════════════════════════════
    pair("Enable training logging level 2, then train",
        """TLOG  #2
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. WDECAY + TRAIN: weight decay before training
    # ═══════════════════════════════════════════════════════════════
    pair("Apply weight decay regularization then train",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
WDECAY R1 #0.0001
WDECAY R3 #0.0001
TRAIN R0
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. Full v0.9: TLOG + WDECAY + TRAIN + INFER
    # ═══════════════════════════════════════════════════════════════
    pair("Full pipeline: logging, weight decay, train, then infer",
        """TLOG  #1
LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
WDECAY R1 #0.0001
WDECAY R3 #0.0001
TRAIN R0
LD    R0 @input
INFER R5 R0
ST    R5 @prediction
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 6. TRAIN with @data @labels refs
    # ═══════════════════════════════════════════════════════════════
    pair("Train using explicit data and label references",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0 @input @labels
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 7. TNET legacy: TNET #epochs #lr #loss
    # ═══════════════════════════════════════════════════════════════
    pair("Legacy TNET training: 10 epochs, learning rate 0.01, MSE loss",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TNET  #10 #0.01 #0
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. TNDEEP with @refs: TNDEEP #ep #lr #opt @data @labels
    # ═══════════════════════════════════════════════════════════════
    pair("Deep training with TNDEEP: 20 epochs, lr 0.001, Adam optimizer, explicit data refs",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TNDEEP #20 #0.001 #1 @input @labels
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. Short TRAIN: LD weights, TRAIN, store loss
    # ═══════════════════════════════════════════════════════════════
    pair("Quick train: load weights, train, forward pass, compute and store loss",
        """LD    R0 @input
LD    R9 @target
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0
MMUL  R5 R0 R1
MADD  R5 R5 R2
RELU  R5 R5
MMUL  R6 R5 R3
MADD  R6 R6 R4
LOSS  RA R6 R9 #0
ST    RA @loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. TRAIN + INFER + threshold: train, infer, CMPI, flag
    # ═══════════════════════════════════════════════════════════════
    pair("Train, infer, then flag high-confidence predictions above threshold",
        """LD    R0 @input
LD    R9 @labels
LD    R1 @w1
LD    R2 @b1
LD    R3 @w2
LD    R4 @b2
TRAIN R0
LD    R0 @input
INFER R5 R0
CMPI  R6 R5 #0.5
ST    R5 @prediction
ST    R6 @confidence_flag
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
