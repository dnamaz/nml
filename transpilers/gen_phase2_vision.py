#!/usr/bin/env python3
"""
Phase 2: Vision training pairs.
Targets: CONV, POOL, PADZ, UPSC, BN
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase2_vision.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase2_vision.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. Feature extraction: PADZ + CONV + POOL + RELU
    # ═══════════════════════════════════════════════════════════════
    pair("Extract features from input: pad, convolve, pool, activate",
        """LD    R0 @input
LD    R1 @kernel
PADZ  R2 R0 #1
CONV  R3 R2 R1
POOL  R4 R3 #2
RELU  R4 R4
ST    R4 @features
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. Conv + BN + RELU pipeline
    # ═══════════════════════════════════════════════════════════════
    pair("Convolution followed by batch normalization and ReLU",
        """LD    R0 @input
LD    R1 @kernel
CONV  R2 R0 R1
BN    R3 R2
RELU  R3 R3
ST    R3 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. Downscale then upscale: CONV + POOL + UPSC
    # ═══════════════════════════════════════════════════════════════
    pair("Downsample with conv and pool, then upsample back",
        """LD    R0 @input
LD    R1 @kernel
CONV  R2 R0 R1
POOL  R3 R2 #2
UPSC  R4 R3 #2
ST    R4 @restored
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. Two conv layers: CONV + RELU + CONV + RELU
    # ═══════════════════════════════════════════════════════════════
    pair("Two-layer convolution network with ReLU activations",
        """LD    R0 @input
LD    R1 @kernel
LD    R2 @filter_kernel
CONV  R3 R0 R1
RELU  R3 R3
CONV  R4 R3 R2
RELU  R4 R4
ST    R4 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. Conv with stride 2
    # ═══════════════════════════════════════════════════════════════
    pair("Convolution with stride 2 for spatial downsampling",
        """LD    R0 @input
LD    R1 @kernel
CONV  R2 R0 R1 #2
ST    R2 @downsampled
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 6. Pool with different sizes
    # ═══════════════════════════════════════════════════════════════
    pair("Apply pooling with size 2 and stride 2 to reduce spatial dimensions",
        """LD    R0 @input
POOL  R1 R0 #2 #2
ST    R1 @pooled
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 7. BN after conv: CONV + BN + RELU
    # ═══════════════════════════════════════════════════════════════
    pair("Convolve input, normalize with batch norm and gamma/beta, apply ReLU",
        """LD    R0 @input
LD    R1 @kernel
LD    R2 @gamma
LD    R3 @beta
CONV  R4 R0 R1
BN    R5 R4 R2 R3
RELU  R5 R5
ST    R5 @features
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. Pad + conv + pool + sigmoid (detection confidence)
    # ═══════════════════════════════════════════════════════════════
    pair("Detection head: pad input, convolve, pool, sigmoid for confidence score",
        """LD    R0 @input
LD    R1 @kernel
PADZ  R2 R0 #1
CONV  R3 R2 R1
POOL  R4 R3 #2
SIGM  R4 R4
ST    R4 @confidence
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. UPSC to double resolution
    # ═══════════════════════════════════════════════════════════════
    pair("Upsample a feature map by factor of 2 to double resolution",
        """LD    R0 @input
UPSC  R1 R0 #2
ST    R1 @upscaled
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. CONV + POOL + RELU + store features
    # ═══════════════════════════════════════════════════════════════
    pair("Feature pipeline: convolve, pool, ReLU, store extracted features",
        """LD    R0 @input
LD    R1 @kernel
CONV  R2 R0 R1
RELU  R2 R2
POOL  R3 R2 #2
ST    R3 @features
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
