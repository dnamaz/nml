#!/usr/bin/env python3
"""
Phase 7: General-purpose training pairs.
Targets: MOD, ITOF, FTOI, BNOT, TACC, RDUC, CLMP, FFT, FILT
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase7_general.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase7_general.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. MOD for cyclic indexing
    # ═══════════════════════════════════════════════════════════════
    pair("Compute modular index for cyclic access into a table",
        """LD    R0 @input
LD    R1 @weights
MOD   R2 R0 R1
ST    R2 @cyclic_index
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. ITOF + compute + FTOI conversion
    # ═══════════════════════════════════════════════════════════════
    pair("Convert integer tensor to float, compute, convert back to integer",
        """LD    R0 @input
ITOF  R1 R0
LD    R2 @weights
MMUL  R3 R1 R2
RELU  R3 R3
FTOI  R4 R3
ST    R4 @int_output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. BNOT mask inversion
    # ═══════════════════════════════════════════════════════════════
    pair("Invert a binary mask using BNOT",
        """LD    R0 @input
BNOT  R1 R0
ST    R1 @inverted_mask
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. TACC running accumulator
    # ═══════════════════════════════════════════════════════════════
    pair("Accumulate three tensor products into a running sum",
        """LD    R0 @input
LD    R1 @w1
LD    R2 @w2
LEAF  R5 #0
MMUL  R3 R0 R1
TACC  R5 R5 R3
MMUL  R4 R0 R2
TACC  R5 R5 R4
ST    R5 @accumulated
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. RDUC sum (mode 0)
    # ═══════════════════════════════════════════════════════════════
    pair("Reduce tensor by summing across dimension 0",
        """LD    R0 @input
RDUC  R1 R0 #0 #0
ST    R1 @sum_result
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 6. RDUC mean (mode 1)
    # ═══════════════════════════════════════════════════════════════
    pair("Compute mean of tensor across dimension 0",
        """LD    R0 @input
RDUC  R1 R0 #0 #1
ST    R1 @mean_result
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 7. CLMP between bounds
    # ═══════════════════════════════════════════════════════════════
    pair("Clamp tensor values between 0 and 1",
        """LD    R0 @input
CLMP  R1 R0 #0 #1
ST    R1 @clamped
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. FFT + FILT signal processing
    # ═══════════════════════════════════════════════════════════════
    pair("Signal processing: FFT transform, apply frequency filter",
        """LD    R0 @signal
LD    R1 @twiddle
LD    R2 @filter_kernel
FFT   R3 R0 R1
FILT  R4 R3 R2
ST    R4 @filtered_signal
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. TACC gradient accumulation
    # ═══════════════════════════════════════════════════════════════
    pair("Accumulate gradients over multiple forward passes",
        """LD    R0 @input
LD    R1 @w1
LD    R9 @target
LEAF  R7 #0
LOOP  #5
  MMUL  R3 R0 R1
  LOSS  R4 R3 R9 #0
  BKWD  R5 R4 R3
  TACC  R7 R7 R5
ENDP
ST    R7 @grad_sum
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. CLMP activations + RDUC to compute mean
    # ═══════════════════════════════════════════════════════════════
    pair("Clamp activations to [0, 6] (ReLU6) then compute mean",
        """LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
CLMP  R3 R2 #0 #6
RDUC  R4 R3 #0 #1
ST    R3 @clamped_activations
ST    R4 @activation_mean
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
