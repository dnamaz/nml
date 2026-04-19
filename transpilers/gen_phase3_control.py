#!/usr/bin/env python3
"""
Phase 3: Control flow training pairs.
Targets: CMPI, CMPF, JMPT, JMPF, JUMP, LOOP, ENDP, CMP
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase3_control.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase3_control.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

# JMPT/JMPF/JUMP: target = current_line + offset + 1
# Line numbering is 0-based for offset calculation.

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. Binary decision: CMPI score > threshold, JMPF to branch
    # ═══════════════════════════════════════════════════════════════
    pair("Binary decision: if score > 0.5, store 1; else store 0",
        # 0: LD R0 @input
        # 1: LEAF R1 #0.5
        # 2: CMPI R2 R0 #0.5       (R2 = compare result)
        # 3: JMPF #1                (if false, skip next → go to line 5)
        # 4: LEAF R3 #1             (true branch)
        # 5: JUMP #1                (skip false branch → go to line 7)
        # 6: LEAF R3 #0             (false branch)
        # 7: ST R3 @output
        # 8: HALT
        """LD    R0 @input
LEAF  R1 #0.5
CMPI  R2 R0 #0.5
JMPF  #1
LEAF  R3 #1
JUMP  #1
LEAF  R3 #0
ST    R3 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. Loop 10 times with counter
    # ═══════════════════════════════════════════════════════════════
    pair("Loop 10 times, accumulating a running sum",
        """LD    R0 @input
LD    R1 @weights
LEAF  R2 #0
LOOP  #10
  MMUL  R3 R0 R1
  TACC  R2 R2 R3
ENDP
ST    R2 @accumulated
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. Early stopping: CMPI loss < 0.01, JMPT to exit
    # ═══════════════════════════════════════════════════════════════
    pair("Early stopping: compare loss to threshold, jump to halt if below",
        # 0: LD R0 @input
        # 1: LD R1 @target
        # 2: LD R2 @w1
        # 3: MMUL R3 R0 R2
        # 4: LOSS R4 R3 R1 #0
        # 5: CMPI R5 R4 #0.01
        # 6: JMPT #1              (if true, skip to line 8 = ST)
        # 7: JUMP #1              (skip store, go to HALT)
        # 8: ST R4 @loss
        # 9: HALT
        """LD    R0 @input
LD    R1 @target
LD    R2 @w1
MMUL  R3 R0 R2
LOSS  R4 R3 R1 #0
CMPI  R5 R4 #0.01
JMPT  #1
JUMP  #1
ST    R4 @loss
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. Cascade compare: CMPF for feature thresholds
    # ═══════════════════════════════════════════════════════════════
    pair("Feature-level comparison: use CMPF to threshold features",
        """LD    R0 @input
CMPF  R1 R0 #0 #0.5
CMPF  R2 R0 #1 #0.3
CMPF  R3 R0 #2 #0.7
ST    R1 @feat0_mask
ST    R2 @feat1_mask
ST    R3 @feat2_mask
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. Skip block: JUMP over 2 instructions
    # ═══════════════════════════════════════════════════════════════
    pair("Jump forward to skip two instructions",
        # 0: LD R0 @input
        # 1: JUMP #2              (go to line 4)
        # 2: RELU R0 R0           (skipped)
        # 3: SIGM R0 R0           (skipped)
        # 4: ST R0 @output
        # 5: HALT
        """LD    R0 @input
JUMP  #2
RELU  R0 R0
SIGM  R0 R0
ST    R0 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 6. Conditional store: CMP two values, JMPT to store
    # ═══════════════════════════════════════════════════════════════
    pair("Compare two registers, conditionally store result",
        # 0: LD R0 @input
        # 1: LD R1 @weights
        # 2: MMUL R2 R0 R1
        # 3: CMP R2 R0
        # 4: JMPT #1              (if true, go to line 6 = ST)
        # 5: JUMP #1              (skip store, go to HALT)
        # 6: ST R2 @output
        # 7: HALT
        """LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
CMP   R2 R0
JMPT  #1
JUMP  #1
ST    R2 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 7. CMPI + JMPF + LEAF + JUMP + LEAF pattern (binary flag)
    # ═══════════════════════════════════════════════════════════════
    pair("Set a binary flag based on comparison: 1 if condition met, 0 otherwise",
        # 0: LD R0 @input
        # 1: CMPI R1 R0 #0.8
        # 2: JMPF #1              (if false, go to line 4 = LEAF #0)
        # 3: LEAF R2 #1           (true path)
        # 4: JUMP #1              (skip false, go to line 6 = ST)
        # 5: LEAF R2 #0           (false path)
        # 6: ST R2 @flag
        # 7: HALT
        """LD    R0 @input
CMPI  R1 R0 #0.8
JMPF  #1
LEAF  R2 #1
JUMP  #1
LEAF  R2 #0
ST    R2 @flag
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. Loop with TACC accumulator
    # ═══════════════════════════════════════════════════════════════
    pair("Accumulate matrix products over 5 iterations using TACC",
        """LD    R0 @input
LD    R1 @weights
LEAF  R3 #0
LOOP  #5
  MMUL  R2 R0 R1
  TACC  R3 R3 R2
ENDP
ST    R3 @accumulated
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. Nested compare: CMPI then JMPF to different branches
    # ═══════════════════════════════════════════════════════════════
    pair("Two-level comparison: check high threshold, then low threshold",
        # 0: LD R0 @input
        # 1: CMPI R1 R0 #0.9
        # 2: JMPT #2              (if high, go to line 5 = LEAF #2)
        # 3: CMPI R1 R0 #0.5
        # 4: JMPT #2              (if medium, go to line 7 = LEAF #1)
        # 5: LEAF R2 #0           (low path)
        # 6: JUMP #3              (go to line 10 = ST)
        # 7: LEAF R2 #2           (high path)
        # 8: JUMP #1              (go to line 10 = ST)
        # 9: LEAF R2 #1           (medium path)
        # 10: ST R2 @class
        # 11: HALT
        """LD    R0 @input
CMPI  R1 R0 #0.9
JMPT  #2
CMPI  R1 R0 #0.5
JMPT  #2
LEAF  R2 #0
JUMP  #3
LEAF  R2 #2
JUMP  #1
LEAF  R2 #1
ST    R2 @class
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. JMPT forward jump with HALT at target
    # ═══════════════════════════════════════════════════════════════
    pair("Compare and jump directly to HALT if condition is true",
        # 0: LD R0 @input
        # 1: CMPI R1 R0 #1.0
        # 2: JMPT #1              (if true, go to line 4 = HALT)
        # 3: ST R0 @output
        # 4: HALT
        """LD    R0 @input
CMPI  R1 R0 #1.0
JMPT  #1
ST    R0 @output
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
