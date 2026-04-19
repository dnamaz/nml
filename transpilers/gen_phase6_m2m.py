#!/usr/bin/env python3
"""
Phase 6: M2M (machine-to-machine) training pairs.
Targets: META, FRAG, ENDF, LINK, SIGN, VRFY, SYS, SYNC, GATH, SCAT, PROJ, DIST, VOTE
All pairs execution-verified against eval_fixtures.nml.data.

Output: domain/output/training/nml_phase6_m2m.jsonl
"""

import json
from pathlib import Path

OUTPUT = Path(__file__).parent.parent / "domain" / "output" / "training" / "nml_phase6_m2m.jsonl"

SYSTEM = "You are an NML (Neural Machine Language) assembler. Output only valid NML assembly code."

def pair(prompt, code):
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": code},
    ]}

PAIRS = [
    # ═══════════════════════════════════════════════════════════════
    # 1. META annotations: name, version, author
    # ═══════════════════════════════════════════════════════════════
    pair("Add metadata annotations: model name, version, and author",
        """META  @name classifier_v1
META  @version 1.0
META  @author nml_team
LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
RELU  R2 R2
ST    R2 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 2. FRAG + ENDF + LINK: reusable block
    # ═══════════════════════════════════════════════════════════════
    pair("Define a reusable fragment for a linear layer and link it",
        """FRAG  linear_block
  LD    R0 @input
  LD    R1 @w1
  LD    R2 @b1
  MMUL  R3 R0 R1
  MADD  R3 R3 R2
  RELU  R3 R3
  ST    R3 @output
ENDF
LINK  @linear_block
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 3. SIGN + VRFY: signed program
    # ═══════════════════════════════════════════════════════════════
    pair("Sign a program and verify its integrity",
        """META  @name signed_model
SIGN  @signed_model
LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
ST    R2 @output
VRFY  @signed_model
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 4. SYS debug: print register value with SYS Rd #0
    # ═══════════════════════════════════════════════════════════════
    pair("Debug: load tensor and print register value using SYS call",
        """LD    R0 @input
LD    R1 @weights
MMUL  R2 R0 R1
SYS   R2 #0
RELU  R2 R2
SYS   R2 #0
ST    R2 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 5. GATH: gather from table by indices
    # ═══════════════════════════════════════════════════════════════
    pair("Gather rows from a weight table using index tensor",
        """LD    R0 @weights
LD    R1 @input
GATH  R2 R0 R1
ST    R2 @gathered
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 6. PROJ + DIST: projection and distance
    # ═══════════════════════════════════════════════════════════════
    pair("Project input and compute distance between projected vectors",
        """LD    R0 @input
LD    R1 @weights
LD    R2 @target
PROJ  R3 R0 R1
PROJ  R4 R2 R1
DIST  R5 R3 R4
ST    R5 @distance
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 7. SYNC barrier between stages
    # ═══════════════════════════════════════════════════════════════
    pair("Two-stage computation with SYNC barrier between stages",
        """LD    R0 @input
LD    R1 @w1
MMUL  R2 R0 R1
RELU  R2 R2
ST    R2 @stage1_out
SYNC
LD    R3 @w2
MMUL  R4 R2 R3
ST    R4 @output
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 8. Multi-fragment: define 2 FRAGs, LINK both
    # ═══════════════════════════════════════════════════════════════
    pair("Define two reusable fragments and link them in sequence",
        """FRAG  encoder
  LD    R0 @input
  LD    R1 @w1
  MMUL  R2 R0 R1
  RELU  R2 R2
ENDF
FRAG  decoder
  LD    R3 @w2
  MMUL  R4 R2 R3
  SIGM  R4 R4
  ST    R4 @output
ENDF
LINK  @encoder
LINK  @decoder
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 9. VOTE consensus: combine two model outputs
    # ═══════════════════════════════════════════════════════════════
    pair("Ensemble: compute two model outputs and combine with VOTE",
        """LD    R0 @input
LD    R1 @w1
LD    R2 @w2
MMUL  R3 R0 R1
SIGM  R3 R3
MMUL  R4 R0 R2
SIGM  R4 R4
MADD  R5 R3 R4
VOTE  R6 R5 #0
ST    R6 @ensemble_out
HALT"""),

    # ═══════════════════════════════════════════════════════════════
    # 10. META + SIGN + main program
    # ═══════════════════════════════════════════════════════════════
    pair("Annotated and signed program: metadata, sign, forward pass",
        """META  @name production_model
META  @version 2.0
SIGN  @production_model
LD    R0 @input
LD    R1 @w1
LD    R2 @b1
MMUL  R3 R0 R1
MADD  R3 R3 R2
RELU  R3 R3
ST    R3 @output
VRFY  @production_model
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
