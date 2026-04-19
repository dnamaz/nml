#!/usr/bin/env python3
"""
Audit: test every opcode with operand counts 0..6 against the actual NML runtime.
Determines the TRUE min/max operand counts the runtime accepts.
Compares against nml_grammar.py's _OPERAND_COUNTS table.
"""

import subprocess
import sys
import os
from pathlib import Path

ROOT = Path(__file__).parent.parent
RUNTIME = str(ROOT / "nml.exe") if os.name == "nt" else str(ROOT / "nml")
if not Path(RUNTIME).exists():
    RUNTIME = os.environ.get("NML_RUNTIME", "nml")

sys.path.insert(0, str(ROOT / "transpilers"))
from nml_grammar import _OPERAND_COUNTS

# Dummy operands for testing — registers, immediates, addresses
REGS = ["R0", "R1", "R2", "R3", "R4"]
IMMS = ["#1.0", "#2.0", "#0.5", "#3.0", "#4.0"]
ADDRS = ["@a", "@b", "@c"]

# Opcodes that need special operand patterns
# Most opcodes take registers, but some need @addr or #imm in specific slots
SPECIAL_PATTERNS = {
    "LD":     lambda n: ["R0", "@a", "#1.0", "R1", "R2", "R3"][:n],
    "ST":     lambda n: ["R0", "@a", "#1.0", "R1", "R2", "R3"][:n],
    "LEAF":   lambda n: ["R0", "#1.0", "R1", "R2", "R3", "R4"][:n],
    "ALLC":   lambda n: ["R0", "#[2,3]", "R1", "R2", "R3", "R4"][:n],
    "JMPT":   lambda n: ["#1", "#2", "#3", "#4", "#5", "#6"][:n],
    "JMPF":   lambda n: ["#1", "#2", "#3", "#4", "#5", "#6"][:n],
    "JUMP":   lambda n: ["#1", "#2", "#3", "#4", "#5", "#6"][:n],
    "LOOP":   lambda n: ["R0", "#10", "R1", "R2", "R3", "R4"][:n],
    "CALL":   lambda n: ["#2", "#3", "#4", "#5", "#6", "#7"][:n],
    "TRAP":   lambda n: ["#1", "#2", "#3", "#4", "#5", "#6"][:n],
    "SCLR":   lambda n: ["R0", "R1", "#2.0", "R2", "R3", "R4"][:n],
    "SADD":   lambda n: ["R0", "R1", "#2.0", "R2", "R3", "R4"][:n],
    "SSUB":   lambda n: ["R0", "R1", "#2.0", "R2", "R3", "R4"][:n],
    "CMPI":   lambda n: ["R0", "R1", "#2.0", "R2", "R3", "R4"][:n],
    "TNET":   lambda n: ["R0", "#100", "#0.01", "R1", "R2", "R3"][:n],
    "TNDEEP": lambda n: ["R0", "#100", "#0.01", "#1", "R1", "R2"][:n],
    "TLOG":   lambda n: ["#10", "#20", "#30", "#40", "#50", "#60"][:n],
    "TRAIN":  lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "INFER":  lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "WDECAY": lambda n: ["R0", "#0.001", "R1", "R2", "R3", "R4"][:n],
    "WUPD":   lambda n: ["R0", "R1", "#0.01", "R2", "R3", "R4"][:n],
    "LOSS":   lambda n: ["R0", "R1", "R2", "#0", "R3", "R4"][:n],
    "BKWD":   lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "FRAG":   lambda n: ["linear", "test", "foo", "bar", "baz", "qux"][:n],
    "LINK":   lambda n: ["linear", "test", "foo", "bar", "baz", "qux"][:n],
    "RDUC":   lambda n: ["R0", "R1", "#0", "#1", "R2", "R3"][:n],
    "FFT":    lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "CLMP":   lambda n: ["R0", "R1", "#-1.0", "#1.0", "R2", "R3"][:n],
    "DROP":   lambda n: ["R0", "R1", "#0.3", "R2", "R3", "R4"][:n],
    "BN":     lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "CONV":   lambda n: ["R0", "R1", "R2", "#1", "#0", "R3"][:n],
    "POOL":   lambda n: ["R0", "R1", "#2", "#2", "R2", "R3"][:n],
    "UPSC":   lambda n: ["R0", "R1", "#2", "R2", "R3", "R4"][:n],
    "PADZ":   lambda n: ["R0", "R1", "#1", "R2", "R3", "R4"][:n],
    "EMBD":   lambda n: ["R0", "R1", "#10", "R2", "R3", "R4"][:n],
    "NORM":   lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "ATTN":   lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "RSHP":   lambda n: ["R0", "R1", "#[2,3]", "R2", "R3", "R4"][:n],
    "SPLT":   lambda n: ["R0", "R1", "R2", "#2", "R3", "R4"][:n],
    "MERG":   lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "WHER":   lambda n: ["R0", "R1", "R2", "#0.5", "R3", "R4"][:n],
    "CMPR":   lambda n: ["R0", "R1", "R2", "#0", "R3", "R4"][:n],
    "FILT":   lambda n: ["R0", "R1", "R2", "#0.5", "R3", "R4"][:n],
    "DIST":   lambda n: ["R0", "R1", "R2", "#0", "R3", "R4"][:n],
    "VOTE":   lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "CMPF":   lambda n: ["R0", "R1", "R2", "#0.5", "R3", "R4"][:n],
    "ATTNBK": lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "POOLBK": lambda n: ["R0", "R1", "R2", "#2", "#2", "R3"][:n],
    "MMULBK": lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "CONVBK": lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
    "SYS":    lambda n: ["R0", "R1", "R2", "R3", "R4", "R0"][:n],
}


def default_operands(n):
    return REGS[:n]


def get_operands(opcode, n):
    if opcode in SPECIAL_PATTERNS:
        return SPECIAL_PATTERNS[opcode](n)
    return default_operands(n)


def test_opcode(opcode, num_operands):
    """Test if the runtime accepts this opcode with this many operands."""
    operands = get_operands(opcode, num_operands)
    op_str = " ".join(operands)
    line = f"{opcode} {op_str}".strip() if num_operands > 0 else opcode

    # LOOP needs ENDP, FRAG needs ENDF
    if opcode == "LOOP":
        program = f"{line}\nENDP\nHALT"
    elif opcode == "FRAG":
        program = f"{line}\nHALT\nENDF"
    elif opcode == "ENDP":
        program = f"LOOP #1\n{line}\nHALT"
    elif opcode == "ENDF":
        program = f"FRAG test\nHALT\n{line}"
    elif opcode == "RET":
        program = f"JUMP #2\n{line}\nHALT"
    elif opcode == "HALT":
        program = line
    else:
        program = f"{line}\nHALT"

    import tempfile
    try:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".nml", delete=False, dir=tempfile.gettempdir()) as f:
            f.write(program)
            tmp_path = f.name
        result = subprocess.run(
            [RUNTIME, tmp_path],
            capture_output=True, text=True, timeout=5,
        )
        os.unlink(tmp_path)
        output = result.stdout + result.stderr
        assembled = "instructions assembled" in output or "HALTED" in output
        parse_error = ("unknown opcode" in output.lower() or
                       "parse error" in output.lower() or
                       "error" in output.lower() and "assembl" in output.lower())
        return assembled and not parse_error
    except Exception:
        try:
            os.unlink(tmp_path)
        except Exception:
            pass
        return False


def main():
    print(f"Runtime: {RUNTIME}")
    print(f"Testing {len(_OPERAND_COUNTS)} opcodes with 0-6 operands each...")
    print(f"{'='*80}")
    print()

    mismatches = []
    all_results = {}

    for opcode in sorted(_OPERAND_COUNTS.keys()):
        grammar_min, grammar_max = _OPERAND_COUNTS[opcode]
        accepted = []

        for n in range(7):
            ok = test_opcode(opcode, n)
            if ok:
                accepted.append(n)

        if accepted:
            runtime_min = min(accepted)
            runtime_max = max(accepted)
        else:
            runtime_min = -1
            runtime_max = -1

        all_results[opcode] = (runtime_min, runtime_max, accepted)

        match = (runtime_min == grammar_min and runtime_max >= grammar_max)
        # More lenient: runtime accepts MORE than grammar allows = grammar is too strict
        too_strict = runtime_min < grammar_min or runtime_max > grammar_max
        too_loose = runtime_min > grammar_min or runtime_max < grammar_max

        if too_strict or too_loose:
            status = "TOO STRICT" if too_strict else "TOO LOOSE"
            mismatches.append((opcode, grammar_min, grammar_max, runtime_min, runtime_max, accepted, status))
            print(f"  MISMATCH  {opcode:10s}  grammar=({grammar_min},{grammar_max})  runtime=({runtime_min},{runtime_max})  accepted={accepted}  [{status}]")
        else:
            print(f"  OK        {opcode:10s}  grammar=({grammar_min},{grammar_max})  runtime=({runtime_min},{runtime_max})")

    print(f"\n{'='*80}")
    print(f"SUMMARY: {len(mismatches)} mismatches out of {len(_OPERAND_COUNTS)} opcodes")
    print(f"{'='*80}")

    if mismatches:
        print(f"\n{'OPCODE':12s} {'GRAMMAR':12s} {'RUNTIME':12s} {'ACCEPTED':20s} {'STATUS'}")
        print("-" * 70)
        for opcode, gmin, gmax, rmin, rmax, accepted, status in mismatches:
            print(f"{opcode:12s} ({gmin},{gmax})      ({rmin},{rmax})      {str(accepted):20s} {status}")

        print(f"\nSuggested _OPERAND_COUNTS fixes:")
        print("_OPERAND_COUNTS.update({")
        for opcode, gmin, gmax, rmin, rmax, accepted, status in mismatches:
            if status == "TOO STRICT":
                print(f'    "{opcode}": ({rmin}, {rmax}),  # was ({gmin}, {gmax})')
        print("})")


if __name__ == "__main__":
    main()
