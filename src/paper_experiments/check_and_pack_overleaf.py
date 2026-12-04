"""Static LaTeX integrity checker and Overleaf zip packager."""

from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[2] / "paper" / "swarmcycles"

# Remove obsolete old figures and stale main.pdf so Overleaf recompiles cleanly
for old in [
    "main.pdf",
    "figures/fig2_roll_saturation.pdf",
    "figures/fig3_transport_peel.pdf",
    "figures/fig4_zipper_turn.pdf",
]:
    p = ROOT / old
    if p.exists():
        p.unlink()
        print("Removed stale:", old)

tex_files = [ROOT / "main.tex"] + sorted((ROOT / "sec").glob("*.tex"))
labels, refs, figs, cites = set(), set(), set(), set()
errors = []

for tf in tex_files:
    txt = tf.read_text(encoding="utf-8")
    clean = re.sub(r"\\[{}]", "", txt)
    clean = re.sub(r"(?<!\\)%.*", "", clean)
    if clean.count("{") != clean.count("}"):
        errors.append(f"Brace mismatch in {tf.name}: {{={clean.count('{')} }}={clean.count('}')}")
    in_tab = False
    for ln_no, line in enumerate(txt.splitlines(), 1):
        code = re.sub(r"(?<!\\)%.*", "", line)
        if r"\begin{tabular" in code or r"\begin{align" in code or r"\begin{bmatrix" in code:
            in_tab = True
        if r"\end{tabular" in code or r"\end{align" in code:
            in_tab = False
        if not in_tab and re.search(r"(?<!\\)&", code):
            # Ignore \ifx&#1& in main.tex macro definition
            if r"\ifx&#1&" not in code:
                errors.append(f"Unescaped & in {tf.name}:{ln_no}: {line.strip()}")
    labels.update(re.findall(r"\\label\{([^}]+)\}", clean))
    refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean))
    figs.update(re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean))
    for grp in re.findall(r"\\cite\{([^}]+)\}", clean):
        cites.update(c.strip() for c in grp.split(","))

for r in sorted(refs):
    if r not in labels:
        errors.append(f"Missing label for ref: {r}")
for f in sorted(figs):
    if not (ROOT / f).exists():
        errors.append(f"Missing figure: {f}")

bib = (ROOT / "references.bib").read_text(encoding="utf-8")
bib_keys = set(re.findall(r"@\w+\{([^,]+),", bib))
for c in sorted(cites):
    if c not in bib_keys:
        errors.append(f"Missing bib key: {c}")

if errors:
    print("ERRORS FOUND:")
    for e in errors:
        print("  -", e)
    raise SystemExit(1)

print("All LaTeX checks PASSED!")
print("  Figures:", sorted(figs))
print("  Labels:", len(labels), "Refs:", len(refs), "Cites:", len(cites))

out_zip = ROOT.parent / "swarmcycles_v2.zip"
with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(ROOT.rglob("*")):
        if p.is_file() and ".git" not in p.parts:
            zf.write(p, p.relative_to(ROOT).as_posix())
print(f"Packaged Overleaf zip: {out_zip} ({out_zip.stat().st_size / 1024:.1f} KB)")
