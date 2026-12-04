# RSS 2027 Extended Abstract — SwarmCycle

- **Entry file**: `main.tex` (IEEEtran conference, strict 5 pages main text + 1 page references = 6 pages).
- **Current status**: System paper framing covering solo mobility, coupled locomotion, and cooperative payload transport/pushing across five formations ($N \le 4$). Includes full-CAD MuJoCo figures (`Fig. 1`–`Fig. 5`) and parameter/benchmark tables (`Table I`–`Table II`).

## Draft markers (set `\draftmarksfalse` in `main.tex` to print black)
| Macro | Color | Meaning |
| --- | --- | --- |
| `\tbd`, `\tbdx{...}` | red | simulation result / measurement still missing |
| `\draft{...}` | blue | value from the current CAD + dynamics model (`src/dynamics/dynamics_results.json`, commit `7cc0db2`); re-check after CAD changes |
| `\figplaceholder{w}{h}{text}` | grey box | figure still to be produced |

## Sections
- `sec/intro.tex` — motivation, `Fig. 1` morphology family overview, key insight, contributions.
- `sec/platform_model.tex` — two-motor module, asymmetric magnetic waist (rigid front female frustum, passive-hinged rear male frustum, lateral V-grooves, EPM compatibility), `Fig. 2` hardware/exploded CAD, `Table I` parameters.
- `sec/kinematics_theory.tex` — solo pitch/roll model, momentum bound, critical turning speed ($v^2$ camber scaling); docking constraint mobility (`campion1996structural`); $2\times 2$ cycle scrub vs. outer-link release tractor–trailer pure rolling + passive re-latch (`Proposition 1`, `rouchon1993flatness`, `altafini2001some`); $3{+}1$ T-formation sparse drive.
- `sec/evaluation.tex` — unified model-based controller, $1$\,kHz full-CAD MuJoCo setup, solo characteristics (`Fig. 3`), eight-command benchmark (`Table II`, incl. $3{+}1$ T non-spin envelope), $2\times 2$ topology switching (`Fig. 4`), unattached payload transport and pushing (`Fig. 5`).
- `sec/discussion_charter.tex` — Stage-2 hardware validation plan with refutation criteria for H1–H3, quantitative limitations, scaling beyond four modules.

Previous v1 draft is archived in `../swarmcycles_v1_archive/`.
