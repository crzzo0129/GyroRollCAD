"""Add a clean 8-step native SolidWorks Exploded View to GyroRoll_R1B_MagneticFlat.SLDASM.

Disassembly order (keeps A03 Modular Monocoque Fork & Frame as fixed core):
  1. A07 齐平载荷顶机身与前门       -> +Z  +160 mm
  2. A06 电子舱与MOS驱动总成        -> +Z   +75 mm
  3. A01 滚动轮与轮轴               -> -Z  -125 mm
  4. A02 DD9015与滚动轮传动         -> -Y  -125 mm
  5. A08 前左右闭口磁吸对接总成     -> +X  +125 mm
  6. A04 双飞轮与防窜动轴系         -> +X  +165 mm
  7. A05 M6C12与飞轮传动            -> -X  -120 mm
  8. A09 后摆动磁头总成             -> -X  -215 mm
"""

from __future__ import annotations

import argparse
from pathlib import Path
import pythoncom
import win32com.client

ROOT = Path(__file__).resolve().parents[2]
MASTER_ASM = ROOT / "cad" / "SolidWorks_R1B_MagneticFlat" / "GyroRoll_R1B_MagneticFlat.SLDASM"
PREVIEW_DIR = ROOT / "mujoco" / "studio_renders"

EXPLODE_STEPS = [
    # (component_prefix, axis_idx [0=X,1=Y,2=Z], reverse_dir, dist_mm, label)
    ("A07_齐平载荷顶机身与前门",     2, False, 160.0, "01_顶机身与前门上提"),
    ("A06_电子舱与MOS驱动总成",      2, False,  75.0, "02_电子舱模块上提"),
    ("A01_滚动轮与轮轴",             2, True,  125.0, "03_滚动轮与轮轴下拆"),
    ("A02_DD9015与滚动轮传动",       1, True,  125.0, "04_滚轮驱动左移拆出"),
    ("A08_前左右闭口磁吸对接总成",   0, False, 125.0, "05_前左右磁吸总成前移"),
    ("A04_双飞轮与防窜动轴系",       0, False, 165.0, "06_双飞轮轴系前移拆出"),
    ("A05_M6C12与飞轮传动",          0, True,  120.0, "07_M6C12与传动后移拆出"),
    ("A09_后摆动磁头总成",           0, True,  215.0, "08_后摆动磁头后移脱开"),
]


def _clear_all_explode_steps(cfg) -> None:
    """Delete all explode steps from the active ExplView (including SW's auto-generated linear step)."""
    while True:
        n = int(cfg.GetNumberOfExplodeSteps)
        if n <= 0:
            break
        st = cfg.GetExplodeStep(n - 1)
        if st is None:
            st = cfg.GetExplodeStep(0)
        if st is None:
            break
        if not cfg.DeleteExplodeStep(st.Name):
            break


def add_exploded_view(asm_path: Path = MASTER_ASM, export_preview: bool = False) -> None:
    asm_path = asm_path.resolve()
    sw = win32com.client.Dispatch("SldWorks.Application")
    sw.Visible = export_preview
    sw.UserControl = False
    try:
        doc = sw.OpenDoc(str(asm_path), 2)
        if doc is None:
            raise RuntimeError(f"Failed to open assembly: {asm_path}")

        cfg = doc.GetActiveConfiguration
        if int(cfg.GetNumberOfExplodeSteps) == 0:
            # CreateExplodedView creates an ExplView with 1 auto-explode step; clear it immediately!
            if not bool(doc.CreateExplodedView):
                raise RuntimeError("CreateExplodedView returned False")
        _clear_all_explode_steps(cfg)
        assert int(cfg.GetNumberOfExplodeSteps) == 0, "Failed to clear existing explode steps"

        nothing = win32com.client.VARIANT(pythoncom.VT_DISPATCH, None)
        comps = {c.Name2.rsplit("-", 1)[0]: c for c in doc.GetComponents(True)}
        added = 0
        for prefix, axis_idx, rev, dist_mm, label in EXPLODE_STEPS:
            comp = comps.get(prefix)
            if comp is None:
                raise RuntimeError(f"Component '{prefix}' not found in {list(comps.keys())}")
            doc.ClearSelection2(True)
            sel_ok = doc.Extension.SelectByID2(
                f"{comp.Name2}@{asm_path.stem}", "COMPONENT", 0.0, 0.0, 0.0, False, 1, nothing, 0
            )
            if not sel_ok:
                raise RuntimeError(f"SelectByID2 failed for {comp.Name2}")
            err = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
            step = cfg.AddExplodeStep2(
                dist_mm * 1e-3,  # ExplodeDist (m)
                axis_idx,        # ExplodeDirIndex: 0=X, 1=Y, 2=Z
                rev,             # ReverseDir
                0.0,             # ExplodeAng
                0,               # RotAxisIndex
                False,           # ReverseAng
                False,           # RotateAboutOrigin
                False,           # AutoSpaceComponentsOnDrag
                err,
            )
            if step is None:
                raise RuntimeError(f"AddExplodeStep2 failed for {prefix} (err={err.value})")
            added += 1
            print(f"  [OK] {label}: {comp.Name2} ({'-' if rev else '+'}{'XYZ'[axis_idx]} {dist_mm:.0f} mm)", flush=True)

        # Collapse back to assembled state and save the clean 8-step .SLDASM FIRST!
        doc.ShowExploded2(False, False)
        doc.ForceRebuild3(False)
        rc = doc.Save2(True)
        if rc != 0:
            raise RuntimeError(f"Save2 failed (rc={rc})")
        print(f"[OK] Saved clean {added}-step native Exploded View to {asm_path} (steps={int(cfg.GetNumberOfExplodeSteps)})", flush=True)

        if export_preview:
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            doc.ShowExploded2(True, False)
            doc.ForceRebuild3(False)
            doc.ShowNamedView2("*等轴测", 7)
            doc.ViewZoomtofit2()
            iso_png = str((PREVIEW_DIR / "sw_exploded_iso.png").resolve())
            doc.SaveAs3(iso_png, 0, 2)
            print(f"  [OK] Exported preview: {iso_png}", flush=True)

        sw.CloseDoc(doc.GetTitle)
    finally:
        try:
            sw.ExitApp()
        except Exception:
            pass


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    add_exploded_view(export_preview=args.preview)
