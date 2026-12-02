"""Build a symmetric, part-level native SolidWorks Exploded View matching studio_exploded_rear.png.

Every component inside A01..A09 explodes cleanly along its TRUE physical disassembly axis:
  - Top (+Z):   M6 ring-frame (+90), cabin floor & M4x20 (+145), flat-top cabin (+205), front hatch (+X +95)
  - 4-Way Docks: lift with M6 (+Z +90), then Left (-Y -110), Right (+Y +110), Front (+X +115),
                 Rear fork (-X -95), Rear swivel head + magnet + collar (-X -165)
  - Electronics: mid/rear electronics (+Z +55), M7 battery drawer + Tattu 6S battery (+X +115, +Z +35)
  - Forks & M4: Left fork (-Y -45), Right fork (+Y +45), Left M4/blocks/bolts (-Y -90), Right M4/blocks/bolts (+Y +90)
  - Flywheels:  Left flywheel + 40T + belt (-Y -145), Right flywheel + 40T + belt (+Y +145)
  - Fore/Aft:   M3 front bridge & drive shaft (+X +60), M2 rear cradle & M6C12 (-X -75), encoder + cap (-X -135)
  - Bottom (-Z): A01 wheel & axle (-Z -95), DD9015 belt & 60T pulley (-Y -30, -Z -50)
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import pythoncom
import win32com.client

ROOT = Path(__file__).resolve().parents[2]
MASTER_ASM = ROOT / "cad" / "SolidWorks_R1B_MagneticFlat" / "GyroRoll_R1B_MagneticFlat.SLDASM"
PREVIEW_DIR = ROOT / "mujoco" / "studio_renders"


def _clear_all_explode_steps(cfg) -> None:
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


def _collect_leaf_components(doc):
    """Return list of (top_name, comp, (px_mm, py_mm, pz_mm)) for all part instances inside A01..A09."""
    items = []
    for top in doc.GetComponents(True):
        top_name = top.Name2
        children = top.GetChildren
        if not children:
            t = top.Transform2.ArrayData
            items.append((top_name, top, (t[9] * 1000.0, t[10] * 1000.0, t[11] * 1000.0)))
        else:
            for ch in children:
                t = ch.Transform2.ArrayData
                items.append((top_name, ch, (t[9] * 1000.0, t[10] * 1000.0, t[11] * 1000.0)))
    return items


def _add_step(doc, cfg, sel_data, comps, axis_idx: int, rev: bool, dist_mm: float, label: str) -> bool:
    if not comps:
        return False
    doc.ClearSelection2(True)
    ok_any = False
    for comp in comps:
        if comp.Select4(True, sel_data, False):
            ok_any = True
    if not ok_any:
        raise RuntimeError(f"Failed to select any components for step '{label}'")
    err = win32com.client.VARIANT(pythoncom.VT_BYREF | pythoncom.VT_I4, 0)
    step = cfg.AddExplodeStep2(
        dist_mm * 1e-3, axis_idx, rev,
        0.0, 0, False, False, False, err,
    )
    if step is None:
        raise RuntimeError(f"AddExplodeStep2 failed for '{label}' (err={err.value})")
    print(f"  [OK] {label}: {len(comps):2d} parts ({'-' if rev else '+'}{'XYZ'[axis_idx]} {dist_mm:.0f} mm)", flush=True)
    return True


def _set_z_up_camera(doc, azim_deg: float, elev_deg: float) -> None:
    """Orient SolidWorks ActiveView so +Z is UP on screen (matching studio_exploded_*.png)."""
    az = math.radians(azim_deg)
    el = math.radians(elev_deg)
    # Camera look direction (from camera toward origin)
    # View vector (pointing FROM origin TO camera) = +Z_cam
    cz = (math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el))
    # World up = (0, 0, 1); X_cam = normalize(up x cz)
    rx = -cz[1]
    ry = cz[0]
    rn = math.hypot(rx, ry)
    cx = (rx / rn, ry / rn, 0.0)
    # Y_cam = cz x cx
    cy = (
        cz[1] * cx[2] - cz[2] * cx[1],
        cz[2] * cx[0] - cz[0] * cx[2],
        cz[0] * cx[1] - cz[1] * cx[0],
    )
    # SolidWorks Orientation3 is 3x3 row-major matrix mapping model -> view (rows = cx, cy, cz)
    # Wait: IMathTransform.ArrayData for view orientation uses columns or rows; test with MathUtility
    view = doc.ActiveView
    mt = view.Orientation3
    mt.ArrayData = win32com.client.VARIANT(
        pythoncom.VT_ARRAY | pythoncom.VT_R8,
        [
            cx[0], cy[0], cz[0],
            cx[1], cy[1], cz[1],
            cx[2], cy[2], cz[2],
            0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0,
        ],
    )
    view.Orientation3 = mt
    doc.ViewZoomtofit2()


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
            if not bool(doc.CreateExplodedView):
                raise RuntimeError("CreateExplodedView returned False")
        _clear_all_explode_steps(cfg)
        assert int(cfg.GetNumberOfExplodeSteps) == 0, "Failed to clear existing explode steps"

        sel_data = doc.SelectionManager.CreateSelectData
        sel_data.Mark = 1

        items = _collect_leaf_components(doc)

        def pick(pred):
            return [comp for top, comp, pos in items if pred(top, comp.Name2, pos)]

        # Classify every part cleanly along its true physical disassembly axis (1:1 with studio_exploded_rear.png)
        cabin_floor = pick(lambda t, n, p: "A07" in t and ("MF-047" in n or "MF-050" in n))
        cabin_roof  = pick(lambda t, n, p: "A07" in t and "MF-048" in n)
        cabin_door  = pick(lambda t, n, p: "A07" in t and "MF-049" in n)

        m6_ring     = pick(lambda t, n, p: "A03" in t and "MF-022" in n)
        dock_left   = pick(lambda t, n, p: "A08" in t and p[1] < -35.0)
        dock_right  = pick(lambda t, n, p: "A08" in t and p[1] >  35.0)
        dock_front  = pick(lambda t, n, p: "A08" in t and abs(p[1]) <= 35.0)
        dock_rear_f = pick(lambda t, n, p: "A09" in t and any(k in n for k in ("MF-056", "MF-053", "MF-059", "MF-060")))
        dock_rear_h = pick(lambda t, n, p: "A09" in t and any(k in n for k in ("MF-057", "MF-058", "MF-051", "MF-052")))

        batt_drawer = pick(lambda t, n, p: ("A03" in t and "MF-023" in n) or ("A06" in t and "MF-040" in n))
        elec_mos    = pick(lambda t, n, p: "A06" in t and ("MF-045" in n or "MF-046" in n))
        elec_rear   = pick(lambda t, n, p: "A06" in t and ("MF-043" in n or "MF-044" in n))
        elec_mid    = pick(lambda t, n, p: "A06" in t and ("MF-041" in n or "MF-042" in n))

        fork_left   = pick(lambda t, n, p: "A03" in t and ("MF-016" in n or "MF-024" in n))
        fork_right  = pick(lambda t, n, p: "A03" in t and "MF-017" in n)
        m4_left     = pick(lambda t, n, p: "A03" in t and any(k in n for k in ("MF-020", "MF-025")) and p[1] < 0.0)
        m4_right    = pick(lambda t, n, p: "A03" in t and any(k in n for k in ("MF-020", "MF-025")) and p[1] > 0.0)

        fly_left    = pick(lambda t, n, p: ("A04" in t and p[1] < 0.0) or ("A05" in t and ("MF-038b" in n or ("MF-037" in n and p[1] < 0.0))))
        fly_right   = pick(lambda t, n, p: ("A04" in t and p[1] > 0.0) or ("A05" in t and ("MF-038c" in n or ("MF-037" in n and p[1] > 0.0))))

        m2_rear     = pick(lambda t, n, p: ("A03" in t and "MF-018_" in n) or ("A05" in t and ("MF-033" in n or "MF-034" in n)))
        m2_enc_cap  = pick(lambda t, n, p: ("A03" in t and "MF-018b" in n) or ("A05" in t and "MF-038_" in n))
        m3_front    = pick(lambda t, n, p: ("A03" in t and "MF-019" in n) or ("A05" in t and any(k in n for k in ("MF-035", "MF-036", "MF-014"))))

        wheel_all   = pick(lambda t, n, p: "A01" in t)
        dd_pulley60 = pick(lambda t, n, p: "A02" in t and "MF-012" in n)
        dd_belt     = pick(lambda t, n, p: "A02" in t and "MF-015" in n)
        dd_motor    = pick(lambda t, n, p: ("A02" in t and any(k in n for k in ("MF-010", "MF-011", "MF-013", "MF-014"))) or ("A03" in t and "MF-021" in n))

        # Execute logical multi-stage explosion steps (axis_idx: 0=X, 1=Y, 2=Z)
        steps = [
            # Stage 1: Upper Cabin & Hatch (+Z, then door +X)
            (cabin_floor + cabin_roof + cabin_door, 2, False, 145.0, "01_顶机身与底板整体上提"),
            (cabin_roof + cabin_door,               2, False,  60.0, "02_顶壳体继续上提露出底板"),
            (cabin_door,                            0, False,  95.0, "03_前储物舱门前滑打开"),
            # Stage 2: Monocoque Ring-Frame & 4-Way Magnetic Docks (+Z together, then radial outward!)
            (m6_ring + dock_left + dock_right + dock_front + dock_rear_f + dock_rear_h, 2, False, 90.0, "04_一体化环框与四向磁座上提"),
            (dock_left,                             1, True,  110.0, "05_左磁座水平V槽沿-Y拆出"),
            (dock_right,                            1, False, 110.0, "06_右磁座水平V槽沿+Y拆出"),
            (dock_front,                            0, False, 115.0, "07_前磁座沿+X拆出"),
            (dock_rear_f + dock_rear_h,             0, True,   95.0, "08_后磁座固定叉耳沿-X拆出"),
            (dock_rear_h,                           0, True,   70.0, "09_后摆动磁头继续沿-X脱开"),
            # Stage 3: Electronics & Quick-Swap Battery Drawer
            (batt_drawer,                           2, False,  35.0, "10_快换电池抽屉随电控微升"),
            (batt_drawer,                           0, False, 115.0, "11_L型电池抽屉与6S电池前抽出"),
            (elec_mid + elec_rear,                  2, False,  52.0, "12_主控与电调模块上提"),
            (elec_rear,                             0, True,   45.0, "13_ODrive后置电调后移露出"),
            (elec_mos,                              1, False,  68.0, "14_右侧MOS驱动板沿+Y展开"),
            # Stage 4: Symmetric Left/Right Forks, M4 Brackets & Dual Flywheels (+-Y)
            (fork_left,                             1, True,   45.0, "15_左一体化叉臂沿-Y展开"),
            (fork_right,                            1, False,  45.0, "16_右一体化叉臂沿+Y展开"),
            (m4_left,                               1, True,   90.0, "17_左M4托架与三明治螺钉沿-Y展开"),
            (m4_right,                              1, False,  90.0, "18_右M4托架与三明治螺钉沿+Y展开"),
            (fly_left,                              1, True,  145.0, "19_左惯性飞轮与斜置同步带沿-Y展开"),
            (fly_right,                             1, False, 145.0, "20_右惯性飞轮与斜置同步带沿+Y展开"),
            # Stage 5: Fore/Aft Bridges, M6C12 & Encoder
            (m3_front,                              0, False,  60.0, "21_M3前跨桥与主动中间轴沿+X展开"),
            (m2_rear + m2_enc_cap,                  0, True,   75.0, "22_M2弧形摇篮与M6C12电机沿-X展开"),
            (m2_enc_cap,                            0, True,   60.0, "23_外置编码器与防尘尾盖继续后移"),
            # Stage 6: Wheel & DD9015 Drive (-Z)
            (wheel_all + dd_pulley60,               2, True,   95.0, "24_滚动轮总成与60T带轮沿-Z下拆"),
            (dd_belt,                               2, True,   42.0, "25_滚动轮同步带下移露出"),
            (dd_belt + dd_pulley60,                 1, True,   30.0, "26_滚轮传动带与60T带轮微左移"),
            (dd_motor,                              1, False,  22.0, "27_DD9015滑动电机座居中微调"),
        ]

        added = 0
        for comps, axis_idx, rev, dist_mm, label in steps:
            if _add_step(doc, cfg, sel_data, comps, axis_idx, rev, dist_mm, label):
                added += 1

        # Collapse back to assembled state and save the clean symmetric .SLDASM FIRST!
        doc.ShowExploded2(False, False)
        doc.ForceRebuild3(False)
        rc = doc.Save2(True)
        if rc != 0:
            raise RuntimeError(f"Save2 failed (rc={rc})")
        print(f"[OK] Saved {added}-step symmetric Exploded View to {asm_path} (steps={int(cfg.GetNumberOfExplodeSteps)})", flush=True)

        if export_preview:
            PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
            doc.ShowExploded2(True, False)
            doc.ForceRebuild3(False)
            # Rear-3/4 Z-up camera (matching studio_exploded_rear.png!)
            _set_z_up_camera(doc, azim_deg=-138.0, elev_deg=18.0)
            rear_png = str((PREVIEW_DIR / "sw_exploded_rear.png").resolve())
            doc.SaveAs3(rear_png, 0, 2)
            # Front-3/4 Z-up camera (matching studio_exploded_front.png!)
            _set_z_up_camera(doc, azim_deg=40.0, elev_deg=18.0)
            front_png = str((PREVIEW_DIR / "sw_exploded_front.png").resolve())
            doc.SaveAs3(front_png, 0, 2)
            print(f"  [OK] Exported Z-up previews: {front_png}, {rear_png}", flush=True)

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
