"""Clean SolidWorks 2025 COM API wrapper for building native, editable .SLDPRT & .SLDASM files.

Coordinate convention (1:1 with GyroRollCAD build.py / build_magnetic_flat.py, input in mm):
  +X : forward (flywheel axis)
  +Y : left    (wheel axis)
  +Z : upward  (yaw axis)

Standard plane mapping in gb_part.prtdot (verified empirically on SW 2025 33.5.0):
  axis='Z' -> '前视基准面' (XY): sketch (u, v) = ( X,  Y), StartOffset along +Z
  axis='Y' -> '上视基准面' (XZ): sketch (u, v) = ( X, -Z), StartOffset along +Y
  axis='X' -> '右视基准面' (YZ): sketch (u, v) = (-Z,  Y), StartOffset along +X
"""

from __future__ import annotations

import math
from pathlib import Path
import pythoncom
import win32com.client


PLANE_BY_AXIS = {
    "Z": "前视基准面",
    "Y": "上视基准面",
    "X": "右视基准面",
}


def hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    s = hex_color.lstrip("#")
    return tuple(int(s[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


class SWContext:
    def __init__(self, visible: bool = False):
        self.sw = win32com.client.Dispatch("SldWorks.Application")
        self.sw.Visible = visible
        self.sw.UserControl = False
        self.sw.CloseAllDocuments(True)
        self.part_tpl = self.sw.GetUserPreferenceStringValue(8)
        self.asm_tpl = self.sw.GetUserPreferenceStringValue(9)
        # Disable add-in popups / automatic dimension input popups during sketch creation
        self.sw.SetUserPreferenceToggle(10, False)  # swInputDimValOnCreate = False

    def new_part(self) -> "PartBuilder":
        doc = self.sw.NewDocument(self.part_tpl, 0, 0, 0)
        if doc is None:
            raise RuntimeError(f"Failed to create SolidWorks part from {self.part_tpl}")
        return PartBuilder(self, doc)

    def new_assembly(self) -> "AsmBuilder":
        doc = self.sw.NewDocument(self.asm_tpl, 0, 0, 0)
        if doc is None:
            raise RuntimeError(f"Failed to create SolidWorks assembly from {self.asm_tpl}")
        return AsmBuilder(self, doc)

    @staticmethod
    def transform_array(x_mm: float = 0.0, y_mm: float = 0.0, z_mm: float = 0.0,
                        yaw_deg: float = 0.0, roll_x_deg: float = 0.0):
        """Return SolidWorks 16-double VARIANT for local roll about X, then yaw about Z, then translation (mm)."""
        cy, sy = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        cr, sr = math.cos(math.radians(roll_x_deg)), math.sin(math.radians(roll_x_deg))
        arr = [
            float(cy), float(sy), 0.0,
            float(-sy * cr), float(cy * cr), float(sr),
            float(sy * sr), float(-cy * sr), float(cr),
            float(x_mm * 1e-3), float(y_mm * 1e-3), float(z_mm * 1e-3),
            1.0, 0.0, 0.0, 0.0,
        ]
        return win32com.client.VARIANT(pythoncom.VT_ARRAY | pythoncom.VT_R8, arr)


class Sketch2D:
    """2D sketch helper in millimeters that auto-maps CAD (a, b) coords onto SolidWorks plane (u, v)."""

    def __init__(self, doc, axis: str):
        self.doc = doc
        self.sm = doc.SketchManager
        self.axis = axis.upper()

    def _uv(self, a_mm: float, b_mm: float) -> tuple[float, float]:
        # axis='Z': (a, b) = (X, Y) -> (u, v) = ( X,  Y)
        # axis='Y': (a, b) = (X, Z) -> (u, v) = ( X, -Z)
        # axis='X': (a, b) = (Y, Z) -> (u, v) = (-Z,  Y)
        if self.axis == "Z":
            return a_mm * 1e-3, b_mm * 1e-3
        if self.axis == "Y":
            return a_mm * 1e-3, -b_mm * 1e-3
        if self.axis == "X":
            return -b_mm * 1e-3, a_mm * 1e-3
        raise ValueError(f"Unknown axis: {self.axis}")

    def rect(self, a0: float, b0: float, da: float, db: float):
        u0, v0 = self._uv(a0, b0)
        u1, v1 = self._uv(a0 + da, b0 + db)
        self.sm.CreateCornerRectangle(u0, v0, 0.0, u1, v1, 0.0)
        return self

    def circle(self, a: float, b: float, r: float):
        u, v = self._uv(a, b)
        self.sm.CreateCircleByRadius(u, v, 0.0, r * 1e-3)
        return self

    def ring(self, a: float, b: float, r_out: float, r_in: float):
        self.circle(a, b, r_out)
        if r_in > 0:
            self.circle(a, b, r_in)
        return self

    def polygon(self, pts: list[tuple[float, float]]):
        n = len(pts)
        for i in range(n):
            u0, v0 = self._uv(*pts[i])
            u1, v1 = self._uv(*pts[(i + 1) % n])
            self.sm.CreateLine(u0, v0, 0.0, u1, v1, 0.0)
        return self

    def rounded_rect(self, a_c: float, b_c: float, half_a: float, half_b: float, r: float):
        """Draw a closed rounded rectangle centered at (a_c, b_c) with half-sizes (half_a, half_b) and corner radius r."""
        # Build with 4 lines + 4 quarter-circle arcs via Create3PointArc (invariant to axis mirror!)
        s2 = math.sqrt(0.5)
        corners = [
            # (start_pt, mid_pt, end_pt) around perimeter
            ((a_c + half_a, b_c + half_b - r), (a_c + half_a - r * (1 - s2), b_c + half_b - r * (1 - s2)), (a_c + half_a - r, b_c + half_b)),
            ((a_c - half_a + r, b_c + half_b), (a_c - half_a + r * (1 - s2), b_c + half_b - r * (1 - s2)), (a_c - half_a, b_c + half_b - r)),
            ((a_c - half_a, b_c - half_b + r), (a_c - half_a + r * (1 - s2), b_c - half_b + r * (1 - s2)), (a_c - half_a + r, b_c - half_b)),
            ((a_c + half_a - r, b_c - half_b), (a_c + half_a - r * (1 - s2), b_c - half_b + r * (1 - s2)), (a_c + half_a, b_c - half_b + r)),
        ]
        for i in range(4):
            p0, pm, p1 = corners[i]
            nxt0 = corners[(i + 1) % 4][0]
            u0, v0 = self._uv(*p0)
            um, vm = self._uv(*pm)
            u1, v1 = self._uv(*p1)
            self.sm.Create3PointArc(u0, v0, 0.0, u1, v1, 0.0, um, vm, 0.0)
            un, vn = self._uv(*nxt0)
            if math.hypot(un - u1, vn - v1) > 1e-7:
                self.sm.CreateLine(u1, v1, 0.0, un, vn, 0.0)
        return self

    def slot_b(self, a: float, b_c: float, r: float, total_b: float):
        """Draw a stadium/oblong slot centered at (a, b_c) elongated along b (span = total_b)."""
        half = max(0.0, total_b * 0.5 - r)
        if half <= 1e-4:
            return self.circle(a, b_c, r)
        p1 = self._uv(a - r, b_c - half)
        p2 = self._uv(a - r, b_c + half)
        pm_top = self._uv(a, b_c + half + r)
        p3 = self._uv(a + r, b_c + half)
        p4 = self._uv(a + r, b_c - half)
        pm_bot = self._uv(a, b_c - half - r)
        self.sm.CreateLine(p1[0], p1[1], 0.0, p2[0], p2[1], 0.0)
        self.sm.Create3PointArc(p2[0], p2[1], 0.0, p3[0], p3[1], 0.0, pm_top[0], pm_top[1], 0.0)
        self.sm.CreateLine(p3[0], p3[1], 0.0, p4[0], p4[1], 0.0)
        self.sm.Create3PointArc(p4[0], p4[1], 0.0, p1[0], p1[1], 0.0, pm_bot[0], pm_bot[1], 0.0)
        return self

    def slot_a(self, a_c: float, b: float, r: float, total_a: float):
        """Draw a stadium/oblong slot centered at (a_c, b) elongated along a (span = total_a)."""
        half = max(0.0, total_a * 0.5 - r)
        if half <= 1e-4:
            return self.circle(a_c, b, r)
        p1 = self._uv(a_c - half, b - r)
        p2 = self._uv(a_c + half, b - r)
        pm_r = self._uv(a_c + half + r, b)
        p3 = self._uv(a_c + half, b + r)
        p4 = self._uv(a_c - half, b + r)
        pm_l = self._uv(a_c - half - r, b)
        self.sm.CreateLine(p1[0], p1[1], 0.0, p2[0], p2[1], 0.0)
        self.sm.Create3PointArc(p2[0], p2[1], 0.0, p3[0], p3[1], 0.0, pm_r[0], pm_r[1], 0.0)
        self.sm.CreateLine(p3[0], p3[1], 0.0, p4[0], p4[1], 0.0)
        self.sm.Create3PointArc(p4[0], p4[1], 0.0, p1[0], p1[1], 0.0, pm_l[0], pm_l[1], 0.0)
        return self


class PartBuilder:
    def __init__(self, ctx: SWContext, doc):
        self.ctx = ctx
        self.doc = doc
        self.doc.SketchManager.AddToDB = True

    def sketch(self, axis: str) -> Sketch2D:
        ax = axis.upper()
        self.doc.ClearSelection2(True)
        ok = self.doc.Extension.SelectByID2(PLANE_BY_AXIS[ax], "PLANE", 0, 0, 0, False, 0, pythoncom.Nothing, 0)
        if not ok:
            raise RuntimeError(f"Cannot select plane {PLANE_BY_AXIS[ax]}")
        self.doc.SketchManager.InsertSketch(True)
        return Sketch2D(self.doc, ax)

    def _finish_sketch(self):
        self.doc.SketchManager.InsertSketch(True)

    def extrude(
        self,
        start_mm: float,
        length_mm: float,
        name: str,
        merge: bool = True,
        draft_rad: float = 0.0,
        draft_outward: bool = False,
    ):
        self._finish_sketch()
        if length_mm < 0:
            start_mm = start_mm + length_mm
            length_mm = -length_mm
        if abs(start_mm) < 1e-6:
            t0, off, flip_off = 0, 0.0, False
        else:
            t0, off, flip_off = 3, abs(start_mm) * 1e-3, (start_mm < 0)
        feat = self.doc.FeatureManager.FeatureExtrusion2(
            True, False, False, 0, 0, length_mm * 1e-3, 0.0,
            draft_rad > 1e-6, False, draft_outward, False,
            draft_rad, 0.0, False, False, False, False,
            merge, True, True, t0, off, flip_off,
        )
        if feat is None:
            raise RuntimeError(f"FeatureExtrusion2 failed for '{name}'")
        feat.Name = name
        return feat

    def cut(
        self,
        start_mm: float,
        length_mm: float,
        name: str,
        draft_rad: float = 0.0,
        draft_outward: bool = False,
    ):
        self._finish_sketch()
        if length_mm < 0:
            start_mm = start_mm + length_mm
            length_mm = -length_mm
        if abs(start_mm) < 1e-6:
            t0, off, flip_off = 0, 0.0, False
        else:
            t0, off, flip_off = 3, abs(start_mm) * 1e-3, (start_mm < 0)
        # Dir=True cuts along +plane_normal (matching extrude direction!)
        feat = self.doc.FeatureManager.FeatureCut3(
            True, False, True, 0, 0, length_mm * 1e-3, 0.0,
            draft_rad > 1e-6, False, draft_outward, False,
            draft_rad, 0.0, False, False, False, False, False,
            True, True, True, True, False, t0, off, flip_off,
        )
        if feat is None:
            raise RuntimeError(f"FeatureCut3 failed for '{name}'")
        feat.Name = name
        return feat

    def box_boss(self, x0: float, y0: float, z0: float, dx: float, dy: float, dz: float, name: str, merge: bool = True):
        self.sketch("Z").rect(x0, y0, dx, dy)
        return self.extrude(z0, dz, name, merge=merge)

    def box_cut(self, x0: float, y0: float, z0: float, dx: float, dy: float, dz: float, name: str):
        self.sketch("Z").rect(x0, y0, dx, dy)
        return self.cut(z0, dz, name)

    def cyl_boss(self, axis: str, c_a: float, c_b: float, start_mm: float, r: float, length_mm: float, name: str, merge: bool = True):
        self.sketch(axis).circle(c_a, c_b, r)
        return self.extrude(start_mm, length_mm, name, merge=merge)

    def ring_boss(self, axis: str, c_a: float, c_b: float, start_mm: float, r_out: float, r_in: float, length_mm: float, name: str, merge: bool = True):
        self.sketch(axis).ring(c_a, c_b, r_out, r_in)
        return self.extrude(start_mm, length_mm, name, merge=merge)

    def cyl_cut(self, axis: str, c_a: float, c_b: float, start_mm: float, r: float, length_mm: float, name: str):
        self.sketch(axis).circle(c_a, c_b, r)
        return self.cut(start_mm, length_mm, name)

    def cone_boss(self, axis: str, c_a: float, c_b: float, start_mm: float, r_start: float, r_end: float, length_mm: float, name: str, merge: bool = True):
        draft_rad = math.atan2(abs(r_start - r_end), length_mm)
        outward = r_end > r_start
        self.sketch(axis).circle(c_a, c_b, r_start)
        return self.extrude(start_mm, length_mm, name, merge=merge, draft_rad=draft_rad, draft_outward=outward)

    def cone_cut(self, axis: str, c_a: float, c_b: float, start_mm: float, r_start: float, r_end: float, length_mm: float, name: str):
        draft_rad = math.atan2(abs(r_start - r_end), length_mm)
        outward = r_end > r_start
        self.sketch(axis).circle(c_a, c_b, r_start)
        return self.cut(start_mm, length_mm, name, draft_rad=draft_rad, draft_outward=outward)

    def set_color(self, hex_color: str):
        r, g, b = hex_to_rgb(hex_color)
        # [R, G, B, Ambient, Diffuse, Specular, Shininess, Transparency, Emission]
        # Must pass VT_ARRAY | VT_R8 (8-byte doubles); a plain Python list marshals as VT_VARIANT and shifts indices!
        arr = [float(r), float(g), float(b), 0.35, 0.85, 0.25, 0.35, 0.0, 0.0]
        self.doc.MaterialPropertyValues = win32com.client.VARIANT(
            pythoncom.VT_ARRAY | pythoncom.VT_R8, arr
        )

    def set_props(self, part_no: str, desc: str, material: str, process: str, sub_asm: str):
        cpm = self.doc.Extension.CustomPropertyManager("")
        for k, v in [
            ("图号", part_no),
            ("名称", desc),
            ("材料", material),
            ("制造工艺", process),
            ("所属子装配体", sub_asm),
        ]:
            cpm.Add3(k, 30, v, 1)

    def save_and_close(self, path: Path) -> Path:
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.SketchManager.AddToDB = False
        self.doc.ForceRebuild3(False)
        rc = self.doc.SaveAs3(str(path), 0, 2)
        if rc != 0 or not path.exists():
            raise RuntimeError(f"SaveAs3 failed (rc={rc}) for {path}")
        self.ctx.sw.CloseDoc(self.doc.GetTitle)
        return path


class AsmBuilder:
    def __init__(self, ctx: SWContext, doc):
        self.ctx = ctx
        self.doc = doc
        self._opened_titles: list[str] = []

    def add(self, comp_path: Path, x_mm: float = 0.0, y_mm: float = 0.0, z_mm: float = 0.0,
            yaw_deg: float = 0.0, roll_x_deg: float = 0.0):
        comp_path = comp_path.resolve()
        doc_type = 2 if comp_path.suffix.lower() == ".sldasm" else 1
        opened = self.ctx.sw.OpenDoc(str(comp_path), doc_type)
        if opened is not None:
            self._opened_titles.append(comp_path.name)
        comp = self.doc.AddComponent5(str(comp_path), 0, "", False, "", 0.0, 0.0, 0.0)
        if comp is None:
            raise RuntimeError(f"AddComponent5 failed for {comp_path}")
        # Always set exact origin-to-origin transform cleanly via existing IMathTransform
        t = comp.Transform2
        t.ArrayData = self.ctx.transform_array(x_mm, y_mm, z_mm, yaw_deg, roll_x_deg)
        comp.Transform2 = t
        return comp

    def save_and_close(self, path: Path) -> Path:
        path = path.resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.ForceRebuild3(False)
        rc = self.doc.SaveAs3(str(path), 0, 2)
        if rc != 0 or not path.exists():
            raise RuntimeError(f"SaveAs3 failed (rc={rc}) for {path}")
        self.ctx.sw.CloseDoc(self.doc.GetTitle)
        for title in set(self._opened_titles):
            self.ctx.sw.CloseDoc(title)
        self._opened_titles.clear()
        return path
