"""Build editable, logically structured native SolidWorks 2025 parts (.SLDPRT) & assemblies (.SLDASM)
for the latest GyroRoll R1B Flat-Top 4-Way Magnetic robot (modular monocoque fork & frame edition).

Output:
  cad/SolidWorks_R1B_MagneticFlat/
    ├── GyroRoll_R1B_MagneticFlat.SLDASM   (Master assembly with 9 functional sub-assemblies)
    ├── 子装配体/A01..A09.SLDASM            (9 logical functional sub-assemblies)
    ├── 零件/MF-xxx_*.SLDPRT               (Deduplicated, 100% native editable feature-tree parts)
    └── README.md                          (Part catalog, feature tree overview, and editing guide)
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import pythoncom

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "src"))

import build as base  # noqa: E402
from sw_api import SWContext  # noqa: E402

base.configure_flywheel_transmission(20, 40, 273, 8)

OUT_ROOT = ROOT / "cad" / "SolidWorks_R1B_MagneticFlat"
PARTS_DIR = OUT_ROOT / "零件"
SUBASM_DIR = OUT_ROOT / "子装配体"

# Key shared dimensions (mm) — 1:1 with build_magnetic_flat.py & build.py
WHEEL_Z = base.WHEEL_Z              # 90.0
WHEEL_R = base.WHEEL_DIAMETER / 2   # 87.5
WHEEL_W = base.WHEEL_WIDTH          # 50.0
DRIVE_Z = base.DRIVE_Z              # 258.416
FLY_Z = base.FLY_Z                  # 186.557
FLY_MOTOR_Z = base.FLY_MOTOR_Z      # 200.0
FLY_OFFSET = base.FLY_OFFSET        # 90.0
LOWER_TOP = base.LOWER_SUPPORT_TOP  # 170.0
FLY_BEAM_TOP = base.FLY_BEAM_TOP    # 189.0
SHELL_SEAM = base.SHELL_SEAM        # 302.0
CABIN_BOTTOM = base.CABIN_BOTTOM    # 308.0
CABIN_FLOOR = base.CABIN_FLOOR      # 312.0
ROOF_TOP = 400.0
DOCK_Z = 295.0
FACE_OFFSET = 160.0
MAGNET_R = 17.0
MAGNET_DEPTH = 18.0
PIVOT_X = -128.0
SHEAR_EAR_Y = 23.2
SHEAR_COLLAR_LEN = 21.0
SHEAR_COLLAR_OD = 19.6
SHEAR_PIN_PROTRUDE = 3.2
SHEAR_PIN_R_BASE = 2.4
SHEAR_PIN_R_TIP = 1.6
SHEAR_BORE_R = 2.65
SHEAR_BORE_DEPTH = 4.2
SHEAR_FUNNEL_R = 4.9

CATALOG: list[tuple[str, str, str, str, str, int]] = []


def reg(pno: str, fname: str, mat: str, proc: str, sub: str, qty: int = 1) -> Path:
    CATALOG.append((pno, fname, mat, proc, sub, qty))
    return PARTS_DIR / f"{pno}_{fname}.SLDPRT"


def bolt_pts(c_a: float, c_b: float, pcd: float, count: int, clock: float = 0.0):
    return [
        (c_a + pcd * 0.5 * math.cos(clock + math.tau * i / count),
         c_b + pcd * 0.5 * math.sin(clock + math.tau * i / count))
        for i in range(count)
    ]


# =============================================================================
# A01: Rolling Wheel & Axle
# =============================================================================
def build_a01(ctx: SWContext) -> Path:
    sub = "A01_滚动轮与轮轴"
    print(f"Building {sub}...", flush=True)

    # 1. Toroidal Crown Tire (native Revolve!)
    p_tire = reg("MF-001", "Ø175×50_圆冠橡胶胎", "橡胶 (Shore 65A)", "外购标准件", sub, 1)
    pb = ctx.new_part()
    # Revolve crown profile on Front plane (XY) around Y-axis at X=0, Z=0 -> local wheel frame!
    # Simpler & 100% native: draw crown cross-section on XY plane (Y in [-25,25], X in [64, 87.5]) + centerline along Y!
    sm = pb.doc.SketchManager
    pb.doc.Extension.SelectByID2("前视基准面", "PLANE", 0, 0, 0, False, 0, pythoncom.Nothing, 0)
    sm.InsertSketch(True)
    # Centerline along Y-axis (u=0)
    sm.CreateCenterLine(0.0, -0.04, 0.0, 0.0, 0.04, 0.0)
    # Outer crown arc: (64, -24.95) -> (87.5, 0) -> (64, +24.95), plus inner rim line at X=64
    r_inner = 0.064
    r_major = 0.0625
    r_crown = 0.025
    y_edge = math.sqrt(r_crown**2 - (r_inner - r_major) ** 2)
    sm.Create3PointArc(r_inner, -y_edge, 0.0, r_inner, y_edge, 0.0, r_major + r_crown, 0.0, 0.0)
    sm.CreateLine(r_inner, y_edge, 0.0, r_inner, -y_edge, 0.0)
    sm.InsertSketch(True)
    feat = pb.doc.FeatureManager.FeatureRevolve2(
        True, True, False, False, False, False, 0, 0, math.tau, 0.0,
        False, False, 0.0, 0.0, 0, 0.0, 0.0, True, True, True,
    )
    if feat:
        feat.Name = "圆冠胎面旋转基体"
    pb.set_color("#222e37")
    pb.set_props("MF-001", "Ø175×50 圆冠橡胶胎", "橡胶", "外购标准件", sub)
    pb.save_and_close(p_tire)

    # 2. Aluminum Hub (local wheel frame centered at (0,0,0), axis Y)
    p_hub = reg("MF-002", "铝轮毂传扭结构", "6061-T6 铝合金", "CNC 机加工", sub, 1)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, -25.0, 64.0, 57.0, 50.0, "外轮缘圆环")
    pb.ring_boss("Y", 0, 0, -3.0, 59.0, 6.0, 6.0, "中央腹板")
    pb.ring_boss("Y", 0, 0, -25.0, 17.0, 6.0, 50.0, "中心轴套凸台")
    sk = pb.sketch("Y")
    for px, pz in bolt_pts(0, 0, 79.0, 6):
        sk.circle(px, pz, 11.2)
    pb.cut(-5.0, 10.0, "6×Ø22.4减重孔切除")
    pb.box_cut(-2.0, -16.0, 3.5, 4.0, 32.0, 4.0, "4×4轮毂传扭键槽切除")
    pb.set_color("#9fb8cf")
    pb.set_props("MF-002", "铝轮毂传扭结构", "6061-T6 铝合金", "CNC 机加工", sub)
    pb.save_and_close(p_hub)

    # 3. Ø12 Through Axle (local wheel frame, axis Y)
    p_axle = reg("MF-003", "Ø12_贯通轮轴", "45# 调质钢", "车削+铣键槽", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("Y", 0, 0, -65.0, 6.0, 130.0, "Ø12×130主轮轴")
    pb.box_cut(-2.0, -16.0, 3.5, 4.0, 32.0, 4.0, "轮毂传扭键槽")
    pb.box_cut(-2.0, -38.5, 3.5, 4.0, 8.0, 4.0, "60T带轮传扭键槽")
    pb.set_color("#b4cad5")
    pb.set_props("MF-003", "Ø12 贯通轮轴", "45# 钢", "车削+铣键槽", sub)
    pb.save_and_close(p_axle)

    # 4. Keys
    p_key_w = reg("MF-004", "轮毂传扭平键_4×4×32", "45# 钢", "标准件", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-2.0, -16.0, 3.5, 4.0, 32.0, 4.0, "平键主体")
    pb.set_color("#d6baa1")
    pb.set_props("MF-004", "轮毂传扭平键 4×4×32", "45# 钢", "标准件", sub)
    pb.save_and_close(p_key_w)

    p_key_p = reg("MF-005", "60T带轮传扭平键_4×4×8", "45# 钢", "标准件", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-2.0, -4.0, 3.5, 4.0, 8.0, 4.0, "平键主体")
    pb.set_color("#d6baa1")
    pb.set_props("MF-005", "60T带轮传扭平键 4×4×8", "45# 钢", "标准件", sub)
    pb.save_and_close(p_key_p)

    # 5. Ø12 Collar (2x)
    p_col12 = reg("MF-006", "Ø12×24×8_止动轴环", "碳钢发黑", "外购标准件", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, 12.0, 6.0, 8.0, "轴环主体")
    pb.set_color("#495968")
    pb.set_props("MF-006", "Ø12×24×8 止动轴环", "碳钢", "外购标准件", sub)
    pb.save_and_close(p_col12)

    # 6. 6001 Deep Groove Bearing (2x)
    p_6001 = reg("MF-007", "6001-2RS_深沟球轴承", "轴承钢 GCr15", "外购标准件", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, 14.0, 11.4, 8.0, "外圈")
    pb.ring_boss("Y", 0, 0, 0.0, 8.1, 6.0, 8.0, "内圈", merge=False)
    pb.ring_boss("Y", 0, 0, 1.4, 11.4, 8.1, 5.2, "密封防尘盖", merge=False)
    pb.set_color("#697f91")
    pb.set_props("MF-007", "6001-2RS 深沟球轴承 Ø12×Ø28×8", "轴承钢", "外购标准件", sub)
    pb.save_and_close(p_6001)

    # 7. Wheel Spacers (L6 x2, L16 x1, L4 x1)
    p_sp6 = reg("MF-008", "Ø12轮轴定位隔套_L6", "6061 铝合金", "车削标准件", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, 8.0, 6.0, 6.0, "L6隔套")
    pb.set_color("#8da3b2")
    pb.set_props("MF-008", "Ø12 轮轴定位隔套 L6", "6061 铝合金", "车削", sub)
    pb.save_and_close(p_sp6)

    p_sp16 = reg("MF-009", "Ø12轮轴定位隔套_L16", "6061 铝合金", "车削标准件", sub, 1)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, 8.0, 6.0, 16.0, "L16隔套")
    pb.set_color("#8da3b2")
    pb.set_props("MF-009", "Ø12 轮轴定位隔套 L16", "6061 铝合金", "车削", sub)
    pb.save_and_close(p_sp16)

    asm = ctx.new_assembly()
    asm.add(p_tire, 0, 0, WHEEL_Z)
    asm.add(p_hub, 0, 0, WHEEL_Z)
    asm.add(p_axle, 0, 0, WHEEL_Z)
    asm.add(p_key_w, 0, 0, WHEEL_Z)
    asm.add(p_key_p, 0, -34.5, WHEEL_Z)
    asm.add(p_col12, 0, -63.0, WHEEL_Z)
    asm.add(p_col12, 0, 55.0, WHEEL_Z)
    asm.add(p_6001, 0, -49.0, WHEEL_Z)
    asm.add(p_6001, 0, 41.0, WHEEL_Z)
    asm.add(p_sp6, 0, -55.0, WHEEL_Z)
    asm.add(p_sp6, 0, 49.0, WHEEL_Z)
    asm.add(p_sp16, 0, 25.0, WHEEL_Z)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A02: DD9015-1 & Wheel Belt Drive
# =============================================================================
def build_a02(ctx: SWContext) -> tuple[Path, Path]:
    sub = "A02_DD9015与滚动轮传动"
    print(f"Building {sub}...", flush=True)

    # 1. SteadyWin DD9015-1 Motor (parametric envelope matching Ø90x35 + mounting flange)
    p_dd = reg("MF-010", "SteadyWin_DD9015-1_轮毂电机", "铝合金/硅钢", "外购标准件 (534g)", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("Y", 0, 0, -23.0, 45.0, 38.0, "DD9015电机定转子主体")
    pb.ring_boss("Y", 0, 0, -23.0, 32.0, 12.0, 3.0, "前端输出法兰面", merge=True)
    sk = pb.sketch("Y")
    for px, pz in bolt_pts(0, 0, 80.0, 4):
        sk.circle(px, pz, 2.25)
    pb.cut(10.0, 6.0, "背面4×M4固定孔")
    pb.set_color("#657e93")
    pb.set_props("MF-010", "SteadyWin DD9015-1 直驱电机", "铝合金/硅钢", "外购标准件", sub)
    pb.save_and_close(p_dd)

    # 2. DD9015 Flange-to-20T Adapter
    p_adp = reg("MF-011", "DD9015输出法兰至20T适配件", "6061-T6 铝合金", "CNC 车铣", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("Y", 0, 0, -29.0, 32.0, 6.0, "Ø64连接法兰盘")
    pb.cyl_boss("Y", 0, 0, -48.0, 5.0, 19.0, "Ø10主动轮输出轴")
    sk = pb.sketch("Y")
    for u, v in [(-24.683, -3.968), (-3.968, 24.683), (3.968, -24.683), (24.683, 3.968)]:
        sk.circle(-u, v, 2.25)
    pb.cut(-30.0, 8.0, "4×M4电机法兰螺栓孔")
    pb.set_color("#ecad66")
    pb.set_props("MF-011", "DD9015 输出法兰至 20T 适配件", "6061-T6 铝合金", "CNC 车铣", sub)
    pb.save_and_close(p_adp)

    # 3. 60T Driven Pulley (HTD 3M-09)
    p_60t = reg("MF-012", "HTD3M_60T_滚动轮从动带轮", "6061 铝合金", "外购标准件", sub, 1)
    r60 = base.pitch_radius(60)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, r60, 6.0, 11.0, "60T齿圈基体")
    pb.ring_boss("Y", 0, 0, 0.0, r60 + 1.4, 6.0, 0.9, "左侧挡边")
    pb.ring_boss("Y", 0, 0, 10.1, r60 + 1.4, 6.0, 0.9, "右侧挡边")
    pb.box_cut(-2.0, -1.0, 3.5, 4.0, 13.0, 4.0, "4×4传扭键槽")
    pb.set_color("#ffb45a")
    pb.set_props("MF-012", "HTD 3M 60T 滚动轮从动带轮", "6061 铝合金", "外购标准件", sub)
    pb.save_and_close(p_60t)

    # 4. 20T Wheel Driver Pulley
    p_20t = reg("MF-013", "HTD3M_20T_滚动轮主动带轮", "6061 铝合金", "外购标准件", sub, 1)
    r20 = base.pitch_radius(20)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, r20, 5.0, 11.0, "20T齿圈基体")
    pb.ring_boss("Y", 0, 0, 0.0, r20 + 1.4, 5.0, 0.9, "左侧挡边")
    pb.ring_boss("Y", 0, 0, 10.1, r20 + 1.4, 5.0, 0.9, "右侧挡边")
    pb.set_color("#ffb45a")
    pb.set_props("MF-013", "HTD 3M 20T 滚动轮主动带轮", "6061 铝合金", "外购标准件", sub)
    pb.save_and_close(p_20t)

    # 5. 6900 Bearing (shared across A02 & A05: 3x total!)
    p_6900 = reg("MF-014", "6900-2RS_深沟球轴承", "轴承钢 GCr15", "外购标准件", sub, 3)
    pb = ctx.new_part()
    pb.ring_boss("Y", 0, 0, 0.0, 11.0, 8.4, 6.0, "外圈")
    pb.ring_boss("Y", 0, 0, 0.0, 7.1, 5.0, 6.0, "内圈", merge=False)
    pb.ring_boss("Y", 0, 0, 1.4, 8.4, 7.1, 3.2, "密封防尘盖", merge=False)
    pb.set_color("#697f91")
    pb.set_props("MF-014", "6900-2RS 深沟球轴承 Ø10×Ø22×6", "轴承钢", "外购标准件", sub)
    pb.save_and_close(p_6900)

    # 6. 459-3M-9 Timing Belt (native sketch loop)
    p_belt_w = reg("MF-015", "HTD_459-3M-9_滚动轮同步带", "氯丁橡胶+玻纤芯", "外购标准件", sub, 1)
    pb = ctx.new_part()
    c_dist = base.WHEEL_C
    # Outer loop & inner loop approximated cleanly as tangent tangent arcs + lines on XZ plane (axis Y)
    def draw_belt_loop(sk, r1, r2):
        cos_a = (r1 - r2) / c_dist
        sin_a = math.sqrt(1.0 - cos_a * cos_a)
        # Circle 1 at (0, 0), Circle 2 at (0, c_dist)
        p1r = (r1 * sin_a, r1 * cos_a)
        p1l = (-r1 * sin_a, r1 * cos_a)
        p2r = (r2 * sin_a, c_dist + r2 * cos_a)
        p2l = (-r2 * sin_a, c_dist + r2 * cos_a)
        u1r, v1r = sk._uv(*p1r)
        u1l, v1l = sk._uv(*p1l)
        u1b, v1b = sk._uv(0.0, -r1)
        u2r, v2r = sk._uv(*p2r)
        u2l, v2l = sk._uv(*p2l)
        u2t, v2t = sk._uv(0.0, c_dist + r2)
        sk.sm.Create3PointArc(u1r, v1r, 0.0, u1l, v1l, 0.0, u1b, v1b, 0.0)
        sk.sm.CreateLine(u1l, v1l, 0.0, u2l, v2l, 0.0)
        sk.sm.Create3PointArc(u2l, v2l, 0.0, u2r, v2r, 0.0, u2t, v2t, 0.0)
        sk.sm.CreateLine(u2r, v2r, 0.0, u1r, v1r, 0.0)

    sk = pb.sketch("Y")
    draw_belt_loop(sk, r60 + 1.35, r20 + 1.35)
    draw_belt_loop(sk, r60 - 0.28, r20 - 0.28)
    pb.extrude(0.0, 9.0, "459-3M-9同步带拉伸")
    pb.set_color("#394654")
    pb.set_props("MF-015", "HTD 459-3M-9 滚动轮同步带", "氯丁橡胶", "外购标准件", sub)
    pb.save_and_close(p_belt_w)

    asm = ctx.new_assembly()
    asm.add(p_dd, 0, 0, DRIVE_Z)
    asm.add(p_adp, 0, 0, DRIVE_Z)
    asm.add(p_60t, 0, base.WHEEL_PULLEY_Y, WHEEL_Z)
    asm.add(p_20t, 0, base.WHEEL_PULLEY_Y, DRIVE_Z)
    asm.add(p_6900, 0, -48.0, DRIVE_Z)
    asm.add(p_belt_w, 0, base.WHEEL_PULLEY_Y + 1.0, WHEEL_Z)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM"), p_6900


# =============================================================================
# A03: Modular Fork & Monocoque Structural Frame (M1~M6 + tension blocks)
# =============================================================================
def build_a03(ctx: SWContext) -> Path:
    sub = "A03_模块化叉架与承力骨架"
    print(f"Building {sub}...", flush=True)

    # Items 2, 3, 5, 6, 9: Clean 100% symmetric straight-vertical M1 Left & Right Fork Arms!
    outline = [
        (-21, 68), (21, 68), (30, 88), (30, 159), (61, 190),
        (61, CABIN_BOTTOM), (-61, CABIN_BOTTOM), (-61, 190), (-30, 159), (-30, 88),
    ]

    p_m1 = {}
    for side, y0, seat_y, u_rail_y, rear_y, belt_x, belt_w, pno in [
        ("左", -55.0, -49.0, -49.0, -49.0, 32.5, 30.0, "MF-016"),
        ("右",  49.0,  41.0,  44.2,  38.0, 54.5, 14.0, "MF-017"),
    ]:
        p = reg(pno, f"M1_{side}一体化承力叉臂总成", "PETG (85%实心)", "3D打印 (外侧面贴床0支撑)", sub, 1)
        pb = ctx.new_part()
        pb.sketch("Y").polygon(outline)
        pb.extrude(y0, 6.0, "叉臂6mm对称竖直主轮廓拉伸")
        pb.sketch("Y").rect(-21.0, 68.0, 42.0, 44.0)
        pb.extrude(seat_y, 8.0, "轮轴承座齐平一体凸台")
        pb.box_boss(50.0, u_rail_y, 221.0, 11.0, 4.8, 4.3, "电池滑槽下导轨")
        pb.box_boss(50.0, u_rail_y, 228.7, 11.0, 4.8, 3.3, "电池滑槽上防脱导轨")
        pb.box_boss(-59.0, rear_y, 237.0, 10.0, 11.0, 8.0, "后设备托盘8mm一体支承耳")
        pb.cyl_cut("Y", 0.0, WHEEL_Z, min(y0, seat_y) - 1.0, 10.0, 16.0, "Ø20轮轴过孔切除")
        pb.cyl_cut("Y", 0.0, WHEEL_Z, seat_y - 0.5, 14.0, 8.5, "Ø28_6001轴承孔切除")
        sk = pb.sketch("Y")
        sk.slot_b(-15.0, 131.0, 4.5, 33.0)
        sk.slot_b(14.0, 150.0, 4.5, 35.0)
        sk.slot_b(-45.0, DRIVE_Z - 20.75, 3.0, 13.0)
        sk.slot_b(45.0, DRIVE_Z - 20.75, 3.0, 13.0)
        if side == "左":
            sk.slot_b(-18.0, DRIVE_Z, 2.25, 8.0)
            sk.slot_b(18.0, DRIVE_Z, 2.25, 8.0)
        pb.cut(y0 - 1.0, 8.0, "减重槽与电机张紧长圆槽切除")
        sk = pb.sketch("Y")
        sk.rect(0.0, FLY_Z - 57.0, 13.5, 114.0)
        sk.rect(belt_x, 174.0, belt_w, 35.0)
        sk.rect(-56.0, SHELL_SEAM, 7.0, 6.0)
        sk.rect(49.0, SHELL_SEAM, 7.0, 6.0)
        if side == "右":
            for rz in range(259, 294, 7):
                sk.rect(-34.0, rz, 68.0, 2.7)
        pb.cut(y0 - 1.0, 8.0, "飞轮窗_敞口同步带槽与5mm厚肩顶框槽")
        sk = pb.sketch("Y")
        for bx in (-39.0, 28.5):
            for bz in (174.5, 184.5):
                sk.circle(bx, bz, 2.15)
        pb.cut(y0 - 1.0, 8.0, "M4飞轮外托架三明治贯通螺孔")
        sk = pb.sketch("Y")
        for bx in (-39.0, 28.5):
            sk.rect(bx - 2.0, 178.0, 4.0, 3.0)
        pb.cut(y0 if side == "左" else y0 + 4.5, 1.5, "M4飞轮外托架1.5mm抗剪定位槽")
        pb.set_color("#476783")
        pb.set_props(pno, f"M1 {side}一体化承力叉臂总成", "PETG", "3D打印 (0支撑)", sub)
        pb.save_and_close(p)
        p_m1[side] = p

    # Items 6, 7, 8: M2 Concentric Curved M6C12 Cradle (R39/R45) + Rear Crossbar + Sealed Encoder Tail Housing!
    p_m2 = reg("MF-018", "M2_后跨桥与弧形M6C12摇篮_含编码器尾舱", "PETG (85%实心)", "3D打印 (后端板贴床0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-44.0, -49.0, 177.0, 10.0, 98.0, 12.0, "后中央承力横梁_10×12")
    pb.box_boss(-44.0, -49.0, 170.0, 10.0, 12.0, 19.0, "左端M4三明治锁紧块")
    pb.box_boss(-44.0,  37.0, 170.0, 10.0, 12.0, 19.0, "右端M4三明治锁紧块")
    pb.box_boss(-42.0, -14.0, FLY_BEAM_TOP, 7.0, 28.0, FLY_MOTOR_Z + 15.0 - FLY_BEAM_TOP, "后6900轴承座凸台")
    pb.ring_boss("X", 0.0, FLY_MOTOR_Z, -95.0, 45.0, 39.0, 51.0, "M6C12同心弧形摇篮壳_R39_R45")
    pb.box_cut(-96.0, -46.0, FLY_MOTOR_Z + 4.0, 53.0, 92.0, 50.0, "摇篮上半开口切除")
    pb.cyl_boss("X", 0.0, FLY_MOTOR_Z, -95.0, 45.0, 5.0, "M6C12弧形后端安装板")
    pb.box_boss(-95.0, -45.0, FLY_MOTOR_Z, 5.0, 90.0, 24.0, "后端安装板上沿补齐")
    pb.box_cut(-96.0, -46.0, 224.0, 7.0, 92.0, 30.0, "后端板顶面Z224齐平切除")
    pb.box_boss(-105.0, -14.0, FLY_MOTOR_Z - 14.0, 10.0, 28.0, 28.0, "封闭式磁编码器防护尾舱")
    pb.box_cut(-105.5, -11.0, FLY_MOTOR_Z - 11.0, 10.5, 22.0, 22.0, "编码器PCB与磁铁内腔")
    pb.box_cut(-103.5, -4.0, FLY_MOTOR_Z + 10.0, 7.5, 8.0, 5.0, "顶部SPI信号线穿出槽")
    sk = pb.sketch("X")
    sk.circle(0.0, FLY_MOTOR_Z, 8.0)
    for py, pz in bolt_pts(0.0, FLY_MOTOR_Z, 32.0, 4):
        sk.circle(py, pz, 2.2)
    pb.cut(-96.0, 7.0, "M6C12中心轴孔与4×M4安装孔")
    pb.cyl_cut("X", 0.0, FLY_MOTOR_Z, -43.0, 11.0, 9.0, "后6900轴承孔_Ø22")
    pb.cyl_cut("Y", 0.0, WHEEL_Z, -32.0, WHEEL_R + 8.0, 64.0, "轮胎R95.5同心安全余量切除")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(-39.0, bz, 2.8)
    pb.cut(-49.5, 7.0, "左端M4热熔螺母底孔")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(-39.0, bz, 2.8)
    pb.cut(42.5, 7.0, "右端M4热熔螺母底孔")
    pb.set_color("#e67538")
    pb.set_props("MF-018", "M2 后跨桥与弧形 M6C12 摇篮 (含编码器尾舱)", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_m2)

    # Encoder dust cap
    p_ecap = reg("MF-018b", "M2_编码器防尘尾盖", "PETG", "3D打印 (平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-107.0, -14.0, FLY_MOTOR_Z - 14.0, 2.0, 28.0, 28.0, "编码器防尘尾盖主体")
    pb.set_color("#4d7088")
    pb.set_props("MF-018b", "M2 编码器防尘尾盖", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_ecap)

    # M3 Front Crossbar + Deep-Web Drive-Shaft Bridge + Front 6900 Bearing Block
    p_m3 = reg("MF-019", "M3_前跨桥与主动轴龙门总成", "PETG (85%实心)", "3D打印 (平放)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(25.0, -49.0, 177.0, 7.0, 98.0, 12.0, "前中央承力横梁_7×12")
    pb.box_boss(25.0, -49.0, 170.0, 7.0, 12.0, 19.0, "左端M4三明治锁紧块")
    pb.box_boss(25.0,  37.0, 170.0, 7.0, 12.0, 19.0, "右端M4三明治锁紧块")
    pb.box_boss(32.0, -14.0, 166.0, 53.0, 28.0, 18.0, "前伸加厚深腹梁_28×18")
    pb.box_boss(78.0, -14.0, 184.0, 7.0, 28.0, FLY_MOTOR_Z + 15.0 - 184.0, "前6900轴承座凸台")
    pb.cyl_cut("X", 0.0, FLY_MOTOR_Z, 77.0, 11.0, 9.0, "前6900轴承孔_Ø22")
    pb.cyl_cut("Y", 0.0, WHEEL_Z, -32.0, WHEEL_R + 8.0, 64.0, "轮胎R95.5同心安全余量切除")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(28.5, bz, 2.8)
    pb.cut(-49.5, 7.0, "左端M4热熔螺母底孔")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(28.5, bz, 2.8)
    pb.cut(42.5, 7.0, "右端M4热熔螺母底孔")
    pb.set_color("#2eb88a")
    pb.set_props("MF-019", "M3 前跨桥与主动轴龙门总成", "PETG", "3D打印", sub)
    pb.save_and_close(p_m3)

    # Item 6: M4 Thickened Flywheel Outer Brackets with 1.4 mm locating boss + 2x M4 sandwich bolt holes!
    p_m4 = reg("MF-020", "M4_飞轮外伸加厚托架_10×11_带定位止口", "PETG (85%实心)", "3D打印 (平放0支撑)", sub, 4)
    pb = ctx.new_part()
    pb.box_boss(0.0, 0.0, LOWER_TOP - 11.0, 10.0, 61.0, 11.0, "11mm加厚底梁")
    pb.box_boss(0.0, 0.0, LOWER_TOP, 10.0, 8.0, FLY_BEAM_TOP - LOWER_TOP, "阶梯立壁贴合叉臂")
    pb.box_boss(3.1, -1.4, 178.1, 3.8, 1.4, 2.8, "1.4mm抗剪定位凸键")
    sk = pb.sketch("Z")
    sk.circle(5.0, 15.0, 1.25)
    sk.circle(5.0, 55.0, 1.25)
    pb.cut(LOWER_TOP - 12.0, 13.0, "2×M3飞轮轴承座底孔")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(5.0, bz, 2.15)
    pb.cut(-2.0, 11.0, "2×M4三明治贯通螺栓孔")
    sk = pb.sketch("Y")
    for bz in (174.5, 184.5):
        sk.circle(5.0, bz, 3.7)
    pb.cut(4.4, 3.7, "2×Ø7.4沉头让位孔")
    pb.set_color("#e0b833")
    pb.set_props("MF-020", "M4 飞轮外伸加厚托架 (带定位止口与沉头M4孔)", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_m4)

    # 8x M4x16 flush-counterbored sandwich socket-head bolts (M4 brackets + M1 forks + M2/M3 bridges)
    p_m4_16 = reg("MF-020b", "M4×16_沉头三明治贯通螺钉", "304 不锈钢", "外购标准件", sub, 8)
    pb = ctx.new_part()
    pb.cyl_boss("Y", 0.0, 0.0, -16.0, 2.0, 16.0, "M4×16螺杆")
    pb.cyl_boss("Y", 0.0, 0.0, 0.0, 3.5, 3.5, "内六角圆柱头")
    pb.set_color("#8296a2")
    pb.set_props("MF-020b", "M4×16 内六角沉头三明治贯通螺钉 DIN 912", "304 不锈钢", "外购标准件", sub)
    pb.save_and_close(p_m4_16)

    # M5 Integrated DD9015 Sliding Tensioner Motor Mount
    p_m5 = reg("MF-021", "M5_DD9015一体化滑动电机座", "PETG (85%实心)", "3D打印 (背面贴床0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.sketch("Y").polygon([
        (-50, DRIVE_Z - 47), (50, DRIVE_Z - 47), (50, DRIVE_Z + 26),
        (35, DRIVE_Z + 41), (-50, DRIVE_Z + 41),
    ])
    pb.extrude(15.0, 6.0, "电机安装主板_6mm")
    pb.box_boss(-49.0, 21.0, DRIVE_Z - 29.75, 8.0, 28.0, 18.0, "后支承连接肋")
    pb.box_boss(41.0, 21.0, DRIVE_Z - 29.75, 8.0, 28.0, 18.0, "前支承连接肋")
    sk = pb.sketch("Y")
    sk.circle(0.0, DRIVE_Z, 26.0)
    for px, pz in bolt_pts(0.0, DRIVE_Z, 80.0, 4):
        sk.circle(px, pz, 2.25)
    pb.cut(14.0, 8.0, "电机中心避让孔与4×M4安装孔")
    sk = pb.sketch("Y")
    sk.circle(-45.0, DRIVE_Z - 20.75, 2.25)
    sk.circle(45.0, DRIVE_Z - 20.75, 2.25)
    pb.cut(14.0, 36.0, "2×M4滑动张紧贯通孔")
    pb.set_color("#ad6bd6")
    pb.set_props("MF-021", "M5 DD9015 一体化滑动电机座", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_m5)

    # M6 Monocoque Avionics Ring-Frame (100% native feature tree!)
    p_m6 = reg("MF-022", "M6_一体化承载式电子舱环框", "PETG (85%实心)", "3D打印 (倒扣Z308贴床0支撑)", sub, 1)
    pb = ctx.new_part()
    prof = [
        (-90, 231), (-82, 224), (-51, 224), (-34, 239), (34, 239),
        (51, 224), (82, 224), (90, 231), (90, CABIN_BOTTOM), (-90, CABIN_BOTTOM),
    ]
    pb.sketch("Y").polygon(prof)
    pb.extrude(-77.0, 3.5, "左承载侧壁_3.5mm")
    pb.sketch("Y").polygon(prof)
    pb.extrude(73.5, 3.5, "右承载侧壁_3.5mm")
    pb.box_boss(87.0, -77.0, 231.0, 3.0, 154.0, CABIN_BOTTOM - 231.0, "前承载端壁_3.0mm")
    pb.box_boss(-90.0, -77.0, 231.0, 2.8, 154.0, CABIN_BOTTOM - 231.0, "后承载端壁_2.8mm")
    pb.box_boss(-90.0, -77.0, 300.0, 180.0, 10.0, 8.0, "左顶沿8mm闭口箱梁")
    pb.box_boss(-90.0, 67.0, 300.0, 180.0, 10.0, 8.0, "右顶沿8mm闭口箱梁")
    pb.box_boss(84.5, -77.0, 300.0, 5.5, 154.0, 8.0, "前顶沿8mm箱梁")
    pb.box_boss(-90.0, -77.0, 300.0, 10.0, 154.0, 8.0, "后顶沿8mm箱梁")
    pb.box_boss(-56.0, -77.0, SHELL_SEAM, 7.0, 154.0, 6.0, "后叉臂定位跨梁(内移4mm)")
    pb.box_boss(49.0, -77.0, SHELL_SEAM, 7.0, 154.0, 6.0, "前叉臂定位跨梁(内移4mm)")
    pb.box_boss(-22.0, -77.0, 284.5, 44.0, 21.95, 23.5, "左磁座直连叉臂抗扭箱桥")
    pb.box_boss(-22.0, 55.05, 284.5, 44.0, 21.95, 23.5, "右磁座直连叉臂抗扭箱桥")
    pb.box_boss(84.5, -22.0, 283.0, 5.5, 44.0, 25.0, "前磁座加厚锚座")
    pb.box_boss(-90.0, -22.0, 283.0, 10.0, 44.0, 25.0, "后磁座加厚锚座")
    for ly in (-45.0, 39.0):
        pb.box_boss(56.0, ly, 284.5, 31.0, 6.0, 23.5, f"前纵肋_{'左' if ly<0 else '右'}")
        pb.box_boss(-87.2, ly, 284.5, 31.2, 6.0, 23.5, f"后纵肋_{'左' if ly<0 else '右'}")
    for sy, lbl in ((-49.0, "左"), (44.2, "右")):
        pb.box_boss(61.2, sy, 221.0, 25.8, 4.8, 4.3, f"{lbl}电池滑槽前段下导轨")
        pb.box_boss(61.2, sy, 228.7, 25.8, 4.8, 3.3, f"{lbl}电池滑槽前段上导轨")
        pb.box_boss(84.0, sy, 228.7, 3.0, 4.8, 55.8, f"{lbl}电池滑槽前壁立肋")
    pb.box_cut(86.5, -44.5, 225.0, 4.0, 89.0, 55.0, "前电池快换抽屉贯通口切除")
    sk = pb.sketch("X")
    sk.rect(-22.0, 231.0, 44.0, 7.0)
    for vz in (248, 255, 262, 269, 276):
        sk.rect(-29.0, vz, 58.0, 2.6)
    pb.cut(-91.0, 4.5, "后散热格栅与走线豁口切除")
    sk = pb.sketch("Z")
    for tx in (-52.5, 52.5):
        for ty in (-40, 40):
            sk.circle(tx, ty, 2.1)
    for tx in (-82, 82):
        for ty in (-70, 70):
            sk.circle(tx, ty, 2.2)
    pb.cut(299.0, 10.0, "顶面舱体M4安装孔切除")
    # 4-way dock M4 holes + heat-set insert pockets + center wire ports
    sk = pb.sketch("X")
    for dy in (-14.5, 14.5):
        for dz in (289.0, 301.5):
            sk.circle(dy, dz, 2.15)
    sk.circle(0.0, DOCK_Z, 4.25)
    pb.cut(-91.0, 12.0, "后磁座M4与过线孔切除")
    sk = pb.sketch("X")
    for dy in (-14.5, 14.5):
        for dz in (289.0, 301.5):
            sk.circle(dy, dz, 2.15)
    sk.circle(0.0, DOCK_Z, 4.25)
    pb.cut(83.5, 7.5, "前磁座M4与过线孔切除")
    sk = pb.sketch("Y")
    for dx in (-14.5, 14.5):
        for dz in (289.0, 301.5):
            sk.circle(dx, dz, 2.15)
    sk.circle(0.0, DOCK_Z, 4.25)
    pb.cut(-78.0, 24.0, "左磁座M4与过线孔切除")
    sk = pb.sketch("Y")
    for dx in (-14.5, 14.5):
        for dz in (289.0, 301.5):
            sk.circle(dx, dz, 2.15)
    sk.circle(0.0, DOCK_Z, 4.25)
    pb.cut(54.0, 24.0, "右磁座M4与过线孔切除")
    pb.box_cut(-4.5, 59.0, 284.0, 9.0, 9.0, 12.0, "右磁座下穿线槽")
    pb.box_cut(-4.5, -68.0, 284.0, 9.0, 9.0, 12.0, "左磁座下穿线槽")
    pb.set_color("#579eb8")
    pb.set_props("MF-022", "M6 一体化承载式电子舱环框", "PETG", "3D打印 (倒扣0支撑)", sub)
    pb.save_and_close(p_m6)

    # Item 1: L-shaped quick-swap slide-rail battery drawer (replaces old flat cover + tray!)
    p_bcover = reg("MF-023", "M7_L型滑槽快换电池抽屉", "PETG (85%实心)", "3D打印 (底面平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(50.2, -43.8, 225.5, 37.0, 87.6, 3.0, "抽屉3mm承力底板")
    pb.box_boss(50.5, -48.0, 225.5, 36.3, 4.2, 3.0, "左侧U型滑轨舌片")
    pb.box_boss(50.5,  43.8, 225.5, 36.3, 4.2, 3.0, "右侧U型滑轨舌片")
    pb.box_boss(50.2, -39.2, 228.5, 36.3, 2.0, 2.5, "左电池限位条")
    pb.box_boss(50.2,  37.2, 228.5, 36.3, 2.0, 2.5, "右电池限位条")
    pb.box_boss(50.2, -38.0, 228.5, 1.2, 76.0, 16.0, "后端防滑挡板")
    pb.box_boss(87.2, -44.1, 225.5, 2.8, 88.2, 54.1, "一体齐平前盖面板")
    sk = pb.sketch("Z")
    sk.rect(58.0, -41.5, 20.0, 3.0)
    sk.rect(58.0,  38.5, 20.0, 3.0)
    pb.cut(224.5, 5.0, "2×电池魔术贴绑带槽")
    pb.set_color("#3d6a82")
    pb.set_props("MF-023", "M7 L型滑槽快换电池抽屉 (含绑带槽)", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_bcover)

    # Wheel driver pulley outer support
    p_wout = reg("MF-024", "滚动主动轮外支承", "PETG (85%实心)", "3D打印 (平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-24.0, -49.0, DRIVE_Z - 15.0, 48.0, 8.0, 30.0, "外支承主体")
    sk = pb.sketch("Y")
    sk.circle(0.0, DRIVE_Z, 11.0)
    sk.circle(-18.0, DRIVE_Z, 2.25)
    sk.circle(18.0, DRIVE_Z, 2.25)
    pb.cut(-50.0, 10.0, "6900轴承孔与2×M4张紧孔")
    pb.set_color("#476783")
    pb.set_props("MF-024", "滚动主动轮外支承", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_wout)

    # Adjustable Flywheel Bearing Block (4x instanced!)
    p_flyblk = reg("MF-025", "飞轮可调轴承座_横向张紧槽", "PETG (85%实心)", "3D打印 (平放0支撑)", sub, 4)
    pb = ctx.new_part()
    # Local frame: X in [0, 7], Y centered at 0, Z from LOWER_TOP (170) to FLY_Z+15 (201.6)
    pb.box_boss(0.0, -14.0, LOWER_TOP, 7.0, 28.0, FLY_Z + 15.0 - LOWER_TOP, "轴承座立柱")
    pb.box_boss(0.0, -25.0, LOWER_TOP, 7.0, 50.0, 4.0, "横向张紧底座")
    pb.cyl_cut("X", 0.0, FLY_Z, -1.0, 11.0, 9.0, "Ø22_608轴承孔")
    sk = pb.sketch("Z")
    sk.slot_b(3.5, -20.0, 1.75, 7.5)
    sk.slot_b(3.5, 20.0, 1.75, 7.5)
    pb.cut(LOWER_TOP - 1.0, 6.0, "±2mm皮带张紧长圆槽")
    pb.set_color("#556268")
    pb.set_props("MF-025", "飞轮可调轴承座 (含±2mm张紧槽)", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_flyblk)

    asm = ctx.new_assembly()
    asm.add(p_m1["左"])
    asm.add(p_m1["右"])
    asm.add(p_m2)
    asm.add(p_ecap)
    asm.add(p_m3)
    asm.add(p_m5)
    asm.add(p_m6)
    asm.add(p_bcover)
    asm.add(p_wout)
    # 4x M4 Flywheel outer brackets (aligned to X=-39.0 and X=+28.5 bolt centers!)
    asm.add(p_m4, -44.0, 55.0, 0.0, 0.0)
    asm.add(p_m4,  23.5, 55.0, 0.0, 0.0)
    asm.add(p_m4, -34.0, -55.0, 0.0, 180.0)
    asm.add(p_m4,  33.5, -55.0, 0.0, 180.0)
    # 8x M4x16 flush-counterbored sandwich bolts clamping M4 brackets + M1 forks + M2/M3 bridges
    for bx in (-39.0, 28.5):
        for bz in (174.5, 184.5):
            asm.add(p_m4_16, bx,  59.5, bz,   0.0)
            asm.add(p_m4_16, bx, -59.5, bz, 180.0)
    # 4x Adjustable flywheel bearing blocks
    for fx in (-42.0, 25.0):
        for fy in (-FLY_OFFSET, FLY_OFFSET):
            asm.add(p_flyblk, fx, fy, 0.0, 0.0)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A04: Dual Flywheels & Anti-Slide Shaft Assembly
# =============================================================================
def build_a04(ctx: SWContext) -> Path:
    sub = "A04_双飞轮与防窜动轴系"
    print(f"Building {sub}...", flush=True)

    # 1. Left & Right Ø8 Flywheel Shafts
    p_sh_l = reg("MF-026", "左Ø8_飞轮光轴_L112", "45# 镀铬光轴", "定尺切料+铣扁", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, -54.0, 4.0, 112.0, "Ø8×112飞轮光轴")
    pb.set_color("#acbdc8")
    pb.set_props("MF-026", "左 Ø8 飞轮光轴 L112", "45# 钢", "定尺切料", sub)
    pb.save_and_close(p_sh_l)

    p_sh_r = reg("MF-027", "右Ø8_飞轮光轴_L134", "45# 镀铬光轴", "定尺切料+铣扁", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, -54.0, 4.0, 134.0, "Ø8×134飞轮光轴")
    pb.set_color("#acbdc8")
    pb.set_props("MF-027", "右 Ø8 飞轮光轴 L134", "45# 钢", "定尺切料", sub)
    pb.save_and_close(p_sh_r)

    # 2. Ø100 Three-Spoke Inertia Flywheel Disc (2x)
    p_disc = reg("MF-028", "Ø100×Ø8_三辐条惯性飞轮盘", "不锈钢/合金钢", "外购成品件 (220g总成)", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, 50.0, 4.0, 5.0, "Ø100×5惯性轮盘基体")
    # 3 lightening windows (circles approximating 3-spoke cutouts cleanly in native sketch)
    sk = pb.sketch("X")
    for i in range(3):
        ang = math.pi / 2 + math.tau * i / 3
        sk.circle(21.5 * math.cos(ang), 21.5 * math.sin(ang), 8.2)
        sk.circle(40.0 * math.cos(ang), 40.0 * math.sin(ang), 1.35)
    for px, pz in bolt_pts(0, 0, 21.0, 4, 0.12):
        sk.circle(px, pz, 1.45)
    pb.cut(-1.0, 7.0, "三辐减重孔与4×M3轮毂孔")
    pb.set_color("#e1e3dd")
    pb.set_props("MF-028", "Ø100×Ø8 三辐条惯性飞轮盘", "合金钢", "外购成品件", sub)
    pb.save_and_close(p_disc)

    # 3. Flywheel Hub with 2x M3 radial set-screw bores (2x)
    p_fhub = reg("MF-029", "飞轮轮毂_含2×M3紧定孔", "黄铜/钢", "外购成品件", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 5.0, 14.0, 4.0, 3.5, "轮毂大法兰")
    pb.ring_boss("X", 0.0, 0.0, 8.5, 7.8, 4.0, 3.5, "轮毂紧定凸台")
    sk = pb.sketch("X")
    for px, pz in bolt_pts(0, 0, 21.0, 4, 0.12):
        sk.circle(px, pz, 1.45)
    pb.cut(4.5, 4.5, "4×M3轮盘螺钉孔")
    pb.cyl_cut("Z", 10.25, 0.0, 3.9, 1.55, 4.5, "径向M3紧定螺孔_Z")
    pb.cyl_cut("Y", 10.25, 0.0, 3.9, 1.55, 4.5, "径向M3紧定螺孔_Y")
    pb.set_color("#b09462")
    pb.set_props("MF-029", "飞轮轮毂 (含2×M3顶丝孔)", "黄铜/钢", "外购成品件", sub)
    pb.save_and_close(p_fhub)

    # 4. MSP-8-F Clamping Collar (6x total: 4 bearing clamp + 2 flywheel anti-slide!)
    p_msp8 = reg("MF-030", "MSP-8-F_Ø8双片夹紧轴环", "碳钢发黑", "外购标准件", sub, 6)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, 9.0, 4.0, 9.0, "Ø8夹紧轴环")
    pb.set_color("#495968")
    pb.set_props("MF-030", "MSP-8-F Ø8 双片夹紧轴环", "碳钢", "外购标准件", sub)
    pb.save_and_close(p_msp8)

    # 5. Front L8 Anti-Slide Spacer (2x)
    p_fl8 = reg("MF-031", "Ø8飞轮前侧定位隔套_L8", "6061 铝合金", "车削标准件", sub, 2)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, 7.0, 4.0, 8.0, "L8定位隔套")
    pb.set_color("#8da3b2")
    pb.set_props("MF-031", "Ø8 飞轮前侧轴向定位隔套 L8", "6061 铝合金", "车削", sub)
    pb.save_and_close(p_fl8)

    # 6. 608-2RS Bearing (4x)
    p_608 = reg("MF-032", "608-2RS_深沟球轴承", "轴承钢 GCr15", "外购标准件", sub, 4)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, 11.0, 8.4, 7.0, "外圈")
    pb.ring_boss("X", 0.0, 0.0, 0.0, 6.1, 4.0, 7.0, "内圈", merge=False)
    pb.ring_boss("X", 0.0, 0.0, 1.4, 8.4, 6.1, 4.2, "密封防尘盖", merge=False)
    pb.set_color("#697f91")
    pb.set_props("MF-032", "608-2RS 深沟球轴承 Ø8×Ø22×7", "轴承钢", "外购标准件", sub)
    pb.save_and_close(p_608)

    asm = ctx.new_assembly()
    asm.add(p_sh_l, 0.0, -FLY_OFFSET, FLY_Z)
    asm.add(p_sh_r, 0.0,  FLY_OFFSET, FLY_Z)
    for fy in (-FLY_OFFSET, FLY_OFFSET):
        asm.add(p_disc, base.FLY_DISC_X, fy, FLY_Z)
        asm.add(p_fhub, base.FLY_DISC_X, fy, FLY_Z)
        asm.add(p_msp8, -52.0, fy, FLY_Z)
        asm.add(p_msp8, -34.0, fy, FLY_Z)
        asm.add(p_msp8,  -4.0, fy, FLY_Z)  # Rear anti-slide clamp right behind flywheel disc!
        asm.add(p_fl8,   17.0, fy, FLY_Z)  # Front L8 spacer to 608 bearing!
        asm.add(p_608,  -42.0, fy, FLY_Z)
        asm.add(p_608,   25.0, fy, FLY_Z)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A05: MAD M6C12 & Flywheel Belt Drive
# =============================================================================
def build_a05(ctx: SWContext, p_6900: Path) -> Path:
    sub = "A05_M6C12与飞轮传动"
    print(f"Building {sub}...", flush=True)

    # 1. MAD M6C12 EEE 150KV Motor
    p_m6 = reg("MF-033", "MAD_M6C12_150KV_外转子电机", "铝合金/磁钢", "外购标准件 (257g)", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, 0.0, 36.0, 33.4, "Ø72×33.4外转子电机主体")
    sk = pb.sketch("X")
    for py, pz in bolt_pts(0, 0, 32.0, 4):
        sk.circle(py, pz, 1.65)
    pb.cut(-0.5, 4.0, "后端定子4×M3安装孔")
    sk = pb.sketch("X")
    for py, pz in bolt_pts(0, 0, 22.0, 4):
        sk.circle(py, pz, 1.25)
    pb.cut(29.5, 4.5, "前端转子4×M2.5取力孔")
    pb.set_color("#526c86")
    pb.set_props("MF-033", "MAD M6C12 EEE 150KV 外转子电机", "铝合金/磁钢", "外购标准件", sub)
    pb.save_and_close(p_m6)

    # 2. M6C12 Front Coupling
    p_cpl = reg("MF-034", "M6C12_端面取力联轴件", "6061-T6 铝合金", "CNC 车铣", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, 0.0, 15.0, 4.6, "Ø30端面法兰")
    pb.ring_boss("X", 0.0, 0.0, 4.6, 9.0, 5.0, 9.0, "Ø10轴孔夹紧套")
    sk = pb.sketch("X")
    for py, pz in bolt_pts(0, 0, 22.0, 4):
        sk.circle(py, pz, 1.7)
    pb.cut(-0.5, 5.5, "4×M3联轴螺栓孔")
    pb.set_color("#f0a055")
    pb.set_props("MF-034", "M6C12 端面取力联轴件", "6061-T6 铝合金", "CNC 车铣", sub)
    pb.save_and_close(p_cpl)

    # 3. Shared Drive Shaft Ø10 x 139
    p_sh_m = reg("MF-035", "Ø10_飞轮主动中间轴_L139", "45# 调质钢", "车削+卡簧槽", sub, 1)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, 0.0, 5.0, 139.0, "Ø10×139主动中间轴")
    pb.set_color("#acbdc8")
    pb.set_props("MF-035", "Ø10 飞轮主动中间轴 L139", "45# 钢", "车削", sub)
    pb.save_and_close(p_sh_m)

    # 4. 20T Driver Pulley (2x)
    p_f20 = reg("MF-036", "HTD3M_20T_飞轮主动带轮", "6061 铝合金", "外购标准件", sub, 2)
    r20 = base.pitch_radius(20)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, r20, 5.0, 12.8, "20T齿圈")
    pb.ring_boss("X", 0.0, 0.0, 0.0, r20 + 1.4, 5.0, 0.9, "后挡边")
    pb.ring_boss("X", 0.0, 0.0, 11.9, r20 + 1.4, 5.0, 0.9, "前挡边")
    pb.ring_boss("X", 0.0, 0.0, 12.8, 8.0, 5.0, 7.8, "轮毂紧定凸台")
    pb.set_color("#f0a055")
    pb.set_props("MF-036", "HTD 3M 20T 飞轮主动带轮 Ø10孔", "6061 铝合金", "外购标准件", sub)
    pb.save_and_close(p_f20)

    # 5. 40T Driven Pulley (2x)
    p_f40 = reg("MF-037", "HTD3M_40T_飞轮从动带轮", "6061 铝合金", "外购标准件", sub, 2)
    r40 = base.pitch_radius(40)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, 0.0, r40, 4.0, 15.0, "40T齿圈")
    pb.ring_boss("X", 0.0, 0.0, 0.0, r40 + 1.4, 4.0, 0.9, "后挡边")
    pb.ring_boss("X", 0.0, 0.0, 14.1, r40 + 1.4, 4.0, 0.9, "前挡边")
    pb.ring_boss("X", 0.0, 0.0, 15.0, 7.0, 4.0, 8.0, "轮毂紧定凸台")
    pb.set_color("#f0a055")
    pb.set_props("MF-037", "HTD 3M 40T 飞轮从动带轮 Ø8孔", "6061 铝合金", "外购标准件", sub)
    pb.save_and_close(p_f40)

    # 6. External Encoder PCB & Magnet
    p_enc = reg("MF-038", "外置磁编码器PCB与磁铁", "FR4/钕铁硼", "外购标准件", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-101.0, -10.0, FLY_MOTOR_Z - 10.0, 2.0, 20.0, 20.0, "编码器PCB")
    pb.cyl_boss("X", 0.0, FLY_MOTOR_Z, -97.5, 3.0, 2.5, "轴端径向磁铁", merge=False)
    pb.set_color("#79b693")
    pb.set_props("MF-038", "外置磁编码器 PCB 与磁铁", "FR4/磁钢", "外购标准件", sub)
    pb.save_and_close(p_enc)

    # Item 4: Left & Right Inclined HTD 273-3M-9 Flywheel Timing Belts (native Sketch+Extrude!)
    p_belts_fly = {}
    for sign, side, pno in ((-1, "左", "MF-038b"), (1, "右", "MF-038c")):
        p_fb = reg(pno, f"HTD_273-3M-9_{side}飞轮斜置同步带", "氯丁橡胶+玻纤芯", "外购标准件", sub, 1)
        pb = ctx.new_part()
        c_dist = base.FLY_DISTANCE
        # Unit vector along center line from motor (0, FLY_MOTOR_Z) to flywheel (sign*FLY_OFFSET, FLY_Z)
        ey = sign * base.FLY_OFFSET / c_dist
        ez = (FLY_Z - FLY_MOTOR_Z) / c_dist
        # Perpendicular unit vector in YZ plane
        ny, nz = -ez, ey

        def draw_fly_belt(sk, r_drv, r_f):
            # r_f > r_drv: cos_a = (r_f - r_drv) / c_dist
            cos_a = (r_f - r_drv) / c_dist
            sin_a = math.sqrt(max(0.0, 1.0 - cos_a * cos_a))
            # Tangent points on driven pulley (at c_dist) and driver pulley (at 0)
            # In local (u, v) along (e, n):
            def pt(u, v):
                return (u * ey + v * ny, FLY_MOTOR_Z + u * ez + v * nz)
            p1_a = pt(-r_drv * cos_a,  r_drv * sin_a)
            p1_b = pt(-r_drv * cos_a, -r_drv * sin_a)
            p1_m = pt(-r_drv, 0.0)
            p2_a = pt(c_dist - r_f * cos_a,  r_f * sin_a)
            p2_b = pt(c_dist - r_f * cos_a, -r_f * sin_a)
            p2_m = pt(c_dist + r_f, 0.0)
            u1a, v1a = sk._uv(*p1_a)
            u1b, v1b = sk._uv(*p1_b)
            u1m, v1m = sk._uv(*p1_m)
            u2a, v2a = sk._uv(*p2_a)
            u2b, v2b = sk._uv(*p2_b)
            u2m, v2m = sk._uv(*p2_m)
            sk.sm.Create3PointArc(u1a, v1a, 0.0, u1b, v1b, 0.0, u1m, v1m, 0.0)
            sk.sm.CreateLine(u1b, v1b, 0.0, u2b, v2b, 0.0)
            sk.sm.Create3PointArc(u2b, v2b, 0.0, u2a, v2a, 0.0, u2m, v2m, 0.0)
            sk.sm.CreateLine(u2a, v2a, 0.0, u1a, v1a, 0.0)

        sk = pb.sketch("X")
        draw_fly_belt(sk, r20 + 1.35, r40 + 1.35)
        draw_fly_belt(sk, r20 - 0.28, r40 - 0.28)
        pb.extrude(0.0, 9.0, f"273-3M-9{side}斜置同步带拉伸")
        pb.set_color("#394654")
        pb.set_props(pno, f"HTD 273-3M-9 {side}飞轮斜置同步带", "氯丁橡胶", "外购标准件", sub)
        pb.save_and_close(p_fb)
        p_belts_fly[side] = p_fb

    # 6900 oriented along X (separate instance rotated 90 deg around Z!)
    asm = ctx.new_assembly()
    asm.add(p_m6, -90.0, 0.0, FLY_MOTOR_Z)
    asm.add(p_cpl, -56.6, 0.0, FLY_MOTOR_Z)
    asm.add(p_sh_m, -52.0, 0.0, FLY_MOTOR_Z)
    for tx in base.FLY_DRIVE_TRACKS:
        asm.add(p_f20, tx, 0.0, FLY_MOTOR_Z)
    for sign, side, tx in zip((-1, 1), ("左", "右"), base.FLY_DRIVE_TRACKS):
        stock_x = tx + (base.FLY_PULLEY_FACE - base.STOCK_PULLEY_FACE) / 2
        asm.add(p_f40, stock_x, sign * FLY_OFFSET, FLY_Z)
        belt_x = tx + (base.FLY_PULLEY_FACE - base.BELT_WIDTH) / 2
        asm.add(p_belts_fly[side], belt_x, 0.0, 0.0)
    asm.add(p_6900, -36.0, 0.0, FLY_MOTOR_Z, yaw_deg=90.0)
    asm.add(p_6900,  84.0, 0.0, FLY_MOTOR_Z, yaw_deg=90.0)
    asm.add(p_enc)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A06: Electronics Bay & 4-Ch MOSFET Driver Board
# =============================================================================
def build_a06(ctx: SWContext) -> Path:
    sub = "A06_电子舱与MOS驱动总成"
    print(f"Building {sub}...", flush=True)

    p_batt = reg("MF-040", "Tattu_6S_1300mAh_动力电池", "锂聚合物电池", "外购标准件 (225g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(51.5, -37.0, 231.0, 35.0, 74.0, 45.0, "6S电池包络")
    pb.set_color("#755d9e")
    pb.set_props("MF-040", "Tattu FunFly 6S 1300mAh 电池", "LiPo", "外购标准件", sub)
    pb.save_and_close(p_batt)

    p_buck = reg("MF-041", "降压与USB-CAN模块占位", "电子模块", "外购标准件 (45g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(54.0, -32.0, 279.0, 30.0, 64.0, 21.0, "降压与CAN模块包络")
    pb.set_color("#519786")
    pb.set_props("MF-041", "降压、USB-CAN 与线束模块", "电子模块", "外购标准件", sub)
    pb.save_and_close(p_buck)

    p_pi = reg("MF-042", "Raspberry_Pi_5_与主动散热总成", "FR4/铝合金", "外购标准件 (70g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-42.5, 27.0, 247.0, 85.0, 1.8, 56.0, "Pi5主板PCB")
    pb.box_boss(-39.0, 28.8, 255.0, 76.0, 17.2, 38.0, "主动散热器与接口包络")
    for px in (-39.0, 19.0):
        for pz in (250.5, 299.5):
            pb.ring_boss("Y", px, pz, 28.8, 2.35, 1.35, 20.2, f"M2.5支柱_{int(px)}_{int(pz)}")
    pb.set_color("#459570")
    pb.set_props("MF-042", "Raspberry Pi 5 与主动散热器", "FR4/铝", "外购标准件", sub)
    pb.save_and_close(p_pi)

    p_rtray = reg("MF-043", "后舱设备底托", "PETG", "3D打印 (平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-87.0, -38.0, 243.0, 36.0, 76.0, 2.0, "后舱底托板")
    pb.set_color("#547b92")
    pb.set_props("MF-043", "后舱设备底托", "PETG", "3D打印", sub)
    pb.save_and_close(p_rtray)

    p_odrv = reg("MF-044", "ODrive_S1_电机驱动器", "FR4/铝合金", "外购标准件 (75g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-76.0, -33.0, 247.0, 17.0, 66.0, 50.0, "ODriveS1与散热片包络")
    pb.set_color("#337c6f")
    pb.set_props("MF-044", "ODrive S1 电机驱动器", "FR4/铝", "外购标准件", sub)
    pb.save_and_close(p_odrv)

    p_imu = reg("MF-045", "IMU_惯导传感器模块", "FR4", "外购标准件 (5g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-87.0, -11.0, 250.0, 9.0, 22.0, 12.0, "IMU模块包络")
    pb.set_color("#77b895")
    pb.set_props("MF-045", "IMU 惯导传感器模块", "FR4", "外购标准件", sub)
    pb.save_and_close(p_imu)

    p_mos = reg("MF-046", "4路光耦隔离MOS电磁铁驱动板", "FR4/铜柱", "外购标准件 (28g)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(-33.0, 58.0, 242.0, 66.0, 1.6, 42.0, "MOS驱动板PCB_66×42")
    pb.box_boss(-31.0, 59.6, 244.0, 62.0, 11.5, 38.0, "接线端子与光耦包络")
    for sx in (-29.0, 29.0):
        for sz in (246.0, 280.0):
            pb.cyl_boss("Y", sx, sz, 55.0, 2.75, 3.0, f"M3隔离柱_{int(sx)}_{int(sz)}")
    pb.set_color("#2e7d5b")
    pb.set_props("MF-046", "4路光耦隔离 MOS 电磁铁驱动板", "FR4/铜", "外购标准件", sub)
    pb.save_and_close(p_mos)

    asm = ctx.new_assembly()
    for p in (p_batt, p_buck, p_pi, p_rtray, p_odrv, p_imu, p_mos):
        asm.add(p)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A07: Flat-Top Load-Bearing Cabin & Front Hatch Door
# =============================================================================
def build_a07(ctx: SWContext) -> Path:
    sub = "A07_齐平载荷顶机身与前门"
    print(f"Building {sub}...", flush=True)

    p_floor = reg("MF-047", "圆角储物底板", "PETG (85%实心)", "3D打印 (平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.sketch("Z").rounded_rect(0.0, 0.0, 90.0, 77.0, 12.0)
    pb.extrude(CABIN_BOTTOM, CABIN_FLOOR - CABIN_BOTTOM, "圆角底板_4mm")
    sk = pb.sketch("Z")
    for tx in (-52.5, 52.5):
        for ty in (-40, 40):
            sk.circle(tx, ty, 2.75)
    for tx in (-82, 82):
        for ty in (-70, 70):
            sk.circle(tx, ty, 2.25)
    pb.cut(CABIN_BOTTOM - 0.5, 5.0, "8×底部安装过孔")
    pb.set_color("#507d91")
    pb.set_props("MF-047", "圆角储物底板", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_floor)

    p_roof = reg("MF-048", "齐平承力顶机身_快拆载荷沉槽", "PETG (85%实心)", "3D打印 (平放)", sub, 1)
    pb = ctx.new_part()
    pb.sketch("Z").rounded_rect(0.0, 0.0, 90.0, 77.0, 12.0)
    pb.extrude(CABIN_FLOOR, ROOF_TOP - CABIN_FLOOR, "圆角机身外轮廓拉伸")
    pb.sketch("Z").rounded_rect(0.0, 0.0, 87.5, 74.5, 9.5)
    pb.cut(CABIN_FLOOR - 1.0, ROOF_TOP - 6.0 - (CABIN_FLOOR - 1.0), "内部中空储物舱切除")
    pb.box_cut(86.9, -63.0, 313.0, 4.0, 126.0, 81.0, "前储物舱门开口切除")
    pb.sketch("Z").rounded_rect(0.0, 0.0, 72.0, 59.0, 8.0)
    pb.cut(ROOF_TOP - 2.5, 3.5, "顶部144×118×2.5快拆载荷沉槽")
    # 4 corner dowel bosses + 4 lower M4 pads + front door fastener bosses
    sk = pb.sketch("Z")
    for dx in (-64.0, 64.0):
        for dy in (-50.0, 50.0):
            sk.circle(dx, dy, 6.0)
    pb.extrude(ROOF_TOP - 6.8, 4.3, "4×定位销加强凸台")
    sk = pb.sketch("Z")
    for dx in (-82.0, 82.0):
        for dy in (-70.0, 70.0):
            sk.ring(dx, dy, 4.2, 2.25)
    pb.extrude(312.0, 9.0, "4×底角M4安装凸台")
    sk = pb.sketch("Z")
    for dx in (-64.0, 64.0):
        for dy in (-50.0, 50.0):
            sk.circle(dx, dy, 3.1)
    for dx in (-82.0, 82.0):
        for dy in (-70.0, 70.0):
            sk.circle(dx, dy, 2.1)
    pb.cut(ROOF_TOP - 8.0, 9.0, "4×Ø6.2定位销孔与4×M4顶孔")
    pb.set_color("#5e8da1")
    pb.set_props("MF-048", "齐平承力顶机身 (144×118快拆载荷沉槽)", "PETG", "3D打印", sub)
    pb.save_and_close(p_roof)

    p_door = reg("MF-049", "齐平储物舱门_内嵌指槽", "PETG", "3D打印 (平放0支撑)", sub, 1)
    pb = ctx.new_part()
    pb.box_boss(87.75, -62.7, 313.3, 2.25, 125.4, 80.4, "前舱门主板")
    sk = pb.sketch("X")
    sk.slot_a(0.0, 370.0, 4.0, 28.0)
    for dy in (-60.4, 60.4):
        for dz in (325.0, 382.0):
            sk.circle(dy, dz, 1.7)
    pb.cut(87.0, 3.5, "内嵌拉手槽与4×M3门锁孔")
    pb.set_color("#58869a")
    pb.set_props("MF-049", "齐平储物舱门 (内嵌指槽)", "PETG", "3D打印 (0支撑)", sub)
    pb.save_and_close(p_door)

    p_m4_20 = reg("MF-050", "M4×20_内六角贯通螺钉", "304 不锈钢", "外购标准件", sub, 4)
    pb = ctx.new_part()
    pb.cyl_boss("Z", 0.0, 0.0, 0.0, 2.0, 20.0, "M4×20螺杆")
    pb.cyl_boss("Z", 0.0, 0.0, -3.0, 3.4, 3.0, "内六角螺钉头")
    pb.set_color("#8393a1")
    pb.set_props("MF-050", "M4×20 内六角贯通螺钉 DIN 912", "304 不锈钢", "外购标准件", sub)
    pb.save_and_close(p_m4_20)

    asm = ctx.new_assembly()
    asm.add(p_floor)
    asm.add(p_roof)
    asm.add(p_door)
    for tx in (-82.0, 82.0):
        for ty in (-70.0, 70.0):
            asm.add(p_m4_20, tx, ty, 301.0)
    return asm.save_and_close(SUBASM_DIR / f"{sub}.SLDASM")


# =============================================================================
# A08 & A09: 4-Way Closed-Box Magnetic Docks & Rear Articulated Magnetic Head
# =============================================================================
def build_a08_a09(ctx: SWContext) -> tuple[Path, Path]:
    sub8 = "A08_前左右闭口磁吸对接总成"
    sub9 = "A09_后摆动磁头总成"
    print(f"Building {sub8} & {sub9}...", flush=True)

    # Shared P34/18 Electromagnet (4x) — local frame: rear mount face at X=0, pole face at X=18, centered Y=0, Z=0
    p_mag = reg("MF-051", "P34-18_24V吸盘电磁铁", "电工纯铁/漆包线", "外购标准件 (83g)", sub8, 4)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, 0.0, MAGNET_R, MAGNET_DEPTH, "Ø34×18电磁铁本体")
    pb.cyl_cut("X", 0.0, 0.0, -0.5, 2.05, 7.0, "背面M4安装螺纹盲孔")
    pb.set_color("#4a555e")
    pb.set_props("MF-051", "P34/18 DC24V 吸盘电磁铁 (Ø34×18)", "纯铁/铜线", "外购标准件", sub8)
    pb.save_and_close(p_mag)

    # Shared Hermaphroditic Anti-Shear Collar with 45-deg self-aligning funnel (Front & Rear docks, 2x)
    # Local frame: magnet rear face at X=0, magnetic face at X=18, centered Y=0, Z=0 (so Z_top_trim = 313.7-295 = +18.7)
    p_col = reg("MF-052", "磁座公母同构抗剪止口_大喇叭口", "PETG (85%实心)", "3D打印 (平放0支撑)", sub8, 2)
    pb = ctx.new_part()
    c_x0 = MAGNET_DEPTH - SHEAR_COLLAR_LEN  # -3.0 mm
    pb.ring_boss("X", 0.0, 0.0, c_x0, SHEAR_COLLAR_OD, MAGNET_R + 0.15, SHEAR_COLLAR_LEN - 0.4, "主体防剪套环")
    pb.ring_boss("X", 0.0, 0.0, c_x0, SHEAR_COLLAR_OD, 15.7, 2.8, "后端3mm防脱套筒")
    pb.box_boss(c_x0, -2.5, -16.0, 2.8, 5.0, 2.5, "底部止转键")
    ear_len = 13.0
    ear_x0 = MAGNET_DEPTH - ear_len  # +5.0 mm
    ear_r = 6.2
    pb.box_boss(ear_x0, MAGNET_R - 0.5, -ear_r, ear_len - 0.4, SHEAR_EAR_Y - MAGNET_R + 0.5, 2 * ear_r, "公侧连接耳臂")
    pb.cyl_boss("X", SHEAR_EAR_Y, 0.0, ear_x0, ear_r, ear_len - 0.4, "公侧圆耳座")
    pb.box_boss(ear_x0, -SHEAR_EAR_Y, -ear_r, ear_len - 0.4, SHEAR_EAR_Y - MAGNET_R + 0.5, 2 * ear_r, "母侧连接耳臂")
    pb.cyl_boss("X", -SHEAR_EAR_Y, 0.0, ear_x0, ear_r, ear_len - 0.4, "母侧圆耳座")
    pb.cone_boss("X", SHEAR_EAR_Y, 0.0, MAGNET_DEPTH - 0.4, SHEAR_PIN_R_BASE, SHEAR_PIN_R_TIP, SHEAR_PIN_PROTRUDE + 0.4, "公侧锥形抗剪销")
    pb.cyl_cut("X", -SHEAR_EAR_Y, 0.0, MAGNET_DEPTH - SHEAR_BORE_DEPTH, SHEAR_BORE_R, SHEAR_BORE_DEPTH + 1.0, "母侧Ø5.3抗剪定位孔")
    f_depth = SHEAR_FUNNEL_R - SHEAR_BORE_R
    pb.cone_cut("X", -SHEAR_EAR_Y, 0.0, MAGNET_DEPTH - 0.4 - f_depth, SHEAR_BORE_R, SHEAR_FUNNEL_R, f_depth + 0.5, "45度大喇叭口自定心锥面")
    pb.box_cut(c_x0 - 1.0, -32.0, 18.7, SHEAR_COLLAR_LEN + 2.0, 64.0, 10.0, "顶面Z313.7削平让位")
    pb.cyl_cut("Y", c_x0 + 1.4, 0.0, -22.0, 1.6, 44.0, "2×M3径向防脱锁紧孔")
    pb.set_color("#648396")
    pb.set_props("MF-052", "前后磁座公母同构抗剪止口 (大喇叭口自定心)", "PETG", "3D打印", sub8)
    pb.save_and_close(p_col)

    # Scheme 1: Horizontal X-Through Double V-Groove Anti-Shear Collar (Left upright, Right 180-deg rolled, 2x!)
    p_col_lr = reg("MF-052b", "左右磁座水平V型通槽抗剪止口", "PETG (85%实心)", "3D打印 (左正装/右倒装180度)", sub8, 2)
    pb = ctx.new_part()
    pb.ring_boss("X", 0.0, 0.0, c_x0, SHEAR_COLLAR_OD, MAGNET_R + 0.15, SHEAR_COLLAR_LEN - 0.4, "主体防剪套环")
    pb.ring_boss("X", 0.0, 0.0, c_x0, SHEAR_COLLAR_OD, 15.7, 2.8, "后端3mm防脱套筒")
    pb.box_boss(c_x0, -2.5, -16.0, 2.8, 5.0, 2.5, "底部止转键")
    u_back = MAGNET_DEPTH - 13.0   # +5.0 mm
    u_face = MAGNET_DEPTH - 0.4    # +17.6 mm
    z_top, z_bot = 20.5, -20.5
    # Top Male V-tongue rail (Y in [-21, +21]) + tapered front/rear boat-prow nose
    pb.sketch("Y").polygon([
        (u_back, z_top - 3.5), (u_face, z_top - 3.5), (u_face, z_top - 2.4),
        (MAGNET_DEPTH + 3.0, z_top - 0.6), (MAGNET_DEPTH + 3.0, z_top + 0.6),
        (u_face, z_top + 2.4), (u_face, z_top + 3.5), (u_back, z_top + 3.5),
    ])
    pb.extrude(-21.0, 42.0, "上公V型水平滑舌导轨")
    sk = pb.sketch("Z")
    sk.polygon([(u_face, 21.0), (MAGNET_DEPTH + 3.6, 13.0), (MAGNET_DEPTH + 3.6, 22.0)])
    sk.polygon([(u_face, -21.0), (MAGNET_DEPTH + 3.6, -22.0), (MAGNET_DEPTH + 3.6, -13.0)])
    pb.cut(z_top - 4.0, 8.0, "公V滑舌前后30度导引削尖")
    # Bottom Female V-groove rail + recessed V-groove + flared front/rear entry/exit funnels
    pb.box_boss(u_back, -21.0, z_bot - 3.5, u_face - u_back, 42.0, 7.0, "下母V型导轨基座")
    pb.sketch("Y").polygon([
        (u_face + 0.6, z_bot - 2.65), (u_face, z_bot - 2.45),
        (u_face - 3.4, z_bot - 0.65), (u_face - 3.4, z_bot + 0.65),
        (u_face, z_bot + 2.45), (u_face + 0.6, z_bot + 2.65),
    ])
    pb.cut(-22.0, 44.0, "下母V型贯穿滑槽切除")
    sk = pb.sketch("X")
    for sv in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            pts = [(sv * 13.0, z_bot + sz * 2.45), (sv * 22.0, z_bot + sz * 3.60), (sv * 22.0, z_bot + sz * 2.00)]
            sk.polygon(pts)
    pb.cut(u_face - 3.5, 4.2, "母V槽前后双向导引喇叭口")
    pb.cyl_cut("X", 0.0, 0.0, -0.05, MAGNET_R + 0.15, MAGNET_DEPTH + 1.0, "电磁铁内孔让位精修")
    pb.cyl_cut("Y", c_x0 + 1.4, 0.0, -22.0, 1.6, 44.0, "2×M3径向防脱锁紧孔")
    pb.set_color("#648396")
    pb.set_props("MF-052b", "左右磁座水平V型通槽抗剪止口 (无侧移对接)", "PETG", "3D打印", sub8)
    pb.save_and_close(p_col_lr)

    # Shared M4 Flange Bolt (16x)
    p_bolt = reg("MF-053", "M4×12_连接座紧固螺钉", "304 不锈钢", "外购标准件", sub8, 16)
    pb = ctx.new_part()
    pb.cyl_boss("X", 0.0, 0.0, -4.8, 2.0, 11.8, "M4螺杆")
    pb.cyl_boss("X", 0.0, 0.0, 7.0, 3.4, 2.5, "内六角螺钉头")
    pb.set_color("#8296a2")
    pb.set_props("MF-053", "M4×12 连接座紧固螺钉", "304 不锈钢", "外购标准件", sub8)
    pb.save_and_close(p_bolt)

    # Closed-Box Magnetic Arms: Left/Right (face_station=83 -> magnet_mount=65, 2x) and Front (face_station=70 -> magnet_mount=52, 1x)
    def make_box_arm(pno: str, fname: str, face_st: float, qty: int) -> Path:
        p = reg(pno, fname, "PETG (85%实心)", "3D打印 (侧放层纹顺悬臂0支撑)", sub8, qty)
        mm = face_st - MAGNET_DEPTH
        pb = ctx.new_part()
        pb.box_boss(0.0, -21.0, 283.0, 7.0, 42.0, 24.5, "安装法兰主板")
        pb.box_boss(0.0, -10.0, 275.0, 7.0, 20.0, 8.5, "下加强筋根部底座")
        pb.sketch("Y").polygon([(7.0, 275.0), (16.0, 284.0), (7.0, 284.0)])
        pb.extrude(-8.0, 16.0, "45度下三角加强筋")
        pb.box_boss(5.0, -10.0, DOCK_Z - 11.0, mm - 10.0, 20.0, 22.0, "20×22闭口箱形承力主梁")
        pb.cyl_boss("X", 0.0, DOCK_Z, mm - 5.0, 15.5, 5.0, "电磁铁安装定位圆台")
        sk = pb.sketch("X")
        for dy in (-14.5, 14.5):
            for dz in (289.0, 301.5):
                sk.circle(dy, dz, 2.15)
        pb.cut(-0.5, 8.0, "4×M4法兰安装过孔")
        pb.cyl_cut("X", 0.0, DOCK_Z, -0.5, 4.0, mm - 4.5, "轴向Ø8扳手与走线贯穿孔")
        pb.cyl_cut("X", 0.0, DOCK_Z, mm - 6.0, 2.2, 7.0, "背面M4中心过孔")
        pb.box_cut(mm - 3.1, -2.65, DOCK_Z - 16.0, 3.3, 5.3, 2.7, "抗剪止口底部止转键槽")
        pb.box_cut(mm - 3.1, -2.65, DOCK_Z + 13.3, 3.3, 5.3, 2.7, "抗剪止口顶部对称止转键槽")
        pb.cyl_cut("Y", mm - 1.6, DOCK_Z, -16.5, 1.4, 33.0, "2×M3止口锁紧底孔")
        pb.set_color("#426176")
        pb.set_props(pno, fname, "PETG", "3D打印 (侧放0支撑)", sub8)
        return pb.save_and_close(p)

    p_arm_lr = make_box_arm("MF-054", "左右闭口箱形磁吸支臂", 83.0, 2)
    p_arm_fr = make_box_arm("MF-055", "前闭口箱形磁吸支臂", 70.0, 1)

    asm8 = ctx.new_assembly()
    for side, ox, oy, yaw, p_arm, fs, col_p, col_roll in [
        ("左", 0.0, -77.0, -90.0, p_arm_lr, 83.0, p_col_lr,   0.0),
        ("右", 0.0,  77.0,  90.0, p_arm_lr, 83.0, p_col_lr, 180.0),
        ("前", 90.0,  0.0,   0.0, p_arm_fr, 70.0, p_col,      0.0),
    ]:
        asm8.add(p_arm, ox, oy, 0.0, yaw)
        mm = fs - MAGNET_DEPTH
        rad = math.radians(yaw)
        mx = ox + mm * math.cos(rad)
        my = oy + mm * math.sin(rad)
        asm8.add(p_mag, mx, my, DOCK_Z, yaw)
        asm8.add(col_p, mx, my, DOCK_Z, yaw, roll_x_deg=col_roll)
        for across in (-14.5, 14.5):
            for bz in (289.0, 301.5):
                bx = ox - across * math.sin(rad)
                by = oy + across * math.cos(rad)
                asm8.add(p_bolt, bx, by, bz, yaw)
    path_a08 = asm8.save_and_close(SUBASM_DIR / f"{sub8}.SLDASM")

    # A09: Rear Articulated Magnetic Head
    pivot = abs(PIVOT_X) - 90.0  # 38.0 mm
    mm_r = 70.0 - MAGNET_DEPTH   # 52.0 mm

    p_rfork = reg("MF-056", "后电磁连接闭口支臂_固定叉耳与限位", "PETG (85%实心)", "3D打印", sub9, 1)
    pb = ctx.new_part()
    pb.box_boss(0.0, -21.0, 283.0, 7.0, 42.0, 24.5, "安装法兰主板")
    pb.box_boss(0.0, -10.0, 275.0, 7.0, 20.0, 8.5, "下加强筋根部底座")
    pb.sketch("Y").polygon([(7.0, 275.0), (16.0, 284.0), (7.0, 284.0)])
    pb.extrude(-8.0, 16.0, "45度下三角加强筋")
    pb.box_boss(5.0, -10.0, DOCK_Z - 12.0, pivot - 19.0, 20.0, 24.0, "后闭口承力主干")
    for z_ear, lbl in ((DOCK_Z - 12.0, "下叉耳"), (DOCK_Z + 6.8, "上叉耳")):
        pb.box_boss(pivot - 14.0, -10.0, z_ear, 14.0, 20.0, 5.2, f"{lbl}矩形段")
        pb.cyl_boss("Z", pivot, 0.0, z_ear, 10.0, 5.2, f"{lbl}圆头")
    pb.box_boss(pivot - 14.0, 9.0, DOCK_Z - 6.8, 7.0, 1.0, 13.6, "左侧+30度机械限位块")
    pb.box_boss(pivot - 14.0, -10.0, DOCK_Z - 6.8, 7.0, 1.0, 13.6, "右侧-30度机械限位块")
    sk = pb.sketch("X")
    for dy in (-14.5, 14.5):
        for dz in (289.0, 301.5):
            sk.circle(dy, dz, 2.15)
    pb.cut(-0.5, 8.0, "4×M4法兰安装过孔")
    pb.cyl_cut("Z", pivot, 0.0, DOCK_Z - 13.0, 3.15, 26.0, "Ø6.3竖直销轴孔")
    pb.cyl_cut("X", 0.0, DOCK_Z, -0.5, 3.2, pivot - 13.0, "内部过线孔")
    pb.set_color("#426176")
    pb.set_props("MF-056", "后电磁连接闭口支臂 (固定叉耳+±30°限位)", "PETG", "3D打印", sub9)
    pb.save_and_close(p_rfork)

    p_rhead = reg("MF-057", "后磁头闭口摆臂", "PETG (85%实心)", "3D打印 (侧放0支撑)", sub9, 1)
    swivel_z = DOCK_Z - 6.5
    pb = ctx.new_part()
    pb.cyl_boss("Z", pivot, 0.0, swivel_z, 9.2, 13.0, "铰链主圆筒")
    pb.box_boss(pivot - 12.2, -2.5, swivel_z, 4.2, 5.0, 13.0, "±30度限位止挡齿")
    pb.box_boss(pivot, -8.0, swivel_z, mm_r - pivot, 16.0, 13.0, "16×13闭口摆臂主梁")
    pb.cyl_boss("X", 0.0, DOCK_Z, mm_r - 3.5, 15.5, 3.5, "电磁铁安装圆台")
    pb.cyl_cut("Z", pivot, 0.0, swivel_z - 0.5, 4.0, 14.0, "Ø8耐磨衬套安装孔")
    pb.cyl_cut("X", 0.0, DOCK_Z, pivot, 3.75, mm_r - pivot - 3.5, "轴向Ø7.5扳手与走线孔")
    pb.cyl_cut("X", 0.0, DOCK_Z, mm_r - 4.0, 2.2, 4.5, "背面M4中心过孔")
    pb.box_cut(mm_r - 3.1, -2.65, DOCK_Z - 16.0, 3.3, 5.3, 2.7, "抗剪止口底部止转键槽")
    pb.cyl_cut("Y", mm_r - 1.5, DOCK_Z, -16.5, 1.4, 33.0, "2×M3止口锁紧底孔")
    pb.set_color("#426176")
    pb.set_props("MF-057", "后磁头闭口摆臂 (±30°)", "PETG", "3D打印 (0支撑)", sub9)
    pb.save_and_close(p_rhead)

    p_bush = reg("MF-058", "后磁头耐磨衬套_Ø8×Ø6×13", "无油铜套/POM", "外购标准件", sub9, 1)
    pb = ctx.new_part()
    pb.ring_boss("Z", 0.0, 0.0, 0.0, 3.95, 3.05, 13.0, "耐磨衬套")
    pb.set_color("#d4a65a")
    pb.set_props("MF-058", "后磁头耐磨衬套 Ø8×Ø6×13", "铜基含油/POM", "外购标准件", sub9)
    pb.save_and_close(p_bush)

    p_pin = reg("MF-059", "后磁头Ø6竖直钢销_含卡簧槽", "304 不锈钢", "车削", sub9, 1)
    pb = ctx.new_part()
    pb.cyl_boss("Z", 0.0, 0.0, DOCK_Z - 14.2, 3.0, 27.0, "Ø6×27主销轴")
    pb.cyl_boss("Z", 0.0, 0.0, DOCK_Z + 12.0, 4.7, 1.4, "销轴扁头")
    pb.sketch("Z").ring(0.0, 0.0, 3.2, 2.4)
    pb.cut(DOCK_Z - 13.6, 1.1, "E型卡簧槽_Ø4.8×1.1")
    pb.set_color("#c0a375")
    pb.set_props("MF-059", "后磁头 Ø6 竖直钢销 (含卡簧槽)", "304 不锈钢", "车削", sub9)
    pb.save_and_close(p_pin)

    p_eclip = reg("MF-060", "后磁头轴端E型卡簧_GB896", "65Mn 弹簧钢", "外购标准件", sub9, 1)
    pb = ctx.new_part()
    pb.ring_boss("Z", 0.0, 0.0, 0.0, 4.6, 2.45, 1.0, "E型卡簧")
    pb.set_color("#8a9aa1")
    pb.set_props("MF-060", "轴端防脱环 (E型卡簧 M5/Ø4.8槽)", "65Mn 弹簧钢", "外购标准件", sub9)
    pb.save_and_close(p_eclip)

    asm9 = ctx.new_assembly()
    asm9.add(p_rfork, -90.0, 0.0, 0.0, 180.0)
    asm9.add(p_rhead, -90.0, 0.0, 0.0, 180.0)
    asm9.add(p_bush, PIVOT_X, 0.0, swivel_z, 0.0)
    asm9.add(p_pin, PIVOT_X, 0.0, 0.0, 0.0)
    asm9.add(p_eclip, PIVOT_X, 0.0, DOCK_Z - 13.55, 0.0)
    asm9.add(p_mag, -90.0 - mm_r, 0.0, DOCK_Z, 180.0)
    asm9.add(p_col, -90.0 - mm_r, 0.0, DOCK_Z, 180.0)
    for across in (-14.5, 14.5):
        for bz in (289.0, 301.5):
            asm9.add(p_bolt, -90.0, -across, bz, 180.0)
    path_a09 = asm9.save_and_close(SUBASM_DIR / f"{sub9}.SLDASM")

    return path_a08, path_a09


def write_readme() -> None:
    lines = [
        "# GyroRoll R1B（齐平顶四向磁吸 · 模块化承载骨架版）SolidWorks 2025 原生可编辑工程",
        "",
        "本目录由 [`src/solidworks/build_solidworks_r1b.py`](../../src/solidworks/build_solidworks_r1b.py) 通过 **SolidWorks 2025 原生 COM API** 逐特征建模生成：",
        "- **100% 原生特征树**：所有零件均由草图（Sketch）+ 拉伸/切除/旋转特征构建，**无 `输入1` 不可编辑死体**，每个特征均带中文工程命名，双击草图或特征即可直接修改尺寸；",
        "- **按物理零件去重复用**：共 **64 个**独立 `.SLDPRT` 零件（含 8 颗 M4×16 沉头三明治螺钉、前后 45° 漏斗抗剪止口、左右水平 V 型通槽抗剪止口、4 颗 P34/18 电磁铁、斜置飞轮同步带等均单件建档、装配体多实例复用）；",
        "- **9 个功能子装配体 + 内置 8 步逻辑爆炸视图**：打开总装配体 [`GyroRoll_R1B_MagneticFlat.SLDASM`](GyroRoll_R1B_MagneticFlat.SLDASM) 即可按模块展开编辑，或在配置管理器中右键 `ExplView1` 一键爆炸/动画演示；",
        "- **配色与材质规范**：详见 [`配色与材质方案.md`](配色与材质方案.md)。",
        "",
        f"## 零件总清单（{len(CATALOG)} 个独立可编辑 `.SLDPRT`）",
        "",
        "| 图号 | 零件名称 | 材料 | 制造工艺 | 所属子装配体 | 用量 |",
        "|---|---|---|---|---|---:|",
    ]
    for pno, fname, mat, proc, sub, qty in CATALOG:
        lines.append(f"| `{pno}` | `{fname}.SLDPRT` | {mat} | {proc} | {sub} | {qty} |")
    (OUT_ROOT / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    PARTS_DIR.mkdir(parents=True, exist_ok=True)
    SUBASM_DIR.mkdir(parents=True, exist_ok=True)

    ctx = SWContext(visible=False)
    a01 = build_a01(ctx)
    a02, p_6900 = build_a02(ctx)
    a03 = build_a03(ctx)
    a04 = build_a04(ctx)
    a05 = build_a05(ctx, p_6900)
    a06 = build_a06(ctx)
    a07 = build_a07(ctx)
    a08, a09 = build_a08_a09(ctx)

    print("Building master assembly GyroRoll_R1B_MagneticFlat.SLDASM...", flush=True)
    master = ctx.new_assembly()
    for sub_asm in (a01, a02, a03, a04, a05, a06, a07, a08, a09):
        master.add(sub_asm)
    master_path = master.save_and_close(OUT_ROOT / "GyroRoll_R1B_MagneticFlat.SLDASM")

    write_readme()
    print(f"\n[OK] Built {len(CATALOG)} native editable .SLDPRT files + 9 sub-assemblies + master assembly:")
    print(f"     {master_path}")
    ctx.sw.ExitApp()


if __name__ == "__main__":
    main()
