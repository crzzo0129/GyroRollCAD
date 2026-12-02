"""Build the GyroRoll R1B Flat-Top 4-Way Magnetic variant & Ultra-Thin 2x2 SPMT Bridge.

Converged architecture (based on src/magnetic/build_magnetic.py):
  1. Replaces the Ø154 mm hemisphere dome (Z=400..477) with a flat load-bearing deck at Z=400 mm,
     featuring a 144x118x2.5 mm quick-mount payload recess + 4x Ø6.2 locating dowel holes.
  2. Adds hermaphroditic (isomorphic male/female) anti-shear interlock collars on all 4 Ø32
     magnetic faces so vertical cargo shear is carried mechanically instead of peeling the magnets.
  3. Builds and verifies the matching Ultra-Thin 2x2 SPMT Turntable Bridge (total cargo height
     425.0 mm, 94 mm lower than the dome-bypass saddle) with OCP 3D clearance & mechanics checks.
"""

from __future__ import annotations

import argparse
from contextlib import chdir
import json
import math
from pathlib import Path
import sys
import numpy as np

from OCP.BRepAlgoAPI import BRepAlgoAPI_Common
from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge, BRepBuilderAPI_MakeFace, BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Transform,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.BRepOffsetAPI import BRepOffsetAPI_ThruSections
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakePrism
from OCP.STEPCAFControl import STEPCAFControl_Reader
from OCP.StlAPI import StlAPI_Writer
from OCP.TCollection import TCollection_ExtendedString
from OCP.TDF import TDF_LabelSequence
from OCP.TDataStd import TDataStd_Name
from OCP.TDocStd import TDocStd_Document
from OCP.XCAFDoc import XCAFDoc_DocumentTool
from OCP.gp import gp_Ax1, gp_Ax2, gp_Dir, gp_Elips, gp_Pnt, gp_Trsf, gp_Vec

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
ROOT = HERE.parents[1]
OUTPUT = ROOT / "cad" / "magnetic_flat"
SINGLE_STEP = "GyroRoll_R1B_magnetic_flat.step"
BRIDGE_STEP = "GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step"

# Core R1B magnetic dimensions (mm) — adapted for P34/18 (DC 24V, Ø34x18 mm, ~83 g, rear M4)
DOCK_Z = 295.0
FACE_OFFSET = 160.0
MAGNET_RADIUS = 17.0
MAGNET_DEPTH = 18.0
MAGNET_MASS = 83.0
PIVOT_X = -128.0
PIVOT_LIMIT = 30
ROOF_TOP = 400.0
CORNER_RADIUS = 12.0
WALL = 2.5
ROOF_DECK_THK = 4.5
RECESS_L = 144.0
RECESS_W = 118.0
RECESS_R = 8.0
RECESS_DEPTH = 2.5
DOWEL_X = 64.0
DOWEL_Y = 50.0
DOWEL_R = 3.1
CLEAR_STORAGE = (170, 116, 71)
FRONT_OPENING = (321, 394)
DOOR_HALF_WIDTH = 63.0

# Anti-shear hermaphroditic collar parameters (on all 4 P34/18 Ø34x18 magnetic faces)
SHEAR_COLLAR_LEN = 21.0     # extends 3.0 mm past magnet rear onto arm boss for axial/rotational lock
SHEAR_COLLAR_OD_R = 19.6    # Ø39.2 mm outer ring (flat-topped at Z=313.7 to clear Z=314 storage path)
SHEAR_EAR_Y = 23.2          # ±Y center of male pin (+Y) and female funnel socket (-Y)
SHEAR_PIN_PROTRUDE = 3.2    # male pin protrusion beyond magnetic face
SHEAR_PIN_R_BASE = 2.4      # Ø4.8 -> Ø3.2 tapered male pin
SHEAR_PIN_R_TIP = 1.6
SHEAR_BORE_R = 2.65         # Ø5.3 female socket (0.25 mm radial clearance)
SHEAR_BORE_DEPTH = 4.2
SHEAR_FUNNEL_R = 4.9        # Ø9.8 45-deg self-aligning funnel mouth -> +-3.3 mm capture window!

# Ultra-thin 2x2 SPMT bridge parameters (mm) -> total cargo deck Z = 425.0 mm!
BRIDGE_THK = 10.0           # Z = 400..410 mm
TURNTABLE_R = 115.0         # Ø230 mm planar thrust bearing
TURNTABLE_H = 10.0          # Z = 410..420 mm
ELASTOMER_R = 120.0         # Ø240 mm Shore 50A PU/silicone pad
ELASTOMER_H = 5.0           # Z = 420..425 mm
SPMT_TOP_Z = ROOF_TOP + BRIDGE_THK + TURNTABLE_H + ELASTOMER_H  # 425.0 mm

SKIN = "#507d91"
ROOF_COLOR = "#5e8da1"
ARM = "#426176"
SHEAR_COLOR = "#648396"
MAGNET_CASE = "#4a555e"
POLE_FACE = "#9dabb2"
INSULATOR = "#cc874f"
BRIDGE_COLOR = "#59cbb7"
TURNTABLE_COLOR = "#5aaef2"
PAD_COLOR = "#e07668"

DOCKS = [
    ("左", 0, -77, -90),
    ("右", 0, 77, 90),
    ("前", 90, 0, 0),
    ("后", -90, 0, 180),
]


def place(shape, x=0.0, y=0.0, z=0.0, yaw=0.0, rot_x=0.0, pivot=(0.0, 0.0, 0.0)):
    tr = gp_Trsf()
    if yaw:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(0, 0, 1)), math.radians(yaw))
        tr.Multiply(r)
    if rot_x:
        r = gp_Trsf()
        r.SetRotation(gp_Ax1(gp_Pnt(*pivot), gp_Dir(1, 0, 0)), math.radians(rot_x))
        tr.Multiply(r)
    if x or y or z:
        t = gp_Trsf()
        t.SetTranslation(gp_Vec(x, y, z))
        t.Multiply(tr)
        tr = t
    return BRepBuilderAPI_Transform(shape, tr, True).Shape()


def rounded_outline(a, b, rx, ry, z):
    wire = BRepBuilderAPI_MakeWire()
    corners = ((a - rx, b - ry), (-a + rx, b - ry), (-a + rx, -b + ry), (a - rx, -b + ry))
    next_c = (corners[1], corners[2], corners[3], corners[0])
    for index, (cx, cy) in enumerate(corners):
        angle = index * math.pi / 2
        ellipse = gp_Elips(gp_Ax2(gp_Pnt(cx, cy, z), gp_Dir(0, 0, 1)), rx, ry)
        wire.Add(BRepBuilderAPI_MakeEdge(ellipse, angle, angle + math.pi / 2).Edge())
        end = gp_Pnt(cx + rx * math.cos(angle + math.pi / 2),
                     cy + ry * math.sin(angle + math.pi / 2), z)
        nx, ny = next_c[index]
        start = gp_Pnt(nx + rx * math.cos(angle + math.pi / 2),
                       ny + ry * math.sin(angle + math.pi / 2), z)
        if end.Distance(start) > 1e-6:
            wire.Add(BRepBuilderAPI_MakeEdge(end, start).Edge())
    return wire.Wire()


def rounded_prism(a, b, r, z0, height):
    return BRepPrimAPI_MakePrism(
        BRepBuilderAPI_MakeFace(rounded_outline(a, b, r, r, z0)).Face(),
        gp_Vec(0, 0, height),
    ).Shape()


def extract_dd9015_from_existing_step(step_path: Path):
    """Extract the already-placed SteadyWin DD9015-1 solid from existing repo STEP if supplier STEP is absent."""
    doc = TDocStd_Document(TCollection_ExtendedString("MDTV-XCAF"))
    reader = STEPCAFControl_Reader()
    reader.SetNameMode(True)
    if reader.ReadFile(str(step_path)) != 1 or not reader.Transfer(doc):
        raise RuntimeError(f"Failed to read {step_path}")
    st = XCAFDoc_DocumentTool.ShapeTool_s(doc.Main())
    labels = TDF_LabelSequence()
    st.GetShapes(labels)
    for i in range(1, labels.Length() + 1):
        lbl = labels.Value(i)
        n = TDataStd_Name()
        name = n.Get().ToExtString() if lbl.FindAttribute(TDataStd_Name.GetID_s(), n) else ""
        if "SteadyWin DD9015-1" in name:
            return st.GetShape_s(lbl)
    raise RuntimeError("Could not locate SteadyWin DD9015-1 inside existing STEP")


def make_drive_with_fallback(base, source: Path):
    """Run base.make_drive(), falling back to extracting DD9015-1 from existing magnetic STEP."""
    if (source / "DD9015_supplier.step").is_file():
        base.make_drive()
        return
    # Reuse the exact motor solid already placed in cad/magnetic/GyroRoll_R1B_magnetic_dome.step
    existing = ROOT / "cad" / "magnetic" / "GyroRoll_R1B_magnetic_dome.step"
    motor_shape = extract_dd9015_from_existing_step(existing)
    orig_read = base.read_step
    # In base.make_drive(), native is rotated +90 deg Z and translated (0, 6, DRIVE_Z).
    # Undo that transform on the extracted shape so base.make_drive() places it at the exact same spot!
    inv = gp_Trsf()
    t = gp_Trsf()
    t.SetTranslation(gp_Vec(0, -6, -base.DRIVE_Z))
    r = gp_Trsf()
    r.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 0, 1)), -math.pi / 2)
    inv.Multiply(r)
    inv.Multiply(t)
    native_motor = BRepBuilderAPI_Transform(motor_shape, inv, True).Shape()

    def patched_read(path):
        if Path(path).name == "DD9015_supplier.step":
            return native_motor
        return orig_read(path)

    base.read_step = patched_read
    try:
        base.make_drive()
    finally:
        base.read_step = orig_read


def build_flat_cabin(base):
    """Build flat-top load-bearing cabin (Z=308..400) with quick-mount recess & locating dowel holes."""
    box, cyl, cut, fuse = base.box, base.cylinder, base.cut, base.fuse
    x_axis, z_axis = base.X, base.Z
    lower, upper = FRONT_OPENING

    # Rounded storage floor (shifted inner bolt holes X=+-52.5 matching 5mm-shoulder crossbars)
    floor = cut(
        rounded_prism(90, 77, CORNER_RADIUS, base.CABIN_BOTTOM, base.CABIN_FLOOR - base.CABIN_BOTTOM),
        *(cyl((x, y, base.CABIN_BOTTOM), z_axis, 2.75, 4) for x in (-52.5, 52.5) for y in (-40, 40)),
        *(cyl((x, y, base.CABIN_BOTTOM), z_axis, 2.25, 4) for x in (-82, 82) for y in (-70, 70)),
    )
    base.add("body", "圆角储物底板", floor, SKIN)

    # Outer flat-top cabin shell: Z = CABIN_FLOOR (312) .. ROOF_TOP (400)
    outer = rounded_prism(90, 77, CORNER_RADIUS, base.CABIN_FLOOR, ROOF_TOP - base.CABIN_FLOOR)
    # Inner storage void leaves 2.5 mm walls and 6.0 mm thick roof zone (Z = 394..400) for recess + ribs
    inner_top = ROOF_TOP - 6.0
    inner = rounded_prism(90 - WALL, 77 - WALL, CORNER_RADIUS - WALL, base.CABIN_FLOOR - 1, inner_top - (base.CABIN_FLOOR - 1))
    shell = cut(outer, inner)

    # Front hatch opening
    hatch_cut = box(86.9, -DOOR_HALF_WIDTH, lower, 4.0, 2 * DOOR_HALF_WIDTH, upper - lower)
    shell = cut(shell, hatch_cut)

    # Quick-mount payload recess (144 x 118 x 2.5 mm) in flat roof top face
    recess = rounded_prism(RECESS_L / 2, RECESS_W / 2, RECESS_R, ROOF_TOP - RECESS_DEPTH, RECESS_DEPTH + 1.0)
    shell = cut(shell, recess)

    # 4 corner dowel bosses (clearing Z=393 storage ceiling) + 4x Ø6.2 locating dowel holes (4.2 mm deep)
    dowel_bosses = [
        cyl((x, y, ROOF_TOP - 6.8), z_axis, 6.0, 4.3)
        for x in (-DOWEL_X, DOWEL_X) for y in (-DOWEL_Y, DOWEL_Y)
    ]
    dowel_holes = [
        cyl((x, y, ROOF_TOP - RECESS_DEPTH - 4.0), z_axis, DOWEL_R, 5.5)
        for x in (-DOWEL_X, DOWEL_X) for y in (-DOWEL_Y, DOWEL_Y)
    ]

    # Front door fastener bosses + 4 lower M4 mounting pads + 4 upper M4 top-mount bosses
    fastener_z = (325, 382)
    bosses = [
        cut(box(82.8, 59.5 if side == 1 else -66, z - 4, 4.7, 6.5, 8),
            cyl((82.8, side * 60.4, z), x_axis, 1.25, 4.7))
        for side in (-1, 1) for z in fastener_z
    ]
    mounting_pads = [
        cut(cyl((x, y, 312), z_axis, 4.2, 9), cyl((x, y, 312), z_axis, 2.25, 9))
        for x in (-82, 82) for y in (-70, 70)
    ]
    top_m4_holes = [
        cyl((x, y, ROOF_TOP - 8.0), z_axis, 2.1, 9.0)
        for x in (-82, 82) for y in (-70, 70)
    ]

    # Fuse and cut holes
    flat_body = cut(fuse(shell, *dowel_bosses, *bosses, *mounting_pads), *dowel_holes, *top_m4_holes)
    base.add("roof", "齐平承力顶机身 · 快拆载荷沉槽", flat_body, ROOF_COLOR)

    # Front flush storage hatch door
    grip_z = 370
    grip = fuse(box(87.5, -10, grip_z - 4, 2.5, 20, 8),
                *(cyl((87.5, y, grip_z), x_axis, 4, 2.5) for y in (-10, 10)))
    hatch = cut(
        box(87.75, -DOOR_HALF_WIDTH + 0.3, lower + 0.3, 2.25,
            2 * DOOR_HALF_WIDTH - 0.6, upper - lower - 0.6),
        grip,
        *(cyl((87.5, y, z), x_axis, 1.7, 2.5) for y in (-60.4, 60.4) for z in fastener_z),
    )
    base.add("door", "齐平储物舱门 · 内嵌指槽", hatch, "#58869a")

    for x in (-82, 82):
        for y in (-70, 70):
            base.add("frame", "M4×20 贯通螺杆", cyl((x, y, 301), z_axis, 2, 20), "#8393a1")


def dock_fasteners(base, x0, length, radius=2.15):
    return [base.cylinder((x0, y, z), base.X, radius, length)
            for y in (-14.5, 14.5) for z in (289.0, 301.0)]


def install_dock_anchors(base):
    """Replace fragile 6x6 rail + 4 tacked-on thin covers with a 3D-printable Monocoque Avionics Ring-Frame
    and reinforce the flywheel stepped support beams (7 -> 11 mm height). All component positions stay identical."""
    box, cyl, cut, fuse, side_plate = base.box, base.cylinder, base.cut, base.fuse, base.side_plate

    # 1. Monocoque Avionics Ring-Frame (Z = 215..308 mm, prints upside-down flat on Z=308 with ZERO supports!)
    profile = [
        (-90, 231), (-82, 224), (-51, 224), (-34, 239), (34, 239),
        (51, 224), (60, 215), (90, 215), (90, base.CABIN_BOTTOM), (-90, base.CABIN_BOTTOM),
    ]
    left_wall = side_plate(profile, -77.0, 3.5)   # Y = -77.0..-73.5
    right_wall = side_plate(profile, 73.5, 3.5)   # Y = 73.5..77.0 (clears MOSFET Y=71.1 by 2.4 mm)
    front_wall = box(87.0, -77.0, 215.0, 3.0, 154.0, base.CABIN_BOTTOM - 215.0)   # frames battery drawer on all 4 sides!
    rear_wall = box(-90.0, -77.0, 231.0, 2.8, 154.0, base.CABIN_BOTTOM - 231.0)   # clears IMU/tray X=-87.0 by 0.2 mm

    # Upper closed-box perimeter rim (Z = 300..308 mm, 8 mm thick!) + fork-mating crossbars (shifted 4 mm inward
    # to X=[-56,-49] and [49,56] so M1 fork outer shoulders are a solid 5.0 mm instead of 1.0 mm!)
    rim_left = box(-90.0, -77.0, 300.0, 180.0, 10.0, 8.0)
    rim_right = box(-90.0, 67.0, 300.0, 180.0, 10.0, 8.0)
    rim_front = box(84.5, -77.0, 300.0, 5.5, 154.0, 8.0)   # clears buck X=84.0 by 0.5 mm
    rim_rear = box(-90.0, -77.0, 300.0, 10.0, 154.0, 8.0)  # clears ODrive X=-76.0 by 4.0 mm
    crossbars = [box(x, -77.0, base.SHELL_SEAM, 7.0, 154.0, 6.0) for x in (-56.0, 49.0)]

    # Direct torque-transfer bridges from Left/Right dock anchors straight to the 6 mm fork arms (Y=+-55, clears MOSFET Z=284!)
    lr_bridges = [
        box(-22.0, -77.0, 284.5, 44.0, 21.95, 23.5),
        box(-22.0, 55.05, 284.5, 44.0, 21.95, 23.5),
    ]
    # Front & Rear thickened dock anchor pads + longitudinal shear webs directly to fork crossbars!
    front_pad = box(84.5, -22.0, 282.5, 5.5, 44.0, 25.5)
    rear_pad = box(-90.0, -22.0, 282.5, 10.0, 44.0, 25.5)
    long_webs = [
        box(56.0, y, 284.5, 31.0, 6.0, 23.5) for y in (-45.0, 39.0)
    ] + [
        box(-87.2, y, 284.5, 31.2, 6.0, 23.5) for y in (-45.0, 39.0)
    ]

    # Front CLOSED C-channel battery drawer guide rails integrated into M6 (X=61.2..87.0, Z=215..284.5 — ZERO floating!)
    batt_u_rails_m6 = []
    for sy, web_y in ((-49.0, -52.0), (44.2, 49.0)):
        # Bottom + top lips forming Z=219.3..222.7 slide channel + continuous 3mm outer vertical web up to Z=284.5!
        rail_bot = box(61.2, sy, 215.0, 25.8, 4.8, 4.3)
        rail_top = box(61.2, sy, 222.7, 25.8, 4.8, 3.3)
        rail_outer_web = box(61.2, web_y, 215.0, 25.8, 3.0, 85.0)  # connects continuously to Z=300 rim & X=87 front wall!
        batt_u_rails_m6.extend([rail_bot, rail_top, rail_outer_web])

    monocoque = fuse(
        left_wall, right_wall, front_wall, rear_wall,
        rim_left, rim_right, rim_front, rim_rear,
        *crossbars, *lr_bridges, front_pad, rear_pad, *long_webs, *batt_u_rails_m6,
    )

    # Cutouts: battery drawer opening (Z=219.0..268.8) + left/right rail tongue exit slots (Y=+-44.5..+-48.6, Z=219.3..222.7)!
    batt_hatch_cut = fuse(
        box(86.5, -44.5, 219.0, 4.0, 89.0, 49.8),
        box(86.5, -48.6, 219.3, 4.0, 97.2, 3.4),
    )
    rear_vents = [
        box(-90.5, -22.0, 231.0, 3.5, 44.0, 7.0),
        *(box(-90.5, -29.0, z, 3.5, 58.0, 2.6) for z in (248, 255, 262, 269, 276)),
    ]
    top_holes = [
        *(cyl((x, y, 301.5), base.Z, 2.1, 7.0) for x in (-52.5, 52.5) for y in (-40, 40)),
        *(cyl((x, y, 299.5), base.Z, 2.2, 9.0) for x in (-82, 82) for y in (-70, 70)),
    ]
    dock_holes = [place(h, x, y, yaw=yaw)
                  for _, x, y, yaw in DOCKS for h in dock_fasteners(base, -10.5, 11.5, 2.15)]
    insert_pockets = [place(h, x, y, yaw=yaw)
                      for _, x, y, yaw in DOCKS for h in dock_fasteners(base, -5.6, 4.4, 2.8)]
    wire_ports = [place(cyl((-23.0, 0, DOCK_Z), base.X, 4.25, 24.0), x, y, yaw=yaw)
                  for _, x, y, yaw in DOCKS]
    lr_wire_drops = [
        box(-4.5, 59.0, 282.5, 9.0, 9.0, 13.5),
        box(-4.5, -68.0, 282.5, 9.0, 9.0, 13.5),
    ]

    monocoque = cut(
        monocoque, batt_hatch_cut, *rear_vents, *top_holes,
        *dock_holes, *insert_pockets, *wire_ports, *lr_wire_drops,
    )

    # Item 1: L-shaped quick-swap slide-rail battery drawer (lowered 6 mm to Z=219.5..268.2 to clear front frustum Z>=270.2!)
    drawer_floor = box(50.2, -43.8, 219.5, 37.0, 87.6, 3.0)
    drawer_tongues = [
        box(50.5, -48.0, 219.5, 36.3, 4.2, 3.0),
        box(50.5,  43.8, 219.5, 36.3, 4.2, 3.0),
    ]
    drawer_rails = [
        box(50.2, -39.2, 222.5, 36.3, 2.0, 2.5),
        box(50.2,  37.2, 222.5, 36.3, 2.0, 2.5),
    ]
    drawer_back_stop = box(50.2, -38.0, 222.5, 1.2, 76.0, 16.0)
    drawer_front_panel = box(87.2, -44.1, 219.5, 2.8, 88.2, 48.7)  # top Z = 268.2 mm (2.0 mm clear below front dock Z=270.2!)
    velcro_slots = [
        box(58.0, -41.5, 218.5, 20.0, 3.0, 5.0),
        box(58.0,  38.5, 218.5, 20.0, 3.0, 5.0),
    ]
    batt_drawer = cut(
        fuse(drawer_floor, *drawer_tongues, *drawer_rails, drawer_back_stop, drawer_front_panel),
        *velcro_slots,
    )

    # 2. Modular Fork & Frame Architecture (Items 2, 3, 5, 6, 7, 8, 9!)
    tire_clearance_cyl = cyl((0.0, -32.0, base.WHEEL_Z), base.Y, base.WHEEL_DIAMETER / 2 + 8.0, 64.0)

    orig_by_name = {}
    for g, n, s, c in base.PARTS:
        orig_by_name.setdefault(n, []).append((g, n, s, c))

    # Items 2, 3, 5, 6, 9: Rebuild clean 100% symmetric, straight-vertical M1 Left & Right Fork Arms!
    # Bottom (-21, 68)->(21, 68) flush with wheel bearing seat; outer top shoulders 5.0 mm solid; left belt notch open!
    clean_outline = [
        (-21, 68), (21, 68), (30, 88), (30, 159), (61, 190),
        (61, base.CABIN_BOTTOM), (-61, base.CABIN_BOTTOM), (-61, 190), (-30, 159), (-30, 88),
    ]

    def build_clean_fork(side: str):
        y0 = -55.0 if side == "左" else 49.0
        seat_y = -49.0 if side == "左" else 41.0
        rear_y = -49.0 if side == "左" else 38.0
        u_rail_y = -49.0 if side == "左" else 44.2
        plate = side_plate(clean_outline, y0, 6.0)
        seat = box(-21.0, seat_y, 68.0, 42.0, 8.0, 44.0)
        rear_lug = box(-59.0, rear_y, 237.0, 10.0, 11.0, 8.0)
        # U-channel battery slide rail rear segment on fork inner wall (X=50..61, Z=215..226 matching lowered M7 drawer!)
        u_bot = box(50.0, u_rail_y, 215.0, 11.0, 4.8, 4.3)
        u_top = box(50.0, u_rail_y, 222.7, 11.0, 4.8, 3.3)
        fork = fuse(plate, seat, rear_lug, u_bot, u_top)
        # Cutouts: axle bore, 6001 bearing bore, slots, flywheel window, OPEN belt U-notch, 5mm-shoulder top notches
        cuts = [
            cyl((0.0, min(y0, seat_y) - 1.0, base.WHEEL_Z), base.Y, 10.0, 16.0),
            cyl((0.0, seat_y - 0.5, base.WHEEL_Z), base.Y, 14.0, 8.5),
            base.slot_y(-15, y0, 131, 4.5, 33, 6),
            base.slot_y(14, y0, 150, 4.5, 35, 6),
            *[base.slot_y(sx, y0, base.DRIVE_Z - 20.75, 3, 13, 6) for sx in (-45, 45)],
            box(0.0, y0 - 0.5, base.FLY_Z - 57.0, 13.5, 7.0, 114.0),
            *(box(cx, y0 - 0.5, base.SHELL_SEAM, 7.0, 7.0, 6.0) for cx in (-56.0, 49.0)),
            # Item 6: M4 sandwich through-holes & 1.5 mm locating keyway pockets for M4 flywheel outer brackets!
            *(cyl((bx, y0 - 0.5, bz), base.Y, 2.15, 7.0) for bx in (-39.0, 28.5) for bz in (174.5, 184.5)),
            *(box(bx - 2.0, y0 if side == "左" else y0 + 4.5, 178.0, 4.0, 1.5, 3.0) for bx in (-39.0, 28.5)),
        ]
        if side == "左":
            # Item 3: Open U-notch all the way to X=62.5 (no unclosed hanging peninsula!)
            cuts.append(box(32.5, y0 - 0.5, 174.0, 30.0, 7.0, 35.0))
            cuts.extend(base.slot_y(sx, y0, base.DRIVE_Z, 2.25, 8, 6) for sx in (-18, 18))
        else:
            cuts.append(box(54.5, y0 - 0.5, 174.0, 14.0, 7.0, 35.0))
            cuts.extend(box(-34.0, y0 - 0.5, rz, 68.0, 7.0, 2.7) for rz in range(259, 294, 7))
        return cut(fork, *cuts)

    left_fork = build_clean_fork("左")
    right_fork = build_clean_fork("右")

    # Items 6, 7, 8: M2 Concentric Curved M6C12 Cradle (R39/R45) + Rear Crossbar + Sealed Encoder Tail Housing!
    rear_cross = fuse(
        box(-44.0, -49.0, 177.0, 10.0, 98.0, 12.0),
        box(-44.0, -49.0, 170.0, 10.0, 12.0, 19.0),  # Left M4 sandwich anchor end block (clears tire by 12 mm!)
        box(-44.0,  37.0, 170.0, 10.0, 12.0, 19.0),  # Right M4 sandwich anchor end block
    )
    rear_6900_blk = base.shaft_block(-42.0, 0.0, base.FLY_MOTOR_Z)
    # Concentric half-cylinder cradle shell around M6C12 (center Y=0, Z=200; R_in=39, R_out=45 -> 3 mm uniform rotor gap!)
    curved_shell = cut(
        base.ring((-95.0, 0.0, base.FLY_MOTOR_Z), base.X, 45.0, 39.0, 51.0),
        box(-96.0, -46.0, base.FLY_MOTOR_Z + 4.0, 53.0, 92.0, 50.0),  # keep lower semicircular cradle Z<=204
    )
    # Curved+flat backplate at X=-95..-90
    m6_back = fuse(
        cyl((-95.0, 0.0, base.FLY_MOTOR_Z), base.X, 45.0, 5.0),
        box(-95.0, -45.0, base.FLY_MOTOR_Z, 5.0, 90.0, 24.0),
    )
    m6_back = cut(
        m6_back,
        box(-96.0, -46.0, 224.0, 7.0, 92.0, 30.0),
        cyl((-95.5, 0.0, base.FLY_MOTOR_Z), base.X, 8.0, 6.0),
        *base.bolt_circle((-95.5, 0.0, base.FLY_MOTOR_Z), base.X, 32.0, 4, 2.2, 6.0),
    )
    # Item 8: Integrated sealed magnetic encoder tail housing on rear of M2 backplate (X=-105..-95)
    enc_housing = cut(
        box(-105.0, -14.0, base.FLY_MOTOR_Z - 14.0, 10.0, 28.0, 28.0),
        box(-105.5, -11.0, base.FLY_MOTOR_Z - 11.0, 10.5, 22.0, 22.0),  # encloses magnet (-97.5) & PCB (-101..-99)!
        box(-103.5, -4.0, base.FLY_MOTOR_Z + 10.0, 7.5, 8.0, 5.0),      # top SPI wire exit straight up to ODrive!
    )
    # Separate printable dust cap for encoder tail housing (X=-107..-105)
    enc_cap = box(-107.0, -14.0, base.FLY_MOTOR_Z - 14.0, 2.0, 28.0, 28.0)

    rear_bridge_mod = cut(
        fuse(rear_cross, rear_6900_blk, curved_shell, m6_back, enc_housing),
        tire_clearance_cyl,
        # M4 heat-set insert pockets on both ends for M4 sandwich bolts from M4 flywheel outer brackets
        *(cyl((-39.0, sy, bz), base.Y, 2.8, 7.0) for sy in (-49.5, 42.5) for bz in (174.5, 184.5)),
    )

    # Module C: Integrated Front Crossbar + Deep-Web Drive-Shaft Bridge + Front 6900 Bearing Block
    front_cross = fuse(
        box(25.0, -49.0, 177.0, 7.0, 98.0, 12.0),
        box(25.0, -49.0, 170.0, 7.0, 12.0, 19.0),  # Left M4 sandwich anchor end block
        box(25.0,  37.0, 170.0, 7.0, 12.0, 19.0),  # Right M4 sandwich anchor end block
    )
    front_beam = box(32.0, -14.0, 166.0, 53.0, 28.0, 18.0)
    front_riser = box(78.0, -14.0, 184.0, 7.0, 28.0, 5.0)
    front_6900_blk = base.shaft_block(78.0, 0.0, base.FLY_MOTOR_Z)
    front_bridge_mod = cut(
        fuse(front_cross, front_beam, front_riser, front_6900_blk),
        tire_clearance_cyl,
        *(cyl((28.5, sy, bz), base.Y, 2.8, 7.0) for sy in (-49.5, 42.5) for bz in (174.5, 184.5)),
    )

    # Module D: Integrated DD9015-1 Sliding Tensioner Motor Mount
    dd_plate = orig_by_name["DD9015-1 电机安装板"][0][2]
    dd_ribs = [
        cut(box(rx, 21.0, base.DRIVE_Z - 29.75, 8.0, 28.0, 18.0),
            cyl((rx + 4.0, 21.0, base.DRIVE_Z - 20.75), base.Y, 2.25, 28.0))
        for rx in (-49.0, 41.0)
    ]
    dd_mount_mod = fuse(dd_plate, *dd_ribs)

    # Item 6: Module E — 4 Symmetric Thickened Flywheel Outer Brackets with 1.4 mm locating boss + 2x M4 bolt bores!
    fly_outer_brackets = []
    for bx, dx, tag, bolt_x in [(-44.0, 10.0, "后", -39.0), (22.0, 10.0, "前", 28.5)]:
        for by, rise_y, shaft_y, side_lbl in [(-116.0, -63.0, -90.0, "左"), (55.0, 55.0, 90.0, "右")]:
            loc_y = -55.0 if side_lbl == "左" else 53.6
            loc_boss = box(bolt_x - 1.9, loc_y, 178.1, 3.8, 1.4, 2.8)
            step = fuse(
                box(bx, by, base.LOWER_SUPPORT_TOP - 11.0, dx, 61.0, 11.0),
                box(bx, rise_y, base.LOWER_SUPPORT_TOP, dx, 8.0, base.FLY_BEAM_TOP - base.LOWER_SUPPORT_TOP),
                loc_boss,
            )
            cbore_y = rise_y - 0.1 if side_lbl == "左" else rise_y + 4.4
            step = cut(
                step,
                *[cyl((bolt_x, shaft_y + offset, base.LOWER_SUPPORT_TOP - 11.0), base.Z, 1.25, 11.0)
                  for offset in (-20, 20)],
                *[cyl((bolt_x, rise_y - 2.0, bz), base.Y, 2.15, 12.0) for bz in (174.5, 184.5)],
                # Flush Ø7.4 x 3.7 mm counterbore so M4x16 socket head sits flush at Y=+-63 (clears flywheel pillow block!)
                *[cyl((bolt_x, cbore_y, bz), base.Y, 3.7, 3.7) for bz in (174.5, 184.5)],
            )
            fly_outer_brackets.append((f"M4_{side_lbl}{tag}飞轮外伸加厚托架 10×11mm", step))

    skip_frame_names = {
        "左叉臂 · 6 mm 侧板", "右叉臂 · 6 mm 侧板", "左轮轴承座", "右轮轴承座",
        "电池托盘接片", "后设备托盘接片",
        "前置电池承力底托", "电池承托条",
        "飞轮中央横梁", "飞轮阶梯支承横梁 · M3底孔",
        "主动中间轴承座", "M6C12 固定座", "M6C12 固定座侧梁",
        "主动轴前支承延伸梁", "主动轴前支承垫高",
        "DD9015-1 电机安装板", "可调电机座连接柱",
    }

    new_parts = []
    modules_inserted = False
    for group, name, shape, color in base.PARTS:
        if group == "cover":
            continue
        if name.startswith("180×154 齐平上沿承力框"):
            new_parts.append(("frame", "M6_一体化承载式电子舱环框 · 倒扣免支撑打印", monocoque, "#476477"))
            new_parts.append(("cover", "M7_L型滑槽快换电池抽屉 · 含绑带槽", batt_drawer, "#3d6a82"))
            new_parts.append(("cover", "M2_编码器防尘尾盖 · 平放打印", enc_cap, "#4d7088"))
            continue
        if name in skip_frame_names:
            if not modules_inserted:
                new_parts.append(("frame", "M1_左一体化承力叉臂总成", left_fork, "#476783"))
                new_parts.append(("frame", "M1_右一体化承力叉臂总成", right_fork, "#476783"))
                new_parts.append(("frame", "M2_后跨桥与弧形M6C12摇篮（含编码器尾舱）", rear_bridge_mod, "#3f5d78"))
                new_parts.append(("frame", "M3_前跨桥与主动轴龙门总成", front_bridge_mod, "#3f5d78"))
                new_parts.append(("frame", "M5_DD9015一体化滑动电机座", dd_mount_mod, "#527696"))
                for b_name, b_shape in fly_outer_brackets:
                    new_parts.append(("frame", b_name, b_shape, "#4b6f8c"))
                # 8x M4x16 flush-counterbored sandwich socket-head bolts clamping M4 brackets + M1 forks + M2/M3 bridges
                for bolt_x, tag in ((-39.0, "后"), (28.5, "前")):
                    for side_lbl, shank_y0, head_y0 in (("左", -59.5, -63.0), ("右", 43.5, 59.5)):
                        pair = []
                        for bz in (174.5, 184.5):
                            pair.append(fuse(
                                cyl((bolt_x, shank_y0, bz), base.Y, 2.0, 16.0),
                                cyl((bolt_x, head_y0, bz), base.Y, 3.5, 3.5),
                            ))
                        new_parts.append(("frame", f"{side_lbl}{tag}跨桥 M4×16 沉头三明治紧固件", base.compound(pair), "#8296a2"))
                modules_inserted = True
            continue
        if name.startswith("Tattu 6S"):
            shape = place(shape, z=-8.0)  # Z = 223..268 mm on lowered M7 drawer floor (clears front frustum Z>=270.2!)
        new_parts.append((group, name, shape, color))
    base.PARTS[:] = new_parts

    # 3. Add explicit flywheel axial & rotational locking hardware on both Ø8 shafts (prevents fore/aft slide & slip)
    for sign, side in ((-1, "左"), (1, "右")):
        fy = sign * base.FLY_OFFSET
        fz = base.FLY_Z
        # Rear clamping collar behind flywheel disc (X=-4..5, MSP-8-F) + front L8 locating spacer to 608 bearing (X=17..25)
        base.add("fly", side + "飞轮后侧防窜动夹紧轴环 · MSP-8-F",
                 base.ring((-4.0, fy, fz), base.X, 9.0, base.FLY_SHFT_R, 9.0), "#495968")
        base.add("fly", side + "飞轮前侧轴向定位隔套 L8",
                 base.ring((17.0, fy, fz), base.X, 7.0, base.FLY_SHFT_R, 8.0), "#8da3b2")
        # Cut 2x M3 radial set-screw tapped holes (90 deg apart) in flywheel hub (X=13.5..17.0) + install M3 set screws
        h1 = cyl((15.25, fy, fz + 3.9), base.Z, 1.55, 4.5)
        h2 = cyl((15.25, fy + 3.9, fz), base.Y, 1.55, 4.5)
        for i, (grp, nm, shp, col) in enumerate(base.PARTS):
            if nm == side + "成品惯性轮轮毂":
                base.PARTS[i] = (grp, nm, cut(shp, h1, h2), col)
        s1 = cyl((15.25, fy, fz + 4.0), base.Z, 1.5, 3.8)
        s2 = cyl((15.25, fy + 4.0, fz), base.Y, 1.5, 3.8)
        base.add("fly", side + "飞轮轮毂 M3 紧定顶丝 ×2", base.compound((s1, s2)), "#2c343b")


def add_mosfet_driver_board(base):
    """Add 4-channel opto-isolated MOSFET electromagnet driver board on right fork outer wall (Y=55..71.5)."""
    box, cyl = base.box, base.cylinder
    # 4x M3 standoffs (Y = 55.0..58.0) on right fork plate
    for sx in (-29.0, 29.0):
        for sz in (246.0, 280.0):
            base.add("electronics", "MOS 驱动板 M3 隔离柱", cyl((sx, 55.0, sz), base.Y, 2.75, 3.0), "#c8a96e")
    # PCB (66 x 1.6 x 42 mm, X=-33..33, Y=58.0..59.6, Z=242..284)
    base.add("electronics", "4路光耦隔离 MOS 驱动板 PCB · 28 g 预算",
             box(-33.0, 58.0, 242.0, 66.0, 1.6, 42.0), "#2e7d5b")
    # Screw terminals + optocouplers + MOSFET envelope (Y=59.6..71.1, clears Y=74.5 right cover by 3.4 mm)
    base.add("electronics", "MOS 驱动板端子与器件包络",
             box(-31.0, 59.6, 244.0, 62.0, 11.5, 38.0), "#3f5b69")


def _poly_prism_z(pts_uv, z0, dz):
    wire = BRepBuilderAPI_MakeWire()
    n = len(pts_uv)
    for i in range(n):
        p1 = gp_Pnt(pts_uv[i][0], pts_uv[i][1], z0)
        p2 = gp_Pnt(pts_uv[(i + 1) % n][0], pts_uv[(i + 1) % n][1], z0)
        wire.Add(BRepBuilderAPI_MakeEdge(p1, p2).Edge())
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(0, 0, dz)).Shape()


def _poly_prism_x(pts_vz, x0, dx):
    wire = BRepBuilderAPI_MakeWire()
    n = len(pts_vz)
    for i in range(n):
        p1 = gp_Pnt(x0, pts_vz[i][0], pts_vz[i][1])
        p2 = gp_Pnt(x0, pts_vz[(i + 1) % n][0], pts_vz[(i + 1) % n][1])
        wire.Add(BRepBuilderAPI_MakeEdge(p1, p2).Edge())
    return BRepPrimAPI_MakePrism(BRepBuilderAPI_MakeFace(wire.Wire()).Face(), gp_Vec(dx, 0, 0)).Shape()


def _frustum_x(x0: float, half0: float, x1: float, half1: float, cy: float = 0.0, cz: float = DOCK_Z):
    """Exact 4-sided square frustum along local X from x0 (half-width half0) to x1 (half-width half1)."""
    loft = BRepOffsetAPI_ThruSections(True, True)
    for x, h in ((x0, half0), (x1, half1)):
        pts = [(cy - h, cz - h), (cy + h, cz - h), (cy + h, cz + h), (cy - h, cz + h)]
        w = BRepBuilderAPI_MakeWire()
        for i in range(4):
            p1 = gp_Pnt(x, pts[i][0], pts[i][1])
            p2 = gp_Pnt(x, pts[(i + 1) % 4][0], pts[(i + 1) % 4][1])
            w.Add(BRepBuilderAPI_MakeEdge(p1, p2).Edge())
        loft.AddWire(w.Wire())
    loft.Build()
    return loft.Shape()


def add_magnet_only(base, transform, side, front_station, group):
    """Add P34/18 (Ø34x18) electromagnet seated inside the monolithic dock housing."""
    cyl, cut, ring = base.cylinder, base.cut, base.ring
    axis = base.X
    x = front_station - MAGNET_DEPTH
    housing = cut(
        cyl((x, 0, DOCK_Z), axis, MAGNET_RADIUS, MAGNET_DEPTH - 1.4),
        cyl((x - 0.1, 0, DOCK_Z), axis, 2.05, 6.6),
    )
    face_x = front_station - 1.4
    shell = ring((face_x, 0, DOCK_Z), axis, MAGNET_RADIUS, 12.6, 1.4)
    center = cyl((face_x, 0, DOCK_Z), axis, 10.0, 1.4)
    isolation = ring((face_x, 0, DOCK_Z), axis, 12.6, 10.0, 1.10)
    for detail, solid, color in [
        ("电磁铁本体", housing, MAGNET_CASE),
        ("电磁铁磁极面", base.compound((shell, center)), POLE_FACE),
        ("电磁铁隔磁环", isolation, INSULATOR),
    ]:
        base.add(group, side + detail, transform(solid), color)


def build_docks(base):
    """Build 100% monolithic integrated 4-way magnetic arms (zero separate collars or M3 lock screws!):
      - Left/Right (±Y): 1 identical monolithic chamfered rectangular housing + full-width integral double V-rails
                         + 30-deg center anti-X-shear detent bump/pocket (Left upright, Right flipped 180 deg).
      - Front (+X):      Monolithic closed-box arm + 4-sided Female Frustum Cavity (clears battery Z<=268.2 & hatch Z>=321).
      - Rear (-X):       Fixed fork + monolithic ±30-deg swivel head with 4-sided Male Frustum (magnet flush at frustum top).
    """
    box, cut, cyl, fuse, ring = base.box, base.cut, base.cylinder, base.fuse, base.ring
    # Symmetric mounting flange (Z=283..307, centered at DOCK_Z=295) + thickened root shoulder (no downward Z=275 obstruction!)
    build_face = cut(
        fuse(
            box(0, -21.0, 283.0, 7.0, 42.0, 24.0),
            box(7.0, -10.5, 283.0, 6.0, 21.0, 24.0),
        ),
        *dock_fasteners(base, -0.5, 8.0, 2.15),
    )

    for side, x, y, yaw in DOCKS:
        def transform(solid, _x=x, _y=y, _yaw=yaw):
            return place(solid, _x, _y, yaw=_yaw)

        face_station = FACE_OFFSET - max(abs(x), abs(y))
        magnet_mount = face_station - MAGNET_DEPTH
        if side in ("左", "右"):
            # Monolithic Left/Right Arm + Rectangular Housing + Integral Double V-Rails + 30-deg Center Detent!
            u_face = face_station - 0.4   # 82.6 mm
            u_back = magnet_mount - 2.0   # 63.0 mm (2.0 mm solid rear wall behind P34/18!)
            z_top = DOCK_Z + 20.5
            z_bot = DOCK_Z - 20.5
            rail_len = 42.0

            stem = box(5.0, -10.0, DOCK_Z - 11.0, u_back - 5.0, 20.0, 22.0)
            # Smooth rear transition taper from 20x22 beam (u=55) to 42x48 rectangular head (u=63)
            head_taper = _frustum_x(55.0, 11.0, u_back, 21.0)
            head_block = box(u_back, -rail_len / 2, DOCK_Z - 24.0, u_face - u_back, rail_len, 48.0)

            # Top Male V-tongue protruding +3.0 mm past face (u_face -> face_station + 3.0) + 23-deg beveled ends
            male_tongue = base.side_plate([
                (u_face - 1.0, z_top - 2.4),
                (u_face, z_top - 2.4),
                (face_station + 3.0, z_top - 0.6),
                (face_station + 3.0, z_top + 0.6),
                (u_face, z_top + 2.4),
                (u_face - 1.0, z_top + 2.4),
            ], -rail_len / 2, rail_len)
            nose_cut_pos = _poly_prism_z(
                [(u_face, 21.0), (face_station + 3.8, 13.0), (face_station + 3.8, 22.0)],
                z_top - 4.0, 8.0,
            )
            nose_cut_neg = _poly_prism_z(
                [(u_face, -21.0), (face_station + 3.8, -22.0), (face_station + 3.8, -13.0)],
                z_top - 4.0, 8.0,
            )
            male_tongue = cut(male_tongue, nose_cut_pos, nose_cut_neg)
            # Center 30-deg Anti-X-Shear Detent Bump on Male V-tongue tip (v in [-3.5, +3.5], u -> face_station + 3.8)
            detent_bump = _poly_prism_z([
                (face_station + 2.9, -3.5),
                (face_station + 3.8, -1.5),
                (face_station + 3.8,  1.5),
                (face_station + 2.9,  3.5),
            ], z_top - 0.55, 1.10)

            # Bottom Female V-groove recessed 3.4 mm behind face (u_face -> face_station - 3.4) + flared ends
            female_groove_cut = base.side_plate([
                (u_face + 0.6, z_bot - 2.65),
                (u_face, z_bot - 2.45),
                (face_station - 3.4, z_bot - 0.65),
                (face_station - 3.4, z_bot + 0.65),
                (u_face, z_bot + 2.45),
                (u_face + 0.6, z_bot + 2.65),
            ], -rail_len / 2 - 1.0, rail_len + 2.0)
            funnel_cuts = []
            for sv in (-1.0, 1.0):
                for sz in (-1.0, 1.0):
                    pts = [
                        (sv * 13.0, z_bot + sz * 2.45),
                        (sv * 22.0, z_bot + sz * 3.60),
                        (sv * 22.0, z_bot + sz * 2.00),
                    ]
                    if sv * sz < 0:
                        pts.reverse()
                    funnel_cuts.append(_poly_prism_x(pts, face_station - 3.5, 4.2))
            # Center 30-deg Anti-X-Shear Detent Pocket recessed 1.2 mm deeper into Female groove floor (u -> face_station - 4.6)
            detent_pocket = _poly_prism_z([
                (face_station - 3.3, -4.0),
                (face_station - 4.6, -1.7),
                (face_station - 4.6,  1.7),
                (face_station - 3.3,  4.0),
            ], z_bot - 0.95, 1.90)

            mag_pocket = cyl((magnet_mount - 0.05, 0, DOCK_Z), base.X, MAGNET_RADIUS + 0.15, MAGNET_DEPTH + 1.0)
            axial_bore = cyl((-0.5, 0, DOCK_Z), base.X, 4.0, magnet_mount - 3.5)
            m4_hole = cyl((magnet_mount - 5.0, 0, DOCK_Z), base.X, 2.2, 6.0)

            arm = cut(
                fuse(build_face, stem, head_taper, head_block, male_tongue, detent_bump),
                female_groove_cut, *funnel_cuts, detent_pocket, mag_pocket, axial_bore, m4_hole,
            )
            if side == "右":
                # 100% IDENTICAL single part: flip 180 deg around local X so Top=Female, Bottom=Male!
                arm = place(arm, rot_x=180.0, pivot=(0.0, 0.0, DOCK_Z))
            base.add("dock", side + "电磁连接一体式V槽支臂", transform(arm), ARM)
            m4_mag = fuse(cyl((magnet_mount - 4.0, 0, DOCK_Z), base.X, 2.0, 10.0),
                          cyl((magnet_mount - 6.5, 0, DOCK_Z), base.X, 3.4, 2.5))
            base.add("dock", side + "电磁铁背面 M4×10 紧固件", transform(m4_mag), "#8296a2")
            add_magnet_only(base, transform, side, face_station, "dock")

        elif side == "前":
            # Monolithic Front Closed-Box Arm + 4-Sided Female Frustum Cavity (Z=270.2..319.8, clears battery & hatch!)
            u_back = magnet_mount - 2.0   # 50.0 mm
            u_lip = face_station + 8.4    # 78.4 mm (8.4 mm deep receiving cavity, 0.6 mm shy of rear 9.0 mm frustum base!)
            stem = box(5.0, -10.0, DOCK_Z - 11.0, u_back - 5.0, 20.0, 22.0)
            head_taper = _frustum_x(42.0, 11.0, u_back, 24.8)
            cavity_outer = box(u_back, -24.8, DOCK_Z - 24.8, u_lip - u_back, 49.6, 49.6)
            # 4-sided tapered receiving cavity (floor 39.2x39.2 at u=70.0 -> mouth 45.2x45.2 at u=78.4, 0.40 mm clearance!)
            cavity_cut = _frustum_x(face_station - 0.1, 19.6, u_lip + 0.4, 22.75)
            mag_pocket = cyl((magnet_mount - 0.05, 0, DOCK_Z), base.X, MAGNET_RADIUS + 0.15, MAGNET_DEPTH + 1.0)
            axial_bore = cyl((-0.5, 0, DOCK_Z), base.X, 4.0, magnet_mount - 3.5)
            m4_hole = cyl((magnet_mount - 5.0, 0, DOCK_Z), base.X, 2.2, 6.0)

            arm = cut(
                fuse(build_face, stem, head_taper, cavity_outer),
                cavity_cut, mag_pocket, axial_bore, m4_hole,
            )
            base.add("dock", "前电磁连接一体支臂 · 四面母棱台凹槽", transform(arm), ARM)
            m4_mag = fuse(cyl((magnet_mount - 4.0, 0, DOCK_Z), base.X, 2.0, 10.0),
                          cyl((magnet_mount - 6.5, 0, DOCK_Z), base.X, 3.4, 2.5))
            base.add("dock", "前电磁铁背面 M4×10 紧固件", transform(m4_mag), "#8296a2")
            add_magnet_only(base, transform, side, face_station, "dock")

        else:
            # Rear Fixed Fork Bracket + Monolithic ±30-deg Swivel Head with 4-Sided Male Frustum!
            pivot = abs(PIVOT_X) - abs(x)
            stem = box(5.0, -10.0, DOCK_Z - 12.0, pivot - 19.0, 20.0, 24.0)
            ears = []
            for z in (DOCK_Z - 12.0, DOCK_Z + 6.8):
                lug = fuse(box(pivot - 14.0, -10.0, z, 14.0, 20.0, 5.2),
                           cyl((pivot, 0, z), base.Z, 10.0, 5.2))
                ears.append(cut(lug, cyl((pivot, 0, z), base.Z, 3.15, 5.2)))
            stops = [
                box(pivot - 14.0, 9.0, DOCK_Z - 6.8, 7.0, 1.0, 13.6),
                box(pivot - 14.0, -10.0, DOCK_Z - 6.8, 7.0, 1.0, 13.6),
            ]
            rear_wire_bore = cyl((-0.5, 0, DOCK_Z), base.X, 3.2, pivot - 13.0)
            bracket = cut(fuse(build_face, stem, *ears, *stops), rear_wire_bore)
            base.add("dock", "后电磁连接闭口支臂 · 固定叉耳与±30°限位", transform(bracket), ARM)

            swivel_z = DOCK_Z - 6.5
            u_back = magnet_mount - 2.0   # 50.0 mm (2.0 mm behind magnet rear, clears fork ears at u=48.0!)
            u_fbase = face_station - 9.4  # 60.6 mm (9.0 mm tall male frustum up to u=69.6!)
            stop_tooth = box(pivot - 12.2, -2.5, swivel_z, 4.2, 5.0, 13.0)
            rear_backing = box(u_back, -22.4, DOCK_Z - 22.4, u_fbase - u_back, 44.8, 44.8)
            male_frustum = _frustum_x(u_fbase, 22.4, face_station - 0.4, 19.2)
            head = fuse(
                cyl((pivot, 0, swivel_z), base.Z, 9.2, 13.0),
                stop_tooth,
                box(pivot, -8.0, swivel_z, u_back - pivot + 1.0, 16.0, 13.0),
                rear_backing,
                male_frustum,
            )
            head = cut(
                head,
                cyl((pivot, 0, swivel_z - 0.2), base.Z, 4.0, 13.4),  # Ø8 bushing seat
                cyl((pivot, 0, DOCK_Z), base.X, 3.75, magnet_mount - pivot - 2.5),  # axial Ø7.5 wrench/wire bore!
                cyl((magnet_mount - 3.5, 0, DOCK_Z), base.X, 2.2, 4.0),  # M4 center hole
                cyl((magnet_mount - 0.05, 0, DOCK_Z), base.X, MAGNET_RADIUS + 0.15, MAGNET_DEPTH + 1.0),  # P34/18 pocket
            )
            base.add("rearHead", "后磁头闭口一体摆臂 · 外凸四棱台", transform(head), ARM)
            bushing = ring((pivot, 0, swivel_z), base.Z, 3.95, 3.05, 13.0)
            base.add("rearHead", "后磁头耐磨衬套 Ø8×Ø6", transform(bushing), "#d4a65a")
            m4_rear = fuse(cyl((magnet_mount - 2.5, 0, DOCK_Z), base.X, 2.0, 8.0),
                           cyl((magnet_mount - 5.0, 0, DOCK_Z), base.X, 3.4, 2.5))
            base.add("rearHead", "后电磁铁背面 M4×8 紧固件", transform(m4_rear), "#8296a2")
            add_magnet_only(base, transform, side, face_station, "rearHead")
            pin = cut(
                fuse(cyl((pivot, 0, DOCK_Z - 14.2), base.Z, 3.0, 27.0),
                     cyl((pivot, 0, DOCK_Z + 12.0), base.Z, 4.7, 1.4)),
                ring((pivot, 0, DOCK_Z - 13.6), base.Z, 3.2, 2.4, 1.1),
            )
            base.add("dock", "后磁头 Ø6 竖直钢销（含卡簧槽）", transform(pin), "#c0a375")
            base.add("dock", "后磁头轴端防脱环（E型卡簧）",
                     transform(ring((pivot, 0, DOCK_Z - 13.55), base.Z, 4.6, 2.45, 1.0)), "#8a9aa1")
        for across in (-14.5, 14.5):
            for z in (289.0, 301.0):
                bolt = fuse(cyl((-4.8, across, z), base.X, 2, 11.8),
                            cyl((7, across, z), base.X, 3.4, 2.5))
                base.add("dock", side + "连接座 M4 紧固件", transform(bolt), "#8296a2")


def volume_overlap(base, first, second, b1, b2):
    if any(min(b1[k + 3], b2[k + 3]) - max(b1[k], b2[k]) < 0.01 for k in range(3)):
        return 0.0
    common = BRepAlgoAPI_Common(first, second)
    if not common.IsDone():
        raise ValueError("Intersection check failed")
    return base.volume(common.Shape())


def check_mating_pair(base, records, transform):
    fixed = [(name, shape, base.shape_bounds(shape)) for _, name, shape, _ in records]
    other = []
    for _, name, shape, _ in base.PARTS:
        moved = transform(shape)
        other.append((name, moved, base.shape_bounds(moved)))
    overlaps = []
    for n1, a, aabb in fixed:
        for n2, b, bbb in other:
            if (v := volume_overlap(base, a, b, aabb, bbb)) > 0.15:
                overlaps.append((n1, n2, round(v, 4)))
    return overlaps


def validate_single(base, original):
    collisions = base.check_assembly(base.PARTS)
    if collisions:
        raise ValueError(f"Static assembly overlaps: {collisions}")
    print("  [OK] Single-robot static interference check passed.", flush=True)

    motion = {}
    fixed = [entry for entry in base.PARTS if entry[0] != "rearHead"]
    moving = [entry for entry in base.PARTS if entry[0] == "rearHead"]
    fixed_bounds = [(name, shape, base.shape_bounds(shape)) for _, name, shape, _ in fixed]
    for angle in range(-PIVOT_LIMIT, PIVOT_LIMIT + 1, 5):
        rotated = [(name, place(shape, yaw=angle, pivot=(PIVOT_X, 0, 0))) for _, name, shape, _ in moving]
        overlaps = []
        for n1, a in rotated:
            aabb = base.shape_bounds(a)
            for n2, b, bbb in fixed_bounds:
                if (v := volume_overlap(base, a, b, aabb, bbb)) > 0.15:
                    overlaps.append((n1, n2, round(v, 4)))
        if overlaps:
            raise ValueError(f"Rear yaw {angle} deg overlap: {overlaps}")
        motion[str(angle)] = overlaps
    print("  [OK] Rear yaw sweep (-30..+30 deg) with shear collars passed.", flush=True)

    pitch = 2 * FACE_OFFSET
    # Check side-by-side (latched at y=pitch with 30-deg detent seated + sliding hover y=pitch+0.5!) AND front-to-rear frustum!
    pairs = {
        "side_by_side": check_mating_pair(base, base.PARTS, lambda s: place(s, y=pitch)),
        "side_by_side_slide_in": check_mating_pair(base, base.PARTS, lambda s: place(s, x=-15.0, y=pitch + 0.5)),
        "side_by_side_slide_out": check_mating_pair(base, base.PARTS, lambda s: place(s, x=15.0, y=pitch + 0.5)),
    }
    pivot = (PIVOT_X, 0, 0)
    for angle in (-PIVOT_LIMIT, 0, PIVOT_LIMIT):
        articulated = [*fixed, *(("rearHead", name, place(shape, yaw=angle, pivot=pivot), color)
                                 for _, name, shape, color in moving)]
        theta = math.radians(angle)
        dx, dy = -pitch * math.cos(theta), -pitch * math.sin(theta)
        pairs[f"front_to_rear_{angle:+}"] = check_mating_pair(
            base, articulated, lambda s: place(s, dx, dy, yaw=angle, pivot=pivot))
    if any(pairs.values()):
        raise ValueError(f"Mated robot overlaps: {pairs}")
    print("  [OK] Mated robot pairs (side-by-side V-groove+detent & front-to-rear frustum) passed.", flush=True)

    # NEW: Verify M7 battery drawer + Tattu 6S battery slide straight out along +X with ZERO collision!
    batt_moving = [(n, s) for _, n, s, _ in base.PARTS if "M7_" in n or n.startswith("Tattu 6S")]
    batt_static = [(n, s, base.shape_bounds(s)) for _, n, s, _ in base.PARTS
                   if "M7_" not in n and not n.startswith("Tattu 6S")]
    batt_sweep = {}
    for dx in (15.0, 35.0, 60.0, 85.0):
        ov = []
        for n1, s1 in batt_moving:
            ms = place(s1, x=dx)
            mb = base.shape_bounds(ms)
            for n2, s2, sb in batt_static:
                if (v := volume_overlap(base, ms, s2, mb, sb)) > 0.15:
                    ov.append((n1, n2, round(v, 4)))
        if ov:
            raise ValueError(f"Battery drawer slide-out dx={dx} mm overlap: {ov}")
        batt_sweep[str(int(dx))] = ov
    print("  [OK] Battery drawer + 6S battery forward slide-out sweep (+15..+85 mm) passed.", flush=True)

    clear_x, clear_y, clear_z = CLEAR_STORAGE
    front_path = base.box(-clear_x / 2, -clear_y / 2, FRONT_OPENING[0] + 1,
                          clear_x / 2 + FACE_OFFSET + 6, clear_y, clear_z)
    path_bounds = base.shape_bounds(front_path)
    obstructed = []
    for group, name, shape, _ in base.PARTS:
        if group != "door" and (v := volume_overlap(base, shape, front_path, base.shape_bounds(shape), path_bounds)) > 0.15:
            obstructed.append((name, round(v, 4)))
    if obstructed:
        raise ValueError(f"Storage approach overlaps: {obstructed}")

    rotor_bounds = base.shape_bounds(base.compound(shape for group, _, shape, _ in original
                                                   if group in {"fly", "flyDrive"}))
    overhang = min(FACE_OFFSET + rotor_bounds[1], FACE_OFFSET - rotor_bounds[4])
    return {
        "static_interferences": collisions,
        "rear_yaw_deg": motion,
        "lateral_face_overhang_mm": round(overhang, 2),
        "front_storage_approach_interferences": obstructed,
        "battery_drawer_slide_out_interferences": batt_sweep,
        "mated_robot_interferences": pairs,
        "straight_coupled_axle_pitch_mm": pitch,
        "frustum_wall_clearance_mm": 0.40,
        "flat_roof_height_mm": ROOF_TOP,
    }


def mass_with_docks(base, mass_module):
    estimate_items = [
        ("frame" if any(k in name for k in ("承力支臂", "闭口箱形支臂", "闭口支臂", "一体式V槽支臂", "一体支臂", "磁头摆臂", "闭口摆臂", "一体摆臂", "抗剪止口")) else group, name, shape, color)
        for group, name, shape, color in base.PARTS
    ]
    data = mass_module.estimate(estimate_items)
    magnet_budget = {"电磁铁本体": MAGNET_MASS - 8, "电磁铁磁极面": 7.5, "电磁铁隔磁环": 0.5}
    for (group, name, shape, _), row in zip(base.PARTS, data["rows"]):
        row["group"] = group
        if "电磁铁" in name and not name.endswith("紧固件"):
            row["mass_g"] = next(w for p, w in magnet_budget.items() if name.endswith(p))
            row["basis"] = "P34/18（Ø34×18）24V 吸盘电磁铁，单件合计 83 g"
        elif "MOS 驱动板 PCB" in name:
            row["mass_g"] = 28.0
            row["basis"] = "4路光耦隔离 MOS 驱动模块预算"
        elif "MOS 驱动板端子" in name:
            row["mass_g"] = 0.0
            row["basis"] = "质量已计入 MOS 驱动板预算"
        elif name.endswith(("紧固件", "竖直钢销（含卡簧槽）", "轴端防脱环（E型卡簧）", "隔离柱")) or "紧定顶丝" in name:
            row["mass_g"] = base.volume(shape) * mass_module.STEEL
            row["basis"] = "金属件按实体体积估算"
        elif "耐磨衬套" in name:
            row["mass_g"] = base.volume(shape) * 8.5e-3
            row["basis"] = "铜合金衬套按实体体积估算"
    data.update(mass_module.total(data["rows"]))
    return data


def export_print_parts(base, output: Path):
    directory = output / "print_fit_check"
    directory.mkdir(exist_ok=True)
    for old_stl in directory.glob("*.stl"):
        old_stl.unlink()
    rows = ["文件\t零件\t打印朝向\t尺寸 mm"]
    for index, (_, name, shape, _) in enumerate(base.PARTS, 1):
        if not any(k in name for k in (
            "M1_", "M2_", "M3_", "M4_", "M5_", "M6_", "M7_",
            "闭口箱形支臂", "闭口支臂", "一体式V槽支臂", "一体支臂", "闭口摆臂", "一体摆臂", "抗剪止口",
            "齐平承力顶机身", "圆角储物底板", "储物舱门",
        )):
            continue
        orient = "默认平放"
        if "M6_" in name:
            rot = gp_Trsf()
            rot.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1, 0, 0)), math.pi)
            shape = BRepBuilderAPI_Transform(shape, rot, True).Shape()
            orient = "倒扣平放(Z=308贴热床,0支撑)"
        elif "M1_" in name:
            rot = gp_Trsf()
            rot.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1, 0, 0)), math.pi / 2 if "左" in name else -math.pi / 2)
            shape = BRepBuilderAPI_Transform(shape, rot, True).Shape()
            orient = "外侧面贴热床(0支撑)"
        elif "M2_后跨桥" in name:
            rot = gp_Trsf()
            rot.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 1, 0)), math.pi / 2)
            shape = BRepBuilderAPI_Transform(shape, rot, True).Shape()
            orient = "后端板贴热床(0支撑)"
        elif "M2_编码器" in name or "储物舱门" in name:
            rot = gp_Trsf()
            rot.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(0, 1, 0)), -math.pi / 2)
            shape = BRepBuilderAPI_Transform(shape, rot, True).Shape()
            orient = "平面躺放(0支撑)"
        elif "M5_" in name:
            rot = gp_Trsf()
            rot.SetRotation(gp_Ax1(gp_Pnt(), gp_Dir(1, 0, 0)), -math.pi / 2)
            shape = BRepBuilderAPI_Transform(shape, rot, True).Shape()
            orient = "电机板背面贴热床(0支撑)"
        elif "M7_" in name:
            orient = "底面平放(0支撑)"
        elif "闭口箱形支臂" in name or "闭口摆臂" in name:
            orient = "侧放/法兰贴床(层纹顺悬臂)"
        xmin, ymin, zmin, xmax, ymax, zmax = base.shape_bounds(shape)
        local = place(shape, -xmin, -ymin, -zmin)
        BRepMesh_IncrementalMesh(local, 0.12)
        stl = StlAPI_Writer()
        stl.ASCIIMode = False
        file = f"part_{index:03d}.stl"
        with chdir(directory):
            if not stl.Write(local, file):
                raise ValueError(f"STL write failed: {name}")
        size = " × ".join(f"{v:.2f}" for v in (xmax - xmin, ymax - ymin, zmax - zmin))
        rows.append(f"{file}\t{name}\t{orient}\t{size}")
    (directory / "parts.tsv").write_text("\n".join(rows) + "\n", encoding="utf-8-sig")


# ============================================================================
# Part 2: Ultra-Thin 2x2 SPMT Turntable Bridge (Total Cargo Height = 425.0 mm)
# ============================================================================
def build_and_verify_spmt_bridge(base, single_mass_kg: float, output: Path):
    box, cyl, cut, fuse = base.box, base.cylinder, base.cut, base.fuse
    z_axis = base.Z
    coords = [(-160.0, -160.0), (-160.0, 160.0), (160.0, -160.0), (160.0, 160.0)]

    # 1. Ultra-thin 2x2 bridge plate (Z = 400..410 mm, 496 x 470 mm rounded)
    plate = rounded_prism(248.0, 235.0, 14.0, ROOF_TOP, BRIDGE_THK)
    # 4 weight-relief pockets centered over each robot (staying outside the Ø230 central turntable)
    for rx, ry in coords:
        # 4 downward locating bosses dropping 2.1 mm into each 144x118x2.5 mm quick-mount recess (0.4 mm gap)
        boss = rounded_prism(RECESS_L / 2 - 0.6, RECESS_W / 2 - 0.6, RECESS_R - 0.5, ROOF_TOP - 2.1, 2.1)
        plate = fuse(plate, place(boss, rx, ry, 0))
        # 4 locating dowel pins per robot (Ø5.7 engaging Ø6.2 holes, 3.6 mm drop into 4.0 mm hole)
        for dx in (-DOWEL_X, DOWEL_X):
            for dy in (-DOWEL_Y, DOWEL_Y):
                pin = cyl((rx + dx, ry + dy, ROOF_TOP - RECESS_DEPTH - 3.6), z_axis, 2.85, 6.1)
                plate = fuse(plate, pin)
        # Weight-relief hole in outer corner of each robot pad
        relief = cyl((rx + (36 if rx > 0 else -36), ry + (28 if ry > 0 else -28), ROOF_TOP - 3.0), z_axis, 24.0, BRIDGE_THK + 4.0)
        plate = cut(plate, relief)

    # 2. Low-profile planar thrust turntable (Ø230 x 10 mm, Z = 410..420 mm)
    turntable_outer = cut(
        cyl((0, 0, ROOF_TOP + BRIDGE_THK), z_axis, TURNTABLE_R, TURNTABLE_H),
        cyl((0, 0, ROOF_TOP + BRIDGE_THK - 1), z_axis, 55.0, TURNTABLE_H + 2),
    )

    # 3. 5 mm Shore 50A elastomer compliance + anti-slip pad (Ø240 x 5 mm, Z = 420..425 mm)
    pad = cyl((0, 0, ROOF_TOP + BRIDGE_THK + TURNTABLE_H), z_axis, ELASTOMER_R, ELASTOMER_H)

    # Verify zero interference between bridge/dowels and the 4 actual flat-top robot roofs!
    robot_roofs = [shape for _, name, shape, _ in base.PARTS if "齐平承力顶机身" in name]
    placed_roofs = [place(robot_roofs[0], rx, ry, 0) for rx, ry in coords]
    bridge_bounds = base.shape_bounds(plate)
    static_bridge_ov = 0.0
    for rf in placed_roofs:
        static_bridge_ov += volume_overlap(base, plate, rf, bridge_bounds, base.shape_bounds(rf))

    # Dynamic clearance check: cargo plate (680 x 620 x 30 mm) at Z = 425 mm across 15 Yaw x Tilt poses
    cargo_plate = box(-340, -310, SPMT_TOP_Z, 680, 620, 30.0)
    dyn_checks = []
    for yaw_deg in (0, 30, -30, 45, -45):
        for tilt_deg in (0, 2.5, -2.5):
            rot_cargo = place(cargo_plate, rot_x=tilt_deg, yaw=yaw_deg, pivot=(0, 0, SPMT_TOP_Z))
            cb = base.shape_bounds(rot_cargo)
            ov = volume_overlap(base, rot_cargo, plate, cb, bridge_bounds)
            dyn_checks.append({
                "turntable_yaw_deg": yaw_deg,
                "cargo_tilt_deg": tilt_deg,
                "cargo_vs_bridge_overlap_mm3": round(ov, 4),
                "pass": ov < 0.05,
            })

    # Export full 2x2 SPMT Ultra-Thin Bridge STEP (4 simplified-outer robots + exact bridge + turntable + pad)
    # Use the actual flat-top roof, floor, wheel, and docks from base.PARTS for all 4 robots!
    spmt_parts = []
    keep_groups = {"wheel", "frame", "body", "roof", "door", "dock", "rearHead"}
    for idx, (rx, ry) in enumerate(coords, 1):
        for grp, name, shp, col in base.PARTS:
            if grp in keep_groups:
                spmt_parts.append((grp, f"R{idx}_{name}", place(shp, rx, ry, 0), col))
    spmt_parts.append(("bridge", "超薄 2×2 SPMT 跨桥板 (Z400-410)", plate, BRIDGE_COLOR))
    spmt_parts.append(("turntable", "低矮平面推力转盘 Ø230×10 (Z410-420)", turntable_outer, TURNTABLE_COLOR))
    spmt_parts.append(("pad", "5mm Shore 50A 弹性微摆防滑垫 (Z420-425)", pad, PAD_COLOR))

    base.GROUPS.update({
        "bridge": ("超薄 2×2 SPMT 跨桥板", BRIDGE_COLOR, (0, 0, 80)),
        "turntable": ("低矮平面推力转盘 Ø230×10", TURNTABLE_COLOR, (0, 0, 140)),
        "pad": ("5mm Shore 50A 弹性微摆防滑垫", PAD_COLOR, (0, 0, 190)),
    })
    spmt_compound = base.compound(p[2] for p in spmt_parts)
    base.write_step(output / BRIDGE_STEP, "GyroRoll R1B 2x2 Ultra-Thin SPMT Bridge (425 mm)", spmt_compound, spmt_parts)
    print(f"  [OK] Exported {BRIDGE_STEP} (total cargo height = {SPMT_TOP_Z:.1f} mm)", flush=True)

    # Quantitative mechanics comparison: Old Dome+Saddle (519 mm) vs New Flat-Top Ultra-Thin (425 mm)
    g = 9.81
    a_brake = 2.0
    # Cargo 40 kg/unit (80 kg SPMT dual), cargo height 260 mm -> CG at deck + 130 mm
    cg_old = (519.0 + 130.0) / 1000.0  # 0.649 m
    cg_new = (SPMT_TOP_Z + 130.0) / 1000.0  # 0.555 m
    sf_tip_old = (0.160 * g) / (a_brake * cg_old)
    sf_tip_new = (0.160 * g) / (a_brake * cg_new)

    # Full-deck contact area per robot: rounded 180x154 minus 4 dowel holes
    deck_area_mm2 = 180.0 * 154.0 - (4.0 - math.pi) * (CORNER_RADIUS ** 2) - 4 * math.pi * (DOWEL_R ** 2)
    bridge_mass_g = base.volume(plate) * 1e-3 * 2.70  # 6061-T6 aluminum

    return {
        "step_file": BRIDGE_STEP,
        "cargo_deck_height_mm": SPMT_TOP_Z,
        "height_reduction_vs_dome_saddle_mm": round(519.0 - SPMT_TOP_Z, 1),
        "bridge_plate_mass_g_al6061": round(bridge_mass_g, 1),
        "flat_deck_bearing_area_per_robot_mm2": round(deck_area_mm2, 1),
        "static_bridge_vs_roof_overlap_mm3": round(static_bridge_ov, 4),
        "all_dynamic_checks_passed": all(c["pass"] for c in dyn_checks),
        "dynamic_checks_count": len(dyn_checks),
        "dynamic_checks": dyn_checks,
        "anti_tipping_sf_2ms2_old_519mm": round(sf_tip_old, 2),
        "anti_tipping_sf_2ms2_new_425mm": round(sf_tip_new, 2),
        "anti_tipping_improvement_pct": round((sf_tip_new / sf_tip_old - 1.0) * 100.0, 1),
        "single_robot_mass_kg": round(single_mass_kg, 3),
    }


def main(source: Path, output: Path):
    source = source.resolve()
    sys.path.insert(0, str(source))
    import build as base
    import mass as mass_module

    output.mkdir(parents=True, exist_ok=True)
    base.configure_flywheel_transmission(20, 40, 273, 8)
    base.PARTS.clear()
    base.GROUPS.update({
        "roof": ("齐平承力顶机身与载荷沉槽", ROOF_COLOR, (0, 0, 95)),
        "dock": ("四向电磁连接件与抗剪止口", ARM, (0, 55, 10)),
        "rearHead": ("后侧转动磁头与抗剪止口", ARM, (-52, 0, 10)),
    })

    print("Building GyroRoll R1B Flat-Top 4-Way Magnetic variant...", flush=True)
    base.make_wheel()
    make_drive_with_fallback(base, source)
    base.make_frame()
    base.make_flywheels(base.stock_flywheel_parts())
    base.make_electronics()
    original = list(base.PARTS)
    base.make_cargo_body()
    reference = mass_module.estimate(base.PARTS)
    reference.pop("rows")
    base.PARTS[:] = original
    base.GROUPS.pop("deck", None)

    install_dock_anchors(base)
    add_mosfet_driver_board(base)
    build_flat_cabin(base)
    build_docks(base)

    for _, name, shape, _ in base.PARTS:
        if not BRepCheck_Analyzer(shape).IsValid() or base.volume(shape) <= 0:
            raise ValueError(f"Invalid CAD solid: {name}")

    checks = validate_single(base, original)
    assembly = base.compound(entry[2] for entry in base.PARTS)
    base.write_step(output / SINGLE_STEP, "GyroRoll R1B flat-top 4-way magnetic", assembly, base.PARTS)
    mass = mass_with_docks(base, mass_module)

    (output / "mass_properties.json").write_text(json.dumps(
        {"units": {"mass": "g", "position": "mm"}, "before": reference, "after": mass},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "clearance.json").write_text(json.dumps(checks, ensure_ascii=False, indent=2), encoding="utf-8")

    # Build offline interactive 3D viewer (reusing src/magnetic/viewer.html.in!)
    data = {
        "groups": {gid: {"title": name, "color": color, "explode": vector}
                   for gid, (name, color, vector) in base.GROUPS.items()},
        "parts": [dict(group=g, name=n, color=c, **base.mesh(s)) for g, n, s, c in base.PARTS],
        "bounds": base.shape_bounds(assembly),
        "wheelCenterDistance": round(base.WHEEL_C, 2),
        "wheelBeltLength": base.WHEEL_BELT_LENGTH,
        "beltWidth": base.BELT_WIDTH,
        "groundZ": base.WHEEL_Z - base.WHEEL_DIAMETER / 2,
        "flywheel": base.flywheel_dimensions(),
        "baselineMass": reference,
        "mass": {k: v for k, v in mass.items() if k != "rows"},
        "battery": next(row for row in mass["rows"] if row["part"].startswith("Tattu")),
        "cargo": {"clear": CLEAR_STORAGE, "floor": base.CABIN_FLOOR, "roofRadius": 0, "roofEquator": ROOF_TOP},
        "dock": {"pivot": [PIVOT_X, 0, DOCK_Z], "yawLimit": PIVOT_LIMIT,
                 "faceOffset": FACE_OFFSET, "overhang": checks["lateral_face_overhang_mm"],
                 "diameter": 2 * MAGNET_RADIUS, "depth": MAGNET_DEPTH},
    }
    tpl = (SOURCE / "magnetic" / "viewer.html.in").read_text(encoding="utf-8")
    tpl = tpl.replace("磁吸拱顶版", "齐平顶四向磁吸版")
    tpl = tpl.replace("GyroRoll_R1B_magnetic_dome.step", SINGLE_STEP)
    tpl = tpl.replace("半球底径 × 高度", "齐平载荷沉槽（mm）")
    tpl = tpl.replace(
        "document.querySelector('#roof-size').textContent=`Ø${cad.cargo.roofRadius*2} × ${cad.cargo.roofRadius} mm`;",
        "document.querySelector('#roof-size').textContent='144 × 118 × 2.5 mm · 4×Ø6.2定位孔';"
    )
    lib = source / "viewer_lib"
    three = (lib / "three.min.js").read_text(encoding="utf-8")
    license_text = (lib / "three-LICENSE.txt").read_text(encoding="utf-8")
    html = tpl.replace("/* THREE_BUNDLE */", "/*\n" + license_text + "\n*/\n" + three)
    html = html.replace("/* CAD_DATA */", json.dumps(data, ensure_ascii=False, separators=(",", ":")))
    (output / "index.html").write_text(html, encoding="utf-8")
    export_print_parts(base, output)

    # Part 2: Build & verify Ultra-Thin 2x2 SPMT Bridge (425 mm)
    print("Building & verifying Ultra-Thin 2x2 SPMT Bridge (425 mm)...", flush=True)
    spmt_res = build_and_verify_spmt_bridge(base, mass["mass_g"] / 1000.0, output)
    (output / "spmt_verification.json").write_text(json.dumps(spmt_res, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps({
        "single_parts": len(base.PARTS),
        "single_mass_g": round(mass["mass_g"], 1),
        "single_cog_mm": [round(v, 2) for v in mass["center_mm"]],
        "single_bounds_mm": [round(v, 1) for v in data["bounds"]],
        "spmt_summary": {k: v for k, v in spmt_res.items() if k != "dynamic_checks"},
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    main(args.base, args.output.resolve())
