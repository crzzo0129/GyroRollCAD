"""Package Report.md, all offline interactive 3D HTML demos, STEP models, and JSON reports into a teacher-ready folder + ZIP."""

from __future__ import annotations

from pathlib import Path
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
PKG_NAME = "GyroRoll_R1B_Swarm_Report_Package"
RELEASE_DIR = ROOT / "release"
PKG_DIR = RELEASE_DIR / PKG_NAME
ZIP_PATH = RELEASE_DIR / f"{PKG_NAME}.zip"

PORTAL_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>GyroRoll R1B 全员同构货运集群 · 实验报告与交互 3D 展示包</title>
<style>
:root{
  color-scheme:dark;
  --bg:#0d141c;--panel:#14202c;--card:#192836;--line:#2a3e51;
  --ink:#ebf3f7;--muted:#9ab0c4;--accent:#f4b46e;--teal:#68e0c9;--blue:#67b7ff;--ok:#6de39b;
}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.6 "Segoe UI","Microsoft YaHei",system-ui,sans-serif}
.wrap{max-width:1080px;margin:0 auto;padding:28px 20px 56px}
.hero{
  background:linear-gradient(135deg,#132231,#182c3f);
  border:1px solid var(--line);border-radius:14px;padding:24px 26px;margin-bottom:24px;
}
.hero h1{margin:0 0 8px;font-size:23px;letter-spacing:.01em}
.hero h1 span{color:var(--teal);font-weight:500;font-size:15px;margin-left:10px}
.hero p{margin:0;color:#c7d8e6;max-width:860px}
.badges{display:flex;flex-wrap:wrap;gap:8px;margin-top:14px}
.badge{font-size:12px;padding:3px 10px;border-radius:99px;background:#0f1a24;border:1px solid #2e485f;color:var(--accent)}
.badge.ok{color:var(--ok);border-color:rgba(109,227,155,.4)}

h2{font-size:16px;margin:26px 0 12px;color:var(--ink);display:flex;align-items:center;gap:8px}
h2::before{content:"";width:4px;height:16px;border-radius:2px;background:var(--accent);display:inline-block}

.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:14px}
.card{
  display:flex;flex-direction:column;justify-content:space-between;
  background:var(--card);border:1px solid var(--line);border-radius:11px;padding:16px;
  text-decoration:none;color:inherit;transition:transform .14s ease,border-color .14s ease,background .14s ease;
}
.card:hover{transform:translateY(-2px);border-color:var(--accent);background:#1f3142}
.c-top{display:flex;align-items:center;justify-content:space-between;gap:8px;margin-bottom:6px}
.c-title{font-weight:650;font-size:15px;color:var(--ink)}
.c-tag{font-size:11px;padding:2px 8px;border-radius:99px;background:#101a24;color:var(--teal);border:1px solid #2a4658;white-space:nowrap}
.c-desc{font-size:12.5px;color:var(--muted);margin:0 0 12px;line-height:1.5}
.c-go{font-size:12.5px;font-weight:600;color:var(--accent)}

.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:10px;margin-top:12px}
.kpi{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.kpi .k-val{font-size:20px;font-weight:700;color:var(--teal)}
.kpi .k-lbl{font-size:12px;color:var(--muted);margin-top:2px}

.files{background:var(--panel);border:1px solid var(--line);border-radius:11px;padding:14px 16px}
.file-row{display:flex;align-items:center;justify-content:space-between;gap:12px;padding:7px 0;border-bottom:1px solid #223446;font-size:13px}
.file-row:last-child{border-bottom:0}
.file-row a{color:var(--blue);text-decoration:none;font-weight:600}
.file-row a:hover{text-decoration:underline}
.file-row span{color:var(--muted);font-size:12px}
footer{margin-top:28px;color:var(--muted);font-size:12px;text-align:center}
</style>
</head>
<body>
<div class="wrap">
  <section class="hero">
    <h1>GyroRoll R1B 全员同构货运集群 <span>实验总结与离线 3D 交互展示包</span></h1>
    <p>本展示包完全离线运行（无需联网或安装插件），包含收敛后的<b>「R1B 齐平顶四向磁吸版」</b>单机完整 CAD、<b>1×2 / 2×2 超薄 SPMT 旋转托盘跨桥</b>、<b>基础拼接与货运全方案仿真</b>、<b>Zipper 双链动态网络非完整纯滚动仿真</b>以及 <b>OCP 干涉与地坪起伏偏载定量验证</b>。</p>
    <div class="badges">
      <span class="badge ok">100% 离线直接打开</span>
      <span class="badge">齐平顶 Z=400 mm · 载荷沉槽 + 公母抗剪止口</span>
      <span class="badge">解析圆冠 Ø175×50 轮胎</span>
      <span class="badge">SPMT 3D：仅 4 机实现 0 飞轮 0 侧滑</span>
    </div>
  </section>

  <h2>关键验证指标一览</h2>
  <div class="kpi-grid">
    <div class="kpi"><div class="k-val">0.000 mm³</div><div class="k-lbl">OCP 静态 / 扫角 / 15 姿态动态干涉</div></div>
    <div class="kpi"><div class="k-val">425.0 mm</div><div class="k-lbl">超薄跨桥+转盘载货面高度（-94 mm）</div></div>
    <div class="kpi"><div class="k-val">-76%</div><div class="k-lbl">5 mm 弹性垫降低磁铁剥离力（305→73 N）</div></div>
    <div class="kpi"><div class="k-val">仅 4 台</div><div class="k-lbl">SPMT 3D（前后各 1×2）0 飞轮 0 侧滑</div></div>
  </div>

  <h2>交互式三维仿真与 CAD 展示（点击直接打开）</h2>
  <div class="grid">
    <a class="card" href="demos/00_four_robot_story.html" style="border-color:rgba(244,180,110,.6)">
      <div>
        <div class="c-top"><span class="c-title">★ 00 · 4 机黄金最小集与连续协同 10 场景</span><span class="c-tag" style="color:#f4b46e">核心推荐</span></div>
        <p class="c-desc">固定 1～4 号同构机器人：涵盖「潜入 / T 型省 75% 电机 / 2×2 闭环跨沟 / 3 健救 1 残」四幕剧本，以及「场景 1/2/3/4/6/8」完整协同与一镜到底连续换任务。</p>
      </div>
      <div class="c-go">打开 4 机全场景演示 →</div>
    </a>

    <a class="card" href="demos/01_swarm_cargo_demo.html">
      <div>
        <div class="c-top"><span class="c-title">01 · 基础拼接与大件货运全方案仿真</span><span class="c-tag">10 种构型</span></div>
        <p class="c-desc">涵盖 1×3、3×1 蛇形、2×2 闭环、前对前/后对后，以及中空平板、U 型推拉和 SPMT 3A/3B/3C/3D（前后各 1×2 仅 4 机），均采用齐平顶 + 非完整运动学。</p>
      </div>
      <div class="c-go">打开 3D 交互仿真 →</div>
    </a>

    <a class="card" href="demos/02_zipper_network_demo.html">
      <div>
        <div class="c-top"><span class="c-title">02 · Zipper 单链与双链动态网络</span><span class="c-tag">非完整纯滚动</span></div>
        <p class="c-desc">对比 Zipper 单链（8 台交替差速）、同相密集拉链网（5U/4 处死锁）与镜像稀疏网（6U/2 处翼尖、前导转向、F=1 蟹行及“断 1 留 1”不断链过弯），含实测轮端侧滑率。</p>
      </div>
      <div class="c-go">打开 3D 交互仿真 →</div>
    </a>

    <a class="card" href="demos/03_robot_flat_cad.html">
      <div>
        <div class="c-top"><span class="c-title">03 · R1B 齐平顶四向磁吸单机 CAD</span><span class="c-tag">170 真实零件</span></div>
        <p class="c-desc">完整 170 零件三维总装预览：平顶快拆沉槽、四向公母同构抗剪止口、后置 ±30° 摆头、解析圆冠胎、双飞轮 2:1 传动、爆炸图与实时质心估算。</p>
      </div>
      <div class="c-go">打开单机 CAD 预览 →</div>
    </a>

    <a class="card" href="demos/04_spmt_1x2_bridge.html">
      <div>
        <div class="c-top"><span class="c-title">04 · 1×2 双车超薄跨桥与旋转托盘</span><span class="c-tag">少车原型首选</span></div>
        <p class="c-desc">支持一键切换「单组 2 车解剖」与「双组 4 车 SPMT」视角，展示 180×470×10 mm 跨桥、定位销钉、Ø170 平面推力转盘与 5 mm 弹性防滑垫。</p>
      </div>
      <div class="c-go">打开 1×2 托盘解剖 →</div>
    </a>

    <a class="card" href="demos/05_spmt_2x2_bridge.html">
      <div>
        <div class="c-top"><span class="c-title">05 · 2×2 四车超薄跨桥与旋转托盘</span><span class="c-tag">重载主力方案</span></div>
        <p class="c-desc">展示 2×2 闭环自锁单元顶部 425 mm 超薄跨桥、24 颗滚珠平面推力转盘及 5 mm Shore 50A 弹性垫，支持爆炸分解与仰视检查 16 颗定位销。</p>
      </div>
      <div class="c-go">打开 2×2 托盘解剖 →</div>
    </a>

    <a class="card" href="demos/06_support_mechanics_verify.html">
      <div>
        <div class="c-top"><span class="c-title">06 · 地坪起伏偏载与力学定量验证</span><span class="c-tag">实时力学求解</span></div>
        <p class="c-desc">实时调节货重、单轮地坪起伏 Δh 与急刹减速度，对比无弹性硬顶与 5 mm 弹性垫对四轮偏载率、Ø32 磁铁剥离力与抗倾覆安全系数的定量影响。</p>
      </div>
      <div class="c-go">打开力学验证面板 →</div>
    </a>
  </div>

  <h2>实验报告与可打开的 STEP 三维工程文件</h2>
  <div class="files">
    <div class="file-row"><div><a href="Report.md">Report.md</a> <span>完整 Markdown 实验与设计总结报告</span></div><span>Markdown</span></div>
    <div class="file-row"><div><a href="cad_step/GyroRoll_R1B_magnetic_flat.step" download>GyroRoll_R1B_magnetic_flat.step</a> <span>R1B 齐平顶四向磁吸版完整单机总装（170 零件）</span></div><span>STEP · 17.6 MB</span></div>
    <div class="file-row"><div><a href="cad_step/GyroRoll_R1B_1x2_Bridge.step" download>GyroRoll_R1B_1x2_Bridge.step</a> <span>1×2 双车超薄跨桥与旋转托盘总装（总高 425 mm）</span></div><span>STEP</span></div>
    <div class="file-row"><div><a href="cad_step/GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step" download>GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step</a> <span>2×2 四车超薄 SPMT 跨桥与旋转托盘总装（总高 425 mm）</span></div><span>STEP · 18.5 MB</span></div>
  </div>

  <footer>GyroRoll R1B Swarm Cargo Verification Package · 解压后双击任意 HTML 即可在 Chrome / Edge / Safari 离线查看</footer>
</div>
</body>
</html>
"""


def copy_and_fix_links(src: Path, dst: Path, replacements: list[tuple[str, str]]) -> None:
    text = src.read_text(encoding="utf-8")
    for old, new in replacements:
        text = text.replace(old, new)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text, encoding="utf-8")


def main() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    (PKG_DIR / "demos").mkdir(parents=True, exist_ok=True)
    (PKG_DIR / "cad_step").mkdir(parents=True, exist_ok=True)

    # 1. Write portal index.html & copy Report.md
    (PKG_DIR / "index.html").write_text(PORTAL_HTML, encoding="utf-8")
    shutil.copy2(ROOT / "Report.md", PKG_DIR / "Report.md")

    # 2. Copy all 7 offline interactive HTML demos with self-contained relative cross-links
    copy_and_fix_links(
        ROOT / "cad" / "four_robot_demo" / "index.html",
        PKG_DIR / "demos" / "00_four_robot_story.html",
        [
            ('href="../swarm_demo/index.html"', 'href="01_swarm_cargo_demo.html"'),
            ('href="../zipper_demo/index.html"', 'href="02_zipper_network_demo.html"'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "swarm_demo" / "index.html",
        PKG_DIR / "demos" / "01_swarm_cargo_demo.html",
        [
            ('href="../magnetic/index.html"', 'href="03_robot_flat_cad.html"'),
            ('href="../coupling/index.html"', 'href="../index.html"'),
            ('>四机中央车钩<', '>返回总览首页<'),
            ('>单机磁吸 CAD<', '>单机齐平版 CAD<'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "zipper_demo" / "index.html",
        PKG_DIR / "demos" / "02_zipper_network_demo.html",
        [
            ('href="../swarm_demo/index.html"', 'href="01_swarm_cargo_demo.html"'),
            ('href="../magnetic/index.html"', 'href="../index.html"'),
            ('>单机磁吸 CAD<', '>返回总览首页<'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "magnetic_flat" / "index.html",
        PKG_DIR / "demos" / "03_robot_flat_cad.html",
        [
            ('href="GyroRoll_R1B_magnetic_flat.step"', 'href="../cad_step/GyroRoll_R1B_magnetic_flat.step"'),
            ('href="README.md"', 'href="../index.html"'),
            ('>设计说明<', '>返回总览首页<'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "magnetic_flat" / "bridge_1x2_viewer.html",
        PKG_DIR / "demos" / "04_spmt_1x2_bridge.html",
        [
            ('href="GyroRoll_R1B_1x2_Bridge.step"', 'href="../cad_step/GyroRoll_R1B_1x2_Bridge.step"'),
            ('href="spmt_bridge_viewer.html"', 'href="05_spmt_2x2_bridge.html"'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "magnetic_flat" / "spmt_bridge_viewer.html",
        PKG_DIR / "demos" / "05_spmt_2x2_bridge.html",
        [
            ('href="GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step"', 'href="../cad_step/GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step"'),
            ('href="index.html"', 'href="../index.html"'),
            ('>单机齐平版 CAD<', '>返回总览首页<'),
        ],
    )
    copy_and_fix_links(
        ROOT / "cad" / "cargo_support_verify" / "index.html",
        PKG_DIR / "demos" / "06_support_mechanics_verify.html",
        [
            ('href="GyroRoll_R1B_2x2_Turntable_Simplified.step"', 'href="../cad_step/GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step"'),
            ('href="verification_report.json"', 'href="../cad_step/verification_report.json"'),
            ('href="../swarm_demo/index.html"', 'href="../index.html"'),
            ('>货运集群 Demo<', '>返回总览首页<'),
        ],
    )

    # 3. Copy STEP assemblies & JSON verification reports
    step_and_json = [
        ROOT / "cad" / "magnetic_flat" / "GyroRoll_R1B_magnetic_flat.step",
        ROOT / "cad" / "magnetic_flat" / "GyroRoll_R1B_1x2_Bridge.step",
        ROOT / "cad" / "magnetic_flat" / "GyroRoll_R1B_2x2_SPMT_UltraThin_Bridge.step",
        ROOT / "cad" / "magnetic_flat" / "clearance.json",
        ROOT / "cad" / "magnetic_flat" / "mass_properties.json",
        ROOT / "cad" / "magnetic_flat" / "spmt_verification.json",
        ROOT / "cad" / "magnetic_flat" / "bridge_1x2_verification.json",
        ROOT / "cad" / "cargo_support_verify" / "verification_report.json",
    ]
    for p in step_and_json:
        shutil.copy2(p, PKG_DIR / "cad_step" / p.name)

    # 4. Create ZIP archive
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for file in sorted(PKG_DIR.rglob("*")):
            if file.is_file():
                zf.write(file, file.relative_to(RELEASE_DIR))

    print(f"Package folder: {PKG_DIR}")
    print(f"Package ZIP:    {ZIP_PATH} ({ZIP_PATH.stat().st_size / (1024 * 1024):.2f} MB)")


if __name__ == "__main__":
    main()
