"""Build the standalone offline 3D interactive viewer for the Ultra-Thin 2x2 SPMT Turntable Bridge."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMPLATE = HERE / "bridge_viewer.html.in"
THREE_JS = ROOT / "src" / "viewer_lib" / "three.min.js"
OUTPUT = ROOT / "cad" / "magnetic_flat" / "spmt_bridge_viewer.html"


def main() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    three = THREE_JS.read_text(encoding="utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html.replace("/* THREE_BUNDLE */", three, 1), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
