"""Build the standalone offline 4-Robot Golden Minimum 10-Scenario Interactive 3D Story Demo."""

from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TEMPLATE = HERE / "demo.html.in"
THREE_JS = ROOT / "src" / "viewer_lib" / "three.min.js"
OUTPUT = ROOT / "cad" / "four_robot_demo" / "index.html"


def main() -> None:
    html = TEMPLATE.read_text(encoding="utf-8")
    three = THREE_JS.read_text(encoding="utf-8")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(html.replace("/* THREE_BUNDLE */", three, 1), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
