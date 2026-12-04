"""Render the compact, full-width hardware figure at its printed size."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "src/paper_experiments"))
import make_fig2_hardware as hw
import matplotlib.pyplot as plt


def main():
    parts = hw.load_or_build_buckets()
    for part in parts.values():
        dx, dy, dz = part["exp"]
        part["exp"] = [1.05 * dx, 1.05 * dy, 0.62 * dz]

    width = 7.16 * 72
    panel = width / 3
    height = 112
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42})
    fig = plt.figure(figsize=(width / 72, height / 72), dpi=350)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.imshow([[[1., 1., 1.]]], extent=(0, width, height, 0), zorder=0)

    # Label positions in PDF points within each panel. Leaders start on the side
    # facing the model and terminate on a visible pixel of the specified part.
    views = [
        ("(a) Assembled module", "0.54 -0.48 0.365", "0.66 0.75 0.0 -0.20 0.18 0.96", [
            ("Flat load\ndeck", "cabin_roof", .21, .08, 45, 28),
            ("Front frustum\nport", "dock_f_arm", .77, .70, 123, 71),
            ("V-groove\nport", "dock_l_arm", .18, .83, 44, 64),
            ("Drive wheel", "wheel_tire", .79, .75, 120, 98)]),
        ("(b) Front exploded view", "0.80 -0.75 0.54", "0.69 0.72 0.0 -0.23 0.22 0.95", [
            ("Deck shell\n& hatch", "cabin_roof", .18, .3, 43, 26),
            ("Battery\npack", ["M7_drawer", "elec_batt"], .82, .44, 132, 72),
            ("Roll flywheels\n(2:1 belt)", "fly_gold_l", .22, .76, 44, 99),
            ("Wheel motor\n& 3:1 belt", "wheel_belt", .71, .72, 117, 98)]),
        ("(c) Rear exploded view", "-0.80 0.75 0.54", "-0.69 -0.72 0.0 0.23 -0.22 0.95", [
            ("Electromagnet", ["dock_r_pole", "dock_r_ins"], .20, .38, 33, 33),
            ("Rear swivel\nhead (±30°)", ["rhead_arm", "rhead_bush"], .80, .24, 128, 28),
            ("Control\nPCBs", "elec_mos", .22, .55, 37, 66),
            ("Flywheel\nmotor", "m6c12_motor", .70, .62, 132, 92)])]

    for i, (title, pos, axes, labels) in enumerate(views):
        image, anchor, _, (x0, y0, x1, y1) = hw.render_view(
            parts, i > 0, 760, 620, pos, axes, rear_view=(i == 2))
        left = i * panel
        center = left + panel / 2
        scale = 94 / (y1 - y0)
        ox = center - (x0 + x1) / 2 * scale
        oy = 62 - (y0 + y1) / 2 * scale
        crop = image[y0:y1+1, x0:x1+1]
        ax.imshow(crop, extent=(ox+x0*scale, ox+(x1+1)*scale,
                                oy+(y1+1)*scale, oy+y0*scale), zorder=0)
        ax.text(center, 5.5, title, size=9, ha="center", va="center")
        for name, keys, uq, vq, label_x, ty in labels:
            u, v = anchor(keys, uq, vq)
            tx = left + label_x
            px, py = ox + u * scale, oy + v * scale
            inward = 1 if tx < center else -1
            if name.startswith("Rear swivel"):
                ax.plot([tx + 8, px], [ty + 9, py], color="#475569", lw=.52, zorder=2)
            else:
                ax.plot([tx + 2 * inward, tx + 5 * inward, px], [ty, ty, py],
                        color="#475569", lw=.52, zorder=2)
            ax.plot(px, py, "o", ms=2.2, mfc="#28394a", mec="white", mew=.42, zorder=3)
            ax.text(tx, ty, name, size=8, ha="right" if inward == 1 else "left",
                    va="center", linespacing=1)
    ax.set_xlim(0, width)
    ax.set_ylim(height, 0)
    fig.savefig(HERE / "source/figures/fig2_hardware.pdf", dpi=420)
    plt.close(fig)


if __name__ == "__main__":
    main()
