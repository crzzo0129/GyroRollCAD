# GyroRoll R1B（齐平顶四向磁吸版）MuJoCo 动力学模型

本目录包含直接从最新 167 零件 CAD 总装（[`cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step`](../cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step) + [`cad/magnetic_flat/mass_properties.json`](../cad/magnetic_flat/mass_properties.json)，所有 3D 打印支架与外壳按 PETG `1.27 g/cm³ × 85%` / `100%` 统计）自动生成的高保真 **MuJoCo MJCF 模型**。

- **整机质量**：`5.499 kg`（接地系质心 `[+0.91, -0.37, 207.11] mm`）
- **整机主惯量 `I_com`**：`[0.05933, 0.05894, 0.03428] kg·m²`（MuJoCo 与 CAD 误差 `1.35e-7 kg·m²`）

## 文件清单

| 文件 | 说明 |
|---|---|
| [`gyroroll_r1b.xml`](gyroroll_r1b.xml) | 独立机器人 MJCF 模型（可直接 `<include>` 到多机编队或跨桥场景） |
| [`scene.xml`](scene.xml) | 即开即用的单机仿真场景（含地面、光照、三视角相机） |
| [`inertia_summary.json`](inertia_summary.json) | 7 个运动学刚体的精确质量、质心、完整 3×3 惯量张量及主惯量 |
| [`verification_report.json`](verification_report.json) | MuJoCo 与 CAD 惯量及解析拉格朗日模型的交叉校验结果 |
| [`preview.png`](preview.png) | MuJoCo 离屏渲染三视图（前斜、左侧、后斜） |
| `meshes/*.stl` | 米制二进制 STL 可视化网格（13 组）+ 精确凸包圆冠胎碰撞网格（`wheel_tire_collision.stl`，96×20） |

## 快速启动

```bash
# 1. 打开 MuJoCo 交互式可视化界面
python -m mujoco.viewer --mjcf=mujoco/scene.xml

# 2. 若修改了 CAD 或质量参数，一键重新生成并校验
python src/dynamics/extract_inertia.py
python src/dynamics/dynamics_model.py
python src/mujoco/build_mujoco.py
python src/mujoco/verify_mujoco.py
```

## 运动学树与约束设计

坐标系采用**接地坐标系**（SI 单位 `kg, m, rad, N·m`）：`+X` 向前（双飞轮轴向）、`+Y` 向左（主滚动轮轴向）、`+Z` 向上（地面接触点 $Z=0$）。

1. **`chassis`**（`<freejoint name="root"/>`）：机身承力骨架、齐平载荷顶机身、电池/树莓派/ODrive/MOS 驱动板、前/左/右磁吸连接件、电机定子。
2. **`wheel`**（`wheel_joint`，绕 $+Y$ 铰接于 `(0, 0, 0.0875)`）：Ø175×50 圆冠胎 + 铝轮毂 + Ø12 轮轴 + 60T 从动带轮。碰撞体采用精确参数化**凸包圆冠面**（$R_m=62.5\text{ mm}, r_c=25.0\text{ mm}$），保证横滚时接地点侧移 $\Delta y_c = -r_c\phi$ 与解析模型一致。
3. **`wheel_motor_rotor`**（`wheel_motor_joint`，绕 $+Y$ 铰接于 `(0, -0.0286, 0.2559)`）：20T 主动轮、法兰适配件及 SteadyWin DD9015-1 外转子惯量（$2.8\times 10^{-4}\text{ kg}\cdot\text{m}^2$），通过 `<equality><joint>` 以 **$N_w = 3.0$** 刚性耦合至 `wheel_joint`。
4. **`flywheel_left` / `flywheel_right`**（`flywheel_left_joint` / `flywheel_right_joint`，绕 $+X$ 铰接于 `(0, ±0.090, 0.1841)`）：左右 Ø100 成品惯性轮 + Ø8 轴 + 40T 从动轮。
5. **`flywheel_motor_rotor`**（`flywheel_motor_joint`，绕 $+X$ 铰接于 `(0, 0, 0.1975)`）：共用 20T 主动中间轴及 MAD M6C12 外转子惯量（$1.0\times 10^{-4}\text{ kg}\cdot\text{m}^2$），通过两条 `<equality><joint>` 以 **$N_f = 2.0$** 同步耦合至左右飞轮（自动还原反作用力矩折减系数 $M_{12}/M_{22}=0.800$ 与三维陀螺进动耦合）。
6. **`rear_head`**（`rear_head_joint`，绕 $+Z$ 铰接于 `(-0.128, 0, 0.2925)`，限位 `±30°`）：后置摆动磁头（摆臂、衬套、P34/18 电磁铁与抗剪止口）。

## 执行器与传感器

- **执行器**（直接为电机轴力矩，含真实峰值限幅）：
  - `wheel_motor`（`wheel_motor_joint`）：`±1.8 N·m`（经 $N_w=3.0$ 对应轮端 `±5.4 N·m`）
  - `flywheel_motor`（`flywheel_motor_joint`）：`±1.6 N·m`（经 $N_f=2.0$ 对应双飞轮合计 `±3.2 N·m`）
- **传感器**：`imu_quat` / `imu_gyro` / `imu_accel`（位于 CAD 真实 IMU 坐标），以及全部 6 个内部铰链的 `jointpos` / `jointvel`。
- **功能 Site**：`imu_site`、`payload_deck`（$Z=0.3975\text{ m}$）、`dock_front` / `dock_rear` / `dock_left` / `dock_right`（四向磁极面中心，便于多机磁吸仿真扩展）。
