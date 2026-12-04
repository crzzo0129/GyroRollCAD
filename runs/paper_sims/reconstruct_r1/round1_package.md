# SwarmCycle 重构第一轮交稿包（新图 1 + 新英文摘要 + 一页结果提纲）

保存位置：`runs/paper_sims/reconstruct_r1/`（尚未改动 `paper/swarmcycles/` 正式稿件）。

## 1. 新标题与新英文摘要

**Title:** `SwarmCycle: Reconfigurable Locomotion with Collectives of Balancing Unicycles`

**Abstract:**
How identical wheeled robots connect---where links sit and which relative motions they permit---determines how the collective balances and steers. We investigate this principle with \textsc{SwarmCycle}, identical two-motor balancing unicycles whose asymmetric magnetic waist pairs rigid lateral V-groove ports with one passive $\pm 30^\circ$ rear yaw hinge on a frustum port. Without hinge actuators, this port geometry encodes outer-link release: docking modules side by side forms a wide differential-drive axle, docking them end to end forms a narrow articulated chain, and releasing only the outer longitudinal link in a $2\times 2$ grid opens a locked cycle into a pure-rolling off-axle tractor--trailer tree. In deterministic $1$\,kHz full-CAD MuJoCo simulation under one shared LQR architecture, lateral coupling widens the roll support base ($|y_G|<U/2$, static tipping angle $\approx 38^\circ$), turns flywheels off, raises the largest recovered $40$\,ms lateral impulse $42\times$ ($0.10\to 4.2$\,Nms), and unlocks upright zero-speed differential steering across all $8/8$ velocity commands (versus $4/8$ for lean-steering solo and longitudinal-chain formations). During a $90^\circ$ grid turn, outer-link release cuts mean tire-contact lateral slip $35\times$ ($62.4\to 1.8$\,mm/s), peak torque $5.2\times$, and motor copper loss $125\times$ ($45.0\to 0.36$\,W; $136\times$ with matched active front wheels), then passively re-enters the $3$\,mm capture gap in $0.59$\,m (predicted $0.63$\,m) on straight exits; the permanently acyclic T-formation ($3+1$) supports $10$\,kg deck loads through turns on $2$ of $8$ active wheels and hauls $30$--$40$\,kg straight under tipping-limited braking. Real tire compliance, magnetic capture/re-latching reliability, state-estimation noise, and full DC bus energy remain unverified in simulation and form the focus of our ongoing four-prototype hardware validation.

**Intro Opening:**
A fleet of balancing unicycles could explore separate routes in parallel and regroup where a load needs more support than one module can provide. How the modules connect would then matter along the route: a single-file chain could pass through a narrow opening, while a side-by-side row could turn in place on the far side. This raises a basic mechanical question: for the same group of balancing unicycles, how do the placement of links and the relative degrees of freedom they allow reshape how the collective balances and turns?

## 2. 新图 1

- 矢量文件：`runs/paper_sims/reconstruct_r1/fig1_locomotion_modes.pdf`
- 预览图像：`runs/paper_sims/reconstruct_r1/fig1_locomotion_modes.png`
- 生成脚本：`src/paper_experiments/make_fig1_locomotion_modes.py`

**Caption:**
Locomotion modes of \textsc{SwarmCycle} (schematic; all curved poses follow exact off-axle kinematics with $L_a{=}128$\,mm, $L_b{=}192$\,mm). Top: the same four modules (A--D, identical scale) form an articulated chain ($N{\times}1$) when docked end to end---threading an S-bend with visible rear-wheel off-tracking---or a rigid differential-drive axle ($1{\times}N$) when docked side by side (inset: upright zero-speed steering via $v_R\neq v_L$). Bottom: a single module leans by $\phi$ to turn, a T-formation ($3{+}1$) turns with a trailing wheel while supporting loads on its rigid front axle, and a switchable grid ($2{\times}2$) releases only its outer link in motion to pivot about the retained inner hinge without tire scrub. Quantitative benchmarks in Sec.~\ref{sec:results} compare $N{\le}4$ formations ($3{\times}1$ chain, $1{\times}2$ pair, $2{\times}2$ grid, and $3{+}1$ T).

## 3. 一页结果提纲与关键实测/补跑数据

1. **连接方向与低速机动（Fig. 3 + 展开的表 II，来源 `bench.json` / `solo.json`）**
   - Solo & Chain ($3\times 1$)：均仅通过 `4/8` 指令，`spin` ($\omega_z$ RMSE `0.500`)、`rev_turn` (`0.415`) 失败，`turn_L` 因 $v=0.6 < v_{\mathrm{crit}}$ 失速（$v_x$ RMSE `0.281` / `0.317`）；
   - Pair ($1\times 2$)：横向刚接拉开至 $U=320\text{ mm}$（$|y_G|<U/2$，静倾覆角 $37.7^\circ$），飞轮关（$0\text{ W}$），`8/8` 全部达标（`turn_L` $\omega_z$ RMSE `0.001`、`spin` `0.003`、`rev_turn` `0.001`），$40\text{ ms}$ 侧向冲量恢复 $4.2\text{ Nms}$ vs. Solo $0.10\text{ Nms}$ ($42\times$)。
   - Grid ($2\times 2$)：`8/8` 达标（直行锁紧、前进弯外侧释放、`spin` 与 `rev_turn` 拆为两对 $1\times 2$）。
   - T ($3+1$)：前进非自旋 `6/8` 包络内 $\omega_z$ RMSE $\le 0.002$、$P_w=0.040\text{ W/module}$；强制 `spin` 撞 $\pm 30^\circ$ 限位（$21.8\text{ W}$），`rev_turn` 失败（$\omega_z$ RMSE `0.574`, $18.6\text{ W}$）。

2. **方阵弯中切换（Fig. 4 核心对照，含刚补跑的轮端触地侧滑 + 同主动轮消融）**
   - 窗口：全弯 $[2.00, 5.93]\text{ s}$，稳态 $[2.30, 5.93]\text{ s}$，指令 $v=0.60\text{ m/s}, \omega_z=0.40\text{ rad/s}$：
     - `locked (4w skid)`：转角 $84.4^\circ$，触地侧滑 `62.4 mm/s`（累计 `237.1 mm/wheel`），峰值转矩 `1.584 Nm`，铜耗 `45.04 W`；
     - `locked (2w front skid，同主动轮消融)`：转角 $81.0^\circ$，触地侧滑 `60.4 mm/s`（累计 `222.9 mm/wheel`），转矩饱和 `1.800 Nm`，铜耗 `49.34 W`；
     - `locked (2w front 同控制器消融)`：卡死仅转 $3.1^\circ$，转矩饱和 `1.798 Nm`，铜耗 `63.05 W`；
     - `outer-released (2w front)`：转角 $91.6^\circ$，触地侧滑 **`1.8 mm/s`**（累计 **`6.7 mm/wheel`**，**降 35×**），峰值转矩 `0.307 Nm`（降 5.2×），铜耗 `0.36 W`（降 **125× / 136×**）。
   - 直道重锁：出弯铰角 $13.58^\circ$、间隙 $77.2\text{ mm}$，直行 `0.588 m`（`0.983 s`）回到 `< 3.0 mm` 并由仿真器开启 `weld` 约束（理论预测 `0.63 m`）。

3. **载荷与运动模式相容性（Fig. 5，来源 `transport_demo.json`）**
   - Solo：$0.8\text{ kg}$ 舱内/顶板直行（滑移 $\le 0.02\text{ mm}$）；Pair：$2.5\text{ kg}$ 转弯 + $2.0\text{ kg}$ 推行；
   - Locked Grid：$10\text{ kg}$ 地面箱体直立推行 $1.44\text{ m}$（稳态俯仰 $-0.01^\circ$，$0.415\text{ Nm}$）；
   - T ($3+1$)：刚性货物置 $1\times 3$ 前轴、尾轮自由铰接，$10\text{ kg}$ 弯道（$0.40\text{ rad/s}$，峰值铰角 $14.65^\circ$，滑移 $0.09\text{ mm}$）；受制动倾覆边界限制直行牵引 $30\text{--}40\text{ kg}$（$\le 0.5\text{ m/s}^2$；$30\text{ kg}$ 在 $1.0\text{ m/s}^2$ 倾覆）。

4. **三项技术问题修正**
   - 精确偏轴 $R_{\min}$：T 后轴中心 `0.59 m`（前轴 `0.61 m`），Grid 后轴中心 `0.75 m`（内轮 `0.59 m`），理论铰角预测 $13.66^\circ$ / $14.64^\circ$ 与仿真 $<14^\circ$ / $14.65^\circ$ 高度吻合；
   - 明确交代重锁仿真为端口中心距 `< 3.0 mm` 触发 `eq_active=1`；
   - 硬件验证拆分侧滑、峰值转矩、磁铁功耗与整机直流母线能量。
