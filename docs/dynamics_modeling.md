# GyroRoll R1B（齐平顶四向磁吸版）动力学建模报告

> 本文档面向当前收敛构型 **`GyroRoll R1B 齐平顶四向磁吸版`**（[`cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step`](../cad/magnetic_flat/GyroRoll_R1B_magnetic_flat.step)），基于 OpenCascade 对 170 个实体零件逐件提取精确 3×3 惯量张量，建立单机纵向/横向非线性拉格朗日模型、直立线性化状态空间、三维陀螺耦合模型以及多机磁吸拓扑的动力学降维模型。
>
> **可复用工作流**：后续如调整 CAD 尺寸、配重、飞轮或减速比，只需重新运行以下两条命令（总耗时 < 5 s）即可自动更新全部惯量与线性化矩阵：
> ```bash
> python src/dynamics/extract_inertia.py   # 从 STEP + mass_properties.json 提取精确惯量 -> robot_params.json
> python src/dynamics/dynamics_model.py    # 生成线性化矩阵 (A, B)、极点与物理边界 -> dynamics_results.json
> ```

---

## 1. 坐标系、广义坐标与非完整约束

### 1.1 坐标系定义
以地面接触点为原点建立接地参考系 $O_g\text{-}XYZ$（与 CAD 坐标一致，仅竖直方向扣除接地偏移 $Z_{\text{ground}} = 90.0 - 87.5 = 2.5\text{ mm}$）：
* **$+X$ 轴**：前进方向（纵向），同时为**双飞轮及 M6C12 共用主动轴的自转轴**；
* **$+Y$ 轴**：机器人左侧（横向），同时为**主滚动轮及 DD9015-1 电机的自转轴**；
* **$+Z$ 轴**：竖直向上（偏航轴）。

### 1.2 广义坐标与驱动配置
单机完整位形由 7 个广义坐标描述：
$$\mathbf{q} = \begin{bmatrix} x_c & y_c & \psi & \phi & \theta & \alpha_w & \alpha_f \end{bmatrix}^T$$
* $(x_c, y_c)$：轮胎接地点在世界平面中的坐标；
* $(\psi, \phi, \theta)$：偏航角（Yaw，绕 $Z$）、横滚角（Roll，绕 $X$）、俯仰角（Pitch，绕 $Y$）；
* $\alpha_w$：滚动轮相对机身的转角（绕 $Y$），由 **SteadyWin DD9015-1** 经 20T→60T 同步带驱动，减速比 $N_w = 3.0$；
* $\alpha_f$：左右双飞轮相对机身的转角（绕 $X$，**双轮同向旋转**），由 **MAD M6C12 (150 KV)** 经双路 20T→40T 同步带驱动，减速比 $N_f = 2.0$。

### 1.3 圆冠胎非完整纯滚动约束
滚动轮为解析圆环面（圆冠）橡胶胎：外径 $2R_w = 175\text{ mm}$（$R_w = 87.5\text{ mm}$），胎冠截面半径 $r_c = 25.0\text{ mm}$，主环半径 $R_m = R_w - r_c = 62.5\text{ mm}$。纯滚动无滑移约束为：
$$\dot{x}_c \cos\psi + \dot{y}_c \sin\psi = R_w(\dot{\theta} + \dot{\alpha}_w)$$
$$-\dot{x}_c \sin\psi + \dot{y}_c \cos\psi = -r_c \dot{\phi}$$
其中第二式体现了圆冠胎横滚时的接地点侧移效应（正横滚角 $\phi>0$ 向右侧倾，接地点沿 $-Y$ 方向滚过 $r_c\phi$）。

---

## 2. 从 CAD 精确提取的刚体物理参数

通过 [`src/dynamics/extract_inertia.py`](../src/dynamics/extract_inertia.py) 将 STEP 全部 170 个实体与 [`cad/magnetic_flat/mass_properties.json`](../cad/magnetic_flat/mass_properties.json) 一一匹配（质心校验误差 < 1 mm），并按运动学从属关系分离各旋转子系统：

### 2.1 子系统质量与质心（接地坐标系）

| 子系统 | 质量 $m$ (kg) | 质心 $(x, y, z)$ (mm) | 运动学归属 |
|---|---:|---|---|
| 机身静止总成 (`chassis`) | 3.1689 | $(-3.4,\ -0.1,\ 273.3)$ | 随机身刚体运动 |
| 滚动轮旋转体 (`wheel_rotor`) | 1.3014 | $(0.0,\ -1.8,\ 87.5)$ | 绕 $Y$ 轴相对机身转角 $\alpha_w$（1:1） |
| 滚动电机端转子 (`wheel_motor_rotor`) | 0.0647 | $(0.0,\ -28.6,\ 255.9)$ | 绕 $Y$ 轴转角 $N_w\alpha_w$（$N_w=3.0$） |
| 双飞轮旋转体 (`flywheel_rotor`) | 0.7009 | $(9.3,\ 1.1,\ 184.1)$ | 绕 $X$ 轴相对机身转角 $\alpha_f$（1:1） |
| 飞轮主动轴总成 (`flywheel_motor_rotor`) | 0.1255 | $(15.6,\ 0.0,\ 197.5)$ | 绕 $X$ 轴转角 $N_f\alpha_f$（$N_f=2.0$） |
| **整机合计 (`full_robot`)** | **5.3614** | **$(-0.44,\ -0.73,\ 214.54)$** | 接地系质心高 $h_G = 0.21454\text{ m}$ |

### 2.2 精确惯量张量与转子等效惯量

* **整机质心惯量张量（锁定态）**：
  $$\mathbf{I}_{G} = \operatorname{diag}\!\left(0.065325,\ 0.064781,\ 0.030288\right)\ \text{kg}\cdot\text{m}^2$$
* **整机对地面接触点 $O_g$ 惯量张量**：
  $$\mathbf{I}_{O_g} = \operatorname{diag}\!\left(0.312107,\ 0.311561,\ 0.030292\right)\ \text{kg}\cdot\text{m}^2$$
* **俯仰子系统机身参数（不含轮端旋转体）**：
  * $m_b = 4.0599\text{ kg}$，$m_w = 1.3014\text{ kg}$，机身质心距轮轴高度 $l_b = 0.1678\text{ m}$，$I_{b,yy} = 0.032833\text{ kg}\cdot\text{m}^2$。
* **旋转轴惯量（CAD 精确值 + 电机外转子估算）**：
  * 滚动轮绕自身 $Y$ 轴：$I_w = 4.211\times 10^{-3}\text{ kg}\cdot\text{m}^2$；电机端 CAD + DD9015 转子估算（$2.8\times 10^{-4}$）得 $I_{wm} = 3.065\times 10^{-4}\text{ kg}\cdot\text{m}^2$，折算至轮轴 $I_{w,\text{eff}} = I_w + N_w^2 I_{wm} = 6.970\times 10^{-3}\text{ kg}\cdot\text{m}^2$。
  * 双飞轮绕自身 $X$ 轴（左右完全对称）：$I_f = 2 \times 3.10\times 10^{-4} = 6.20\times 10^{-4}\text{ kg}\cdot\text{m}^2$；共用轴 CAD + M6C12 转子估算（$1.0\times 10^{-4}$）得 $I_{fm} = 1.035\times 10^{-4}\text{ kg}\cdot\text{m}^2$，折算至飞轮轴 $I_{f,\text{eff}} = I_f + N_f^2 I_{fm} = 1.034\times 10^{-3}\text{ kg}\cdot\text{m}^2$，交叉耦合惯量 $I_{f,\text{cross}} = I_f + N_f I_{fm} = 8.27\times 10^{-4}\text{ kg}\cdot\text{m}^2$。

---

## 3. 纵向俯仰-滚动轮子系统（Pitch–Wheel, 2-DOF）

在直行或小横滚角附近，纵向运动可解耦为以 $\mathbf{q}_p = [\theta,\ \alpha_w]^T$ 为广义坐标的轮式倒立摆模型，其中轮心位移 $x_w = R_w(\theta + \alpha_w)$，机身质心位置 $x_b = x_w + l_b\sin\theta,\ z_b = R_w + l_b\cos\theta$。

### 3.1 非线性拉格朗日方程
$$\mathbf{M}_p(\theta)\begin{bmatrix}\ddot{\theta}\\\ddot{\alpha}_w\end{bmatrix} + \mathbf{C}_p(\theta,\dot{\theta}) + \mathbf{G}_p(\theta) = \begin{bmatrix}0\\\tau_w\end{bmatrix}$$
其中 $\tau_w = N_w \tau_{m,w}$ 为轮端等效驱动力矩，各矩阵元为：
$$M_{p,11}(\theta) = M_{\text{tot}} R_w^2 + m_b l_b^2 + 2 m_b R_w l_b \cos\theta + I_{b,yy} + I_w + I_{wm}$$
$$M_{p,12}(\theta) = M_{\text{tot}} R_w^2 + m_b R_w l_b \cos\theta + I_w + N_w I_{wm}$$
$$M_{p,22} = M_{\text{tot}} R_w^2 + I_w + N_w^2 I_{wm}$$
$$\mathbf{C}_p(\theta,\dot{\theta}) = \begin{bmatrix}-m_b R_w l_b \sin\theta\,\dot{\theta}^2 \\ -m_b R_w l_b \sin\theta\,\dot{\theta}^2\end{bmatrix}, \qquad \mathbf{G}_p(\theta) = \begin{bmatrix}-m_b g l_b \sin\theta \\ 0\end{bmatrix}$$

### 3.2 直立平衡点线性化（空载名义参数）
在 $\theta = 0$ 处，$\mathbf{M}_p(0) = \begin{bmatrix}0.311838 & 0.105777 \\ 0.105777 & 0.048018\end{bmatrix}$。取物理状态 $\mathbf{x}_p = [\theta,\ \dot{\theta},\ x_w,\ \dot{x}_w]^T$，输入 $u_p = \tau_w$：
$$\dot{\mathbf{x}}_p = \begin{bmatrix}
0 & 1 & 0 & 0 \\
84.7651 & 0 & 0 & 0 \\
0 & 0 & 0 & 1 \\
-9.7448 & 0 & 0 & 0
\end{bmatrix}\mathbf{x}_p + \begin{bmatrix}
0 \\ -28.0598 \\ 0 \\ 4.9135
\end{bmatrix}\tau_w$$
* **开环特征根**：$\lambda_p = \{0,\ 0,\ \pm 9.207\text{ rad/s}\}$（倒立摆发散时间常数 $\tau_{u,p} = 0.109\text{ s}$）。
* **驱动能力**：DD9015-1 经 $N_w=3.0$ 减速后轮端峰值力矩 $\tau_{w,\max} \approx 5.40\text{ N}\cdot\text{m}$，对应理论最大纵向加速度 $11.51\text{ m/s}^2$（> 1g），实际纵向极限受限于**室内地面轮胎附着系数 $\mu$**（而非电机力矩）。

---

## 4. 横向横滚-双飞轮子系统（Roll–Flywheel, 2-DOF）

### 4.1 圆冠胎滚动接触运动学与非线性方程
当机器人产生横滚角 $\phi$ 时，圆冠截面中心 $O_c$（距地高 $r_c = 25\text{ mm}$）沿 $-Y$ 水平滚动 $y_c = -r_c\phi$，整机质心距 $O_c$ 的距离为 $h_c = h_G - r_c = 189.54\text{ mm}$：
$$y_G(\phi) = -r_c\phi - h_c\sin\phi, \qquad z_G(\phi) = r_c + h_c\cos\phi$$
由此导出精确的 2-DOF 非线性拉格朗日方程（$\mathbf{q}_r = [\phi,\ \alpha_f]^T$，输入 $\tau_f = N_f \tau_{m,f}$）：
$$\mathbf{M}_r(\phi)\begin{bmatrix}\ddot{\phi}\\\ddot{\alpha}_f\end{bmatrix} + \begin{bmatrix}-M_{\text{tot}} r_c h_c \sin\phi\,\dot{\phi}^2 \\ 0\end{bmatrix} + \begin{bmatrix}-M_{\text{tot}} g h_c \sin\phi \\ 0\end{bmatrix} = \begin{bmatrix}0\\\tau_f\end{bmatrix}$$
其中：
$$M_{r,11}(\phi) = I_{r,xx,\text{free}} + M_{\text{tot}}\left(r_c^2 + h_c^2 + 2 r_c h_c \cos\phi\right) + I_f + I_{fm}$$
$$M_{r,12} = I_f + N_f I_{fm}, \qquad M_{r,22} = I_f + N_f^2 I_{fm}$$

> **圆冠胎几何效应**：由于 $h_c = h_G - r_c$，重力倾覆刚度 $M_{\text{tot}} g h_c$ 比点接触窄轮降低了 $r_c / h_G = \mathbf{11.65\%}$，显著缓和了横滚倒立摆的发散速度。

### 4.2 直立平衡点线性化（空载，当前 $N_f = 2.0$）
在 $\phi = 0$ 处，$\mathbf{M}_r(0) = \begin{bmatrix}0.312204 & 0.000827 \\ 0.000827 & 0.001034\end{bmatrix}$。因 $\alpha_f$ 为循环坐标，取状态 $\mathbf{x}_r = [\phi,\ \dot{\phi},\ \dot{\alpha}_f]^T$：
$$\dot{\mathbf{x}}_r = \begin{bmatrix}
0 & 1 & 0 \\
31.9994 & 0 & 0 \\
-25.5924 & 0 & 0
\end{bmatrix}\mathbf{x}_r + \begin{bmatrix}
0 \\ -2.5671 \\ 969.181
\end{bmatrix}\tau_f$$
* **开环特征根**：$\lambda_r = \{0,\ \pm 5.657\text{ rad/s}\}$（发散时间常数 $\tau_{u,r} = 0.177\text{ s}$，比俯仰慢 63%）。
* **传动惯量耦合效率**：$M_{r,12}/M_{r,22} = \frac{I_f + N_f I_{fm}}{I_f + N_f^2 I_{fm}} = \mathbf{0.800}$，即在 $N_f=2.0$ 时，约 20% 的电机力矩消耗于加速电机自身转子与共用主动轴，等效反作用于机身的峰值横滚力矩为 $2.56\text{ N}\cdot\text{m}$。

---

## 5. 物理边界与关键结构设计发现

利用不稳定特征模态投影与力矩平衡，可直接给出不依赖具体控制器的**横滚最大可恢复倾角解析上界**：
$$\phi_{\max,\text{mom}} = \frac{I_{f,\text{cross}}\,\omega_{f,\max}}{M_{r,11}(0)\,\omega_{nr}}, \qquad \phi_{\max,\tau} = \arcsin\!\left(\frac{(M_{r,12}/M_{r,22})\,\tau_{f,\max}}{M_{\text{tot}} g h_c}\right)$$

| 飞轮传动比 | 顶部载荷 (kg) | 总质量 (kg) | 质心高 $h_G$ (mm) | $\omega_{np}$ (rad/s) | $\omega_{nr}$ (rad/s) | **角动量极限 $\phi_{\max,\text{mom}}$** | 力矩极限 $\phi_{\max,\tau}$ | 主瓶颈 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **20T→40T ($N_f=2.0$, 当前)** | 0 | 5.36 | 214.5 | 9.21 | 5.66 | **3.98°** | 14.88° | 飞轮角动量 |
| 20T→40T ($N_f=2.0$, 当前) | 2 | 7.36 | 280.6 | 8.53 | 5.01 | **1.91°** | 7.97° | 飞轮角动量 |
| 20T→40T ($N_f=2.0$, 当前) | 5 | 10.36 | 331.8 | 9.24 | 4.77 | **1.07°** | 4.71° | 飞轮角动量 |
| **24T→24T ($N_f=1.0$, 1:1)** | 0 | 5.36 | 214.5 | 9.21 | 5.66 | **6.96°** | 9.24° | 飞轮角动量 |
| 24T→24T ($N_f=1.0$, 1:1) | 2 | 7.36 | 280.6 | 8.53 | 5.01 | **3.33°** | 4.97° | 飞轮角动量 |
| 24T→24T ($N_f=1.0$, 1:1) | 5 | 10.36 | 331.8 | 9.24 | 4.77 | **1.88°** | 2.94° | 飞轮角动量 |

> **关键工程发现（供后续模型迭代参考）**：
> 1. **当前横滚恢复的唯一瓶颈是飞轮角动量（转速×惯量），而非电机力矩**：在 20T→40T ($N_f=2.0$) 下，力矩裕度达 $14.88^\circ$，但飞轮在 6S（22.2 V）下可用最高转速被压低至 ~1415 RPM，导致空载角动量极限仅 **$3.98^\circ$**，顶部载 2 kg 货时仅 **$1.91^\circ$**。
> 2. **改为 1:1（如 24T→24T）可立竿见影提升 75% 横滚恢复裕度**：空载 $\phi_{\max,\text{mom}}$ 从 $3.98^\circ$ 增至 **$6.96^\circ$**，且力矩极限仍有 $9.24^\circ$，传动惯量耦合效率由 80% 提升至 ~100%。
> 3. **增大飞轮外缘惯量**（如改用实心钢外圈或加大外径）是提升单机载货抗扰能力的最直接手段；这也从动力学上印证了集群方案中“先拼接锁 Roll、再载重货”的必然性。

---

## 6. 三维陀螺耦合与稳态倾斜转弯

当机器人在三维空间同时运动时，旋转部件的角动量产生交叉陀螺力矩 $\boldsymbol{\tau}_{\text{gyro}} = \boldsymbol{\omega}_B \times (\mathbf{H}_f + \mathbf{H}_w)$：
* **双飞轮陀螺耦合**（因双轮**同向**旋转，角动量叠加不抵消）：在 $\omega_f = 1000\text{ RPM}$ 时，$H_f = I_{f,\text{cross}}\omega_f = 0.0866\text{ N}\cdot\text{m}\cdot\text{s}$。
  * 偏航转弯（$\dot{\psi} = 1\text{ rad/s}$）产生俯仰扰动力矩 $\tau_{y,\text{gyro}} = \dot{\psi} H_f = \mathbf{0.0866\text{ N}\cdot\text{m}}$（相对俯仰驱动力矩 5.4 N·m 仅 1.6%，极易抑制）；
  * 俯仰摆动（$\dot{\theta} = 1\text{ rad/s}$）产生偏航扰动力矩 $\tau_{z,\text{gyro}} = -\dot{\theta} H_f = \mathbf{-0.0866\text{ N}\cdot\text{m}}$。
* **滚动轮陀螺耦合与稳态压弯**：以 $v$ 速度、半径 $R_{\text{turn}}$ 转弯时，离心力矩与轮陀螺力矩共同由内倾横滚角 $\phi_{\text{eq}}$ 平衡：
  $$M_{\text{tot}} g h_c \sin\phi_{\text{eq}} = M_{\text{tot}}\frac{v^2}{R_{\text{turn}}} h_G + I_{w,\text{cross}}\frac{v}{R_w}\frac{v}{R_{\text{turn}}}$$
  例如 $v = 1.0\text{ m/s}$、$R_{\text{turn}} = 1.0\text{ m}$ 时，稳态压弯角 $\phi_{\text{eq}} = 6.91^\circ$（其中轮陀螺贡献 $0.0586\text{ N}\cdot\text{m}$，占比约 5%）。

---

## 7. 多机磁吸拼接后的动力学降维

四向电磁铁 + 公母抗剪止口对接（轮距 $U = 0.320\text{ m}$）后，约束方程直接消除单机的不稳定倒立摆模态：

| 拼接构型 | 机械锁死的自由度 | 剩余有效动力学模型 | 关键量化指标（空载 / 载货） |
|---|---|---|---|
| **$1\times 2$ 左右刚接** | Roll 锁死（飞轮 0 W） | 2-DOF 俯仰倒立摆 + 平面差速偏航（轮距 $U=0.32\text{ m}$） | $M=10.72\text{ kg}$，$I_{zz}=0.335\text{ kg}\cdot\text{m}^2$，峰值差速偏航力矩 $19.75\text{ N}\cdot\text{m}$ |
| **4 机对称 T 型**（前 $1\times 3$ + 后 1） | Pitch & Roll 全锁死（全飞轮 0 W） | 平面差速车辆（仅前排外侧 2 轮驱动，轮距 $2U=0.64\text{ m}$） | 满载 20 kg 货物时最大纵向加速度 **$2.98\text{ m/s}^2$**（空载 $5.76\text{ m/s}^2$） |
| **$2\times 2$ 闭环刚性板** | Pitch、Roll、后置 Yaw 全锁死 | 平面刚体滑移转向（4 轮驱动） | 满载 40 kg 货物时最大纵向加速度 **$4.02\text{ m/s}^2$** |
