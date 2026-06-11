# MC-lite — 全程光线追踪的极简 Minecraft（Vulkan）

> 约 1100 行代码实现一个真正可玩的 Minecraft：`src/main.rs`（世界生成 / 物理 / 交互，约 700 行）+ `src/shader.wgsl`（渲染器，约 400 行）。零游戏引擎、零贴图文件、零三角形网格——**整个画面由 GPU 光线追踪生成**。

![language](https://img.shields.io/badge/Rust-2021-orange) ![backend](https://img.shields.io/badge/Vulkan-wgpu-red)

## 特性

- **原生光线追踪渲染**（通过 wgpu 强制 Vulkan 后端）：
  - 每像素主光线：DDA 体素遍历
  - 太阳 / 月亮硬阴影光线
  - 每个火把的点光源阴影光线（带火焰闪烁）
  - 光线追踪环境光遮蔽（AO）
  - 距离雾、程序化天空
- **日夜更替**：4 分钟一整天——日出、晚霞、星空、月亮与冷色月光
- **副手火把**：光追渲染的手持火把模型（火焰辉光、走路摆动），以玩家为光源照亮世界，按 F 拿出/收起
- **MC 风格物理**：AABB 碰撞、重力、跳跃 1.25 格、潜行防坠落（不会从边缘掉下去）、疾跑
- 256×64×256 体素世界：分形噪声地形 + 树木，16×16 程序化方块纹理
- 挖掘 / 放置方块、目标方块白色描边、物品栏 HUD

## 环境配置

### 前置要求

| 依赖 | 说明 |
|---|---|
| **Rust 工具链** | 从 [rustup.rs](https://rustup.rs/) 安装（stable 即可，建议 1.84+） |
| **支持 Vulkan 的 GPU 及驱动** | 近十年内的 NVIDIA / AMD / Intel 显卡装好官方驱动即自带 Vulkan 运行库（Windows 上是 `vulkan-1.dll`，系统通常已具备，**无需安装 Vulkan SDK**） |
| Windows 用户 | 需要 MSVC 构建工具（安装 Rust 时选 `msvc` 工具链，缺的话装 Visual Studio Build Tools 的 C++ 组件） |

Linux 用户需要 Vulkan loader 与窗口系统开发库，例如 Ubuntu：

```bash
sudo apt install libvulkan1 mesa-vulkan-drivers
```

### 构建与运行

```bash
git clone https://github.com/Zhen-WushuiLingchun/mc-lite.git
cd mc-lite
cargo run --release
```

首次构建会下载依赖（wgpu、winit 等），约 1–2 分钟。启动后控制台会打印所用 GPU 与后端，例如：

```
GPU: NVIDIA GeForce RTX 5080 Laptop GPU | backend: Vulkan
```

### 渲染冒烟测试（可选）

无需窗口即可验证渲染器是否正常（离屏渲染一帧并输出 `rendertest.bmp`）：

```bash
cargo run --release --bin rendertest
```

## 怎么玩

启动后鼠标自动被窗口捕获，移动鼠标转动视角。

| 按键 | 功能 |
|---|---|
| `W` `A` `S` `D` | 移动 |
| `空格` | 跳跃 |
| `Shift` | 潜行（减速、压低视角、**不会从方块边缘掉落**） |
| `Ctrl` | 疾跑 |
| 鼠标左键 | 挖掉准星指向的方块 |
| 鼠标右键 | 放置当前物品（火把需要下方有实体方块支撑） |
| `1`–`6` / 滚轮 | 物品栏：草方块、泥土、石头、木板、原木、火把 |
| `F` | 副手火把 拿出 / 收起 |
| `Esc` | 释放鼠标（点击窗口内任意处重新捕获） |

### 游玩建议

- **等到夜晚**（每 4 分钟一个昼夜循环）在地上插几个火把，然后按 `F` 收起副手火把——可以看到每个火把投出独立的光追阴影和闪烁的暖光，这是本项目最好看的画面。
- 潜行（`Shift`）走到悬崖边缘试试——和原版 MC 一样不会掉下去。
- 挖一个深洞钻进去，手持火把（`F`）是你唯一的光源。

## 实现要点

- **没有网格、没有光栅化场景**：顶点着色器只画一个全屏三角形，所有几何体都在片元着色器里用 Amanatides & Woo DDA 算法对体素网格做光线遍历求交。
- 世界数据是一个 16 MB 的 GPU storage buffer（每体素 1 个 `u32`），挖/放方块只需 `write_buffer` 改写 4 字节。
- 火把是体素格内的细长 AABB（光线未命中时继续遍历），手持火把则在视空间内做光线求交。
- 手持火把的光源位于眼睛处——所有主光线可见点对它天然无遮挡，**不需要阴影光线**，免费获得正确光照。

## License

MIT
