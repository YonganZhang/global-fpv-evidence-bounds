<p align="center">
  <img src="docs/assets/banner_hero_zh.svg" width="100%" alt="全球漂浮式光伏三级潜力评估 — 全球并不缺水面，陆上道路与电网才真正决定水上光伏能否落地。"/>
</p>

<p align="center">
  <a href="https://www.nature.com/natsustain/"><img alt="目标期刊: Nature Sustainability" src="https://img.shields.io/badge/Manuscript-Nature%20Sustainability-1B5E20?style=for-the-badge&logo=springer&logoColor=white"></a>
  <a href="https://yonganzhang.github.io/global-fpv-evidence-bounds/"><img alt="交互式项目官网" src="https://img.shields.io/badge/Website-Interactive%20Showcase-0E7490?style=for-the-badge&logo=googlechrome&logoColor=white"></a>
  <a href="https://st.yongan.site/share-bj/fpv-ep1-background.mp4"><img alt="导读视频上篇" src="https://img.shields.io/badge/Video%201-%E8%83%8C%E6%99%AF%E4%B8%8E%E7%A0%B4%E5%B1%80%20(3:36)-A64B2A?style=for-the-badge&logo=youtube&logoColor=white"></a>
  <a href="https://st.yongan.site/share-bj/fpv-ep2-results.mp4"><img alt="导读视频下篇" src="https://img.shields.io/badge/Video%202-%E5%9B%9B%E7%AB%AF%E7%BB%93%E6%9E%9C%20(6:32)-137333?style=for-the-badge&logo=youtube&logoColor=white"></a>
</p>

<p align="center">
  <img alt="全球水体覆盖" src="https://img.shields.io/badge/Global%20Waters-199%2C976%20(179%20Countries)-0E7490?style=flat-square">
  <a href="REPRODUCE.md"><img alt="计算胶囊" src="https://img.shields.io/badge/Compute%20Capsule-Offline%20CPU%20Verified%20(51%2F51)-137333?style=flat-square&logo=githubactions&logoColor=white"></a>
  <a href="requirements.txt"><img alt="Python 3.10+" src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white"></a>
  <a href="DATA_LICENSES.md"><img alt="聚合数据协议: CC BY 4.0" src="https://img.shields.io/badge/Aggregate%20Data-CC%20BY%204.0-0284C7?style=flat-square"></a>
  <a href="LICENSE"><img alt="代码协议: MIT" src="https://img.shields.io/badge/Code%20License-MIT-6E6E73?style=flat-square&logo=opensourceinitiative&logoColor=white"></a>
</p>

<p align="center">
  <b>🌐 语言切换:</b>&nbsp; <a href="README.md">English</a> &nbsp;·&nbsp; <b>简体中文</b>
</p>

<p align="center">
  <b>🧭 快速导航:</b>&nbsp;
  <a href="#video-overview">🎬 视频导览</a> &nbsp;·&nbsp;
  <a href="#abstract">📄 论文摘要</a> &nbsp;·&nbsp;
  <a href="#quick-overview">⚡ 核心突破速览</a> &nbsp;·&nbsp;
  <a href="#quick-start">🚀 快速复现</a> &nbsp;·&nbsp;
  <a href="#mechanisms">🔬 核心机制问答</a> &nbsp;·&nbsp;
  <a href="#results">📊 主图与结果</a> &nbsp;·&nbsp;
  <a href="#faq">❓ 常见问题</a> &nbsp;·&nbsp;
  <a href="#structure">🗂️ 目录结构</a> &nbsp;·&nbsp;
  <a href="#resources">📄 开源生态</a> &nbsp;·&nbsp;
  <a href="#citation">📚 学术引用</a>
</p>

---

> [!IMPORTANT]
> **🚀 访问独立交互式项目展示官网：** [**https://yonganzhang.github.io/global-fpv-evidence-bounds/**](https://yonganzhang.github.io/global-fpv-evidence-bounds/)  
> 在线体验 **≤20 km 近岸路网解锁与国别瓶颈策略交互沙盒**、内嵌章节快跳的 **双集 1080p 科研导读短片**，以及支持亮/暗双模式的 **2800px 超清主图 1–5 灯箱画廊**。

---

<a id="video-overview"></a>

## 🎬 视频导览

### 研究背景与破局逻辑

<p align="center">
  <a href="https://st.yongan.site/share-bj/fpv-ep1-background.mp4">
    <img src="docs/assets/poster_ep1_play.jpg" width="100%" alt="上篇：全球湖库漂浮光伏背景与破局逻辑 (1080p MP4)"/>
  </a>
</p>

### 四端核心结果精讲

<p align="center">
  <a href="https://st.yongan.site/share-bj/fpv-ep2-results.mp4">
    <img src="docs/assets/poster_ep2_play.jpg" width="100%" alt="下篇：全球湖库漂浮光伏四端核心结果精讲 (1080p MP4)"/>
  </a>
</p>

---

<a id="abstract"></a>

## 📄 论文摘要

漂浮式光伏（FPV）在生产清洁电力的同时避免侵占耕地并抑制水库蒸发，但既有单层级或静态评估将理论水面资源直接视作可开发供给，导致实际可落地规模被高估逾十倍。本研究融合多年代际卫星水体观测、水冷光伏发电物理模型、国别资本成本（WACC）及大模型辅助区域生态与开发适宜度赋权，对全球 **179 个国家 199,976 座湖泊与水库**开展涵盖**理论潜力（L1）**、**实际潜力（L2）**、**成本可行潜力（L2.5）**与**经济潜力（L3）**的三级耦合评估及 2090 远期推演。结果显示：全球 **16,735 TWh yr⁻¹** 的理论潜力在纳入环境约束后仅保留 **17.0–27.3%** 的实际潜力，进一步纳入技术经济约束后仅剩 **2.7–8.9%** 为经济潜力；除北方漫长结冰期外，**陆上道路与电网连接缺失**（而非电站自身度电成本）在所有大洲均构成头号技术经济瓶颈。高纬天然湖泊冰封损失与大坝伴生路网水电走廊共同驱动全球主力载体从寒带天然湖泊逆转为中纬度人工水库——围绕已建水库打通 **≤20 km 近岸接入圈**并以历史 **2.5–3 倍的黄金节奏**协同扩网，无需侵占偏远脆弱天然湖泊即可解锁太瓦级水上清洁电力。

---

<a id="quick-overview"></a>

## ⚡ 核心突破速览

| | 核心科学发现与开源能力 |
|---|---|
| 🌍 | **全球三级 + L2.5 耦合评估体系：** 统一覆盖 `179` 国 `20,942` 座水库与 `179,034` 座天然湖泊，追踪全球潜力从 `16,735`（L1）至 `3,986`（L2）再到 `658 TWh yr⁻¹`（L3）的逐级缩减全链条 |
| 🛣️ | **陆上接入瓶颈远超组件造价（`7–11×`）：** 精准剥离出 `1,929 TWh yr⁻¹` 本身度电成本已具竞争力（`≤100 USD MWh⁻¹`）、仅因缺乏进场道路与输电网而被锁死在 `L2.5`（`2,587`）与 `L3`（`658 TWh yr⁻¹`）之间的潜力池 |
| 🎯 | **`≤20 km` 走廊解锁区：** 将最后一公里道路与人口中心覆盖延伸至 `20 km`（同时保持 `25 km` 电网阈值）即可解锁 `+746 TWh yr⁻¹`（占基线受困总量 `39%`；更新地图下为 `26–28%`），直接令基线经济潜力翻倍以上 |
| 🔄 | **湖库主客彻底逆转（留存优势 `>6×`）：** 北方湖泊冰封与大坝自带路网输电线驱动全球主力载体从天然湖泊（占 L1 `68%`）逆转为中纬度水库（贡献 L3 `75.0–79.5%`），守护脆弱天然湖泊生态 |
| 📈 | **2090 集合推演与 `2.5–3×` 适度扩网节奏：** 基于 `288` 组 SSP-CMIP6 轨迹与 `0.1×–10×` 扩网模拟，在基准邻近度缩放模型下以 `2.5–3×` 历史速度扩网可捕获十倍扩网解锁增量的 `71–78%`（跨缩放规则为 `71–85%`） |

<p align="center">
  <img src="docs/assets/overview.svg" width="100%" alt="全球漂浮式光伏三级潜力评估方法架构图"/>
</p>

---

<a id="quick-start"></a>

## 🚀 快速复现（离线 CPU · 10 秒内完成）

全部核验与论文主数字复现脚本均可在普通个人电脑 **纯离线 CPU 环境 10 秒内跑通**，无需任何大模型 API 密钥或外部原始遥感下载：

```bash
# 1. 克隆仓库并安装 Python 3.10+ 科学计算依赖
git clone https://github.com/YonganZhang/global-fpv-evidence-bounds.git
cd global-fpv-evidence-bounds
python3 -m pip install -r requirements.txt

# 2. 一键运行 18 项物理—经济不变量冒烟验证，并精确复现论文全部 51 项核心定量指标
bash scripts/run_reproduction.sh

# 3. 独立核验全仓打包文件的 SHA-256 密码学哈希完整性
python3 -m src.verify.verify_checksums --root .
```

### 最小 Python 计算核调用示例（`< 2s`）

```python
from pathlib import Path
from src.verify.run_smoke_test import run_smoke_pipeline

summary = run_smoke_pipeline(Path("data"), Path("results/demo"))
print("Invariants passed:", summary["invariants_passed"])
print("Sample potentials (TWh/yr):", summary["sample_potentials_twh_yr"])
```

---

<a id="mechanisms"></a>

## 🔬 核心机制科普问答与可视化

### Q1 · 为什么“按水面面积算理论总量”会严重误导全球投资布局？
加拿大、俄罗斯与北欧拥有广袤的高纬寒带天然湖群，在纸面理论层（`L1`）占据压倒性份额；然而纳入半年以上冰封期、自然保护区、枯水期最低水面与陆上基建约束后，高纬红区全面退却，全球超过一半的经济可开发电力（`L3`）高度集聚于美东、中国东部与印度等基建密集带的**不到 200 座中纬度枢纽水体**。

### Q2 · 为什么“修通水库周边 20 公里支线道路”比单纯等待光伏组件降价更有效？
全球近一半实际潜力本身已满足水深、抗风与低于 `100 USD MWh⁻¹` 的度电成本要求，且超三分之二受阻水体同时面临两项以上陆上接入短板。即便推演至 2090 年，若道路与输电网维持现状，气候变暖融冰与组件继续降价仅能让经济潜力微增 `13–19%`，绝大多数红利都会堆积在“发得出便宜电却送不出去”的受困池中。

<p align="center">
  <img src="docs/assets/contraction_frontier.svg" width="100%" alt="逐级潜力缩减、20 km 近岸解锁、湖库主客逆转与 2090 扩网节奏概览"/>
</p>

---

<a id="results"></a>

## 📊 核心定量结果与五张主图图廊

| 评估层级 | 核心参考值 (`TWh yr⁻¹`) | 上下端点范围 (`TWh yr⁻¹`) | 占 L1 比例 | 物理与技术经济内涵 |
| :--- | :---: | :---: | :---: | :--- |
| **L1 · 理论潜力** | **16,735** | `16,735` | `100%` | `min(c_t · A_i, 30 km²)` 面积上限与水面冷却增益下的发电上限 |
| **L2 · 实际潜力** | **3,986** | `2,838 – 4,561` | `17.0 – 27.3%` | 纳入 6 项环境约束（冰封期、WDPA 保护区、干涸与枯水期、生态相容性） |
| **L2.5 · 成本可行潜力** | **2,587** | `—` | `15.5%` *(核心端)* | 满足锚固水深、50 年阵风、停机、开发条件且 `LCOE ≤ 100 USD MWh⁻¹` |
| **L3 · 经济潜力** | **658** | `445 – 1,495` | `2.7 – 8.9%` | 进一步纳入道路（`≤10 km`）、电网/水电（`≤25 km`）与城镇（`≤10 km`）可达性 |

<p align="center">
  <img src="docs/assets/fig1.png" width="98%" alt="图 1：全球漂浮式光伏三级潜力空间格局"/><br>
  <sub><b>图 1 | 全球漂浮式光伏在理论（L1）、实际（L2）与经济（L3）三个层级的空间分布、大洲留存与纬度剖面。</b></sub>
</p>

<details>
<summary><b>🖼️ 展开浏览高清主图 2–5（两阶段 14 因子归因、20 km 近岸解锁、湖库主客逆转与 2090 远期路径）</b></summary>
<br>

<p align="center">
  <img src="docs/assets/fig2.png" width="96%" alt="图 2：环境与技术经济两阶段潜力缩减归因"/><br>
  <sub><b>图 2 | 驱动两阶段潜力逐级缩减的 6 项环境约束与 8 项技术经济约束归因。</b></sub>
</p>

<p align="center">
  <img src="docs/assets/fig3.png" width="96%" alt="图 3：陆上接入锁定的低成本潜力与近岸解锁"/><br>
  <sub><b>图 3 | 被陆上接入距离锁定的低成本潜力空间分布与 ≤20 km 高回报近岸解锁效应。</b></sub>
</p>

<p align="center">
  <img src="docs/assets/fig4.png" width="96%" alt="图 4：天然湖泊向人工水库的主力载体逆转"/><br>
  <sub><b>图 4 | 跨潜力层级的天然湖泊—人工水库主力载体结构性逆转机制。</b></sub>
</p>

<p align="center">
  <img src="docs/assets/fig5.png" width="96%" alt="图 5：2090 多情景演化轨迹与高回报扩网策略"/><br>
  <sub><b>图 5 | 2090 多情景演化轨迹、国别瓶颈原型分型与 2.5–3 倍黄金扩网窗口。</b></sub>
</p>

</details>

<details>
<summary><b>🧪 展开查看稳健性交叉核验（2026 双源全球电网、连续距离并网定价、实测电站检验与蒸发节水协同效益）</b></summary>
<br>

- **2026 双源最新全球输电网交叉核验：** 接入 **GMWID**（`308` 万条输电线路）与 **GridGrapher** 最新全球电网快照重算，陆上接入主导地位与水库转化优势高度稳健。
- **全距离连续并网成本内生化定价：** 即便不设硬距离截断、将全距离道路修建与输电专线造价连续计入项目 LCOE，`20 km` 近岸圈内解锁电量的 **79.1–85.3%** 仍保持在 `100 USD MWh⁻¹` 以下。
- **全球实测投运电站统计检验：** 与 GEM/OSM 严格多边形边界核验的真实投运水上光伏电站高度吻合（`Fisher 精确检验 p = 2.6 × 10⁻¹⁴`）。
- **水热蒸发节水协同效益：** 改良 Penman 模型核算表明，年蒸发节水量由 `218.9 km³ yr⁻¹`（L1）逐级收束至 `65.3 km³ yr⁻¹`（L2）与 `11.5 km³ yr⁻¹`（L3），水—能协同红利同样高度富集于已联网中纬度水库枢纽。

</details>

---

<a id="faq"></a>

## ❓ 常见问题与排障

- **离线复现是否需要配置大模型 API 密钥或联网下载数据？**  
  完全不需要。`bash scripts/run_reproduction.sh` 直接读取 `data/llm_scores/` 中已冻结校验的公开评估记录，确定性重建全部 `199,976` 座水体的语境权重与 `51` 项正文定量结论。
- **为什么仓库不直接打包分发 HydroLAKES、WDPA 与 LandScan 原始矢量/栅格大表？**  
  严格遵守上游数据源重分发条约（详见 [`DATA_LICENSES.md`](DATA_LICENSES.md)）：本仓库分发许可合规的聚合基准结果、120 水体多原型冒烟样本及完整参数化流水线源码（`src/pipeline/`）；从上游官方渠道获取原始数据后的完整重算步骤详见 [`REPRODUCE.md`](REPRODUCE.md)。
- **论文正文中引用的 `v1.1.0-llm-v124-v125` 冻结证据档案在哪里？**  
  完整保留于本仓 [`releases/v1.1.0-llm-v124-v125/`](releases/v1.1.0-llm-v124-v125/) 目录及永久 GitHub Release 标签 [`v1.1.0-llm-v124-v125`](https://github.com/YonganZhang/global-fpv-evidence-bounds/releases/tag/v1.1.0-llm-v124-v125)。

---

<a id="structure"></a>

## 🗂️ 仓库目录结构

```text
.
├── README.md                       # 英文旗舰仓库主页
├── README.zh-CN.md                 # 简体中文 1:1 镜像主页
├── LICENSE                         # 源代码 MIT 开源许可证
├── DATA_LICENSES.md                # 上游多源遥感与社会经济数据法定署名与合规说明
├── REPRODUCE.md                    # 三级复现手册（离线冒烟 -> 正文全指标复现 -> 原始 GIS 全链重算）
├── CITATION.cff                    # 标准学术引用元数据
├── requirements.txt                # Python 3.10+ 科学计算依赖清单
├── SHA256SUMS.txt                  # 全仓打包文件 SHA-256 校验清单
├── docs/assets/                    # 内嵌字体动态 SVG、1080p 视频播放封面与主图 1-5
├── scripts/
│   └── run_reproduction.sh         # 一键离线 CPU 冒烟测试 + 51 项核心指标复现入口
├── src/
│   ├── core/                       # 水冷热力学、三级潜力核、Penman 蒸发与语境权重重建核
│   ├── pipeline/                   # 全量水体 CLI、连续并网成本 LCOE、Shapley 归因与实测电站核验
│   └── verify/                     # 18 项物理不变量测试、51 项主文指标核验与 SHA-256 门禁
├── data/
│   ├── smoke_sample/               # 120 座代表性多原型水体离线 CPU 基准测试样本
│   ├── llm_scores/                 # 冻结语境评分、471 组审计对照及 199,976 水体映射表
│   └── aggregates/                 # 合规公开的全球/国别汇总表与 288 组 2090 情景集合输出
└── releases/v1.1.0-llm-v124-v125/  # 论文引用冻结版大模型提示协议与水热节水重建快照
```

---

<a id="resources"></a>

## 📄 开源科学生态与资源汇总

| 资源入口 | 内容说明 | 直达链接 |
| :--- | :--- | :--- |
| 🌐 **独立交互式项目官网** | 苹果风中英双语展示、双集 1080p 视频影院、`≤20 km` 政策交互沙盒与 2800px 超清主图灯箱 | [**yonganzhang.github.io/global-fpv-evidence-bounds**](https://yonganzhang.github.io/global-fpv-evidence-bounds/) |
| 🎬 **1080p 导读短片 · 上篇** | 《全球湖库漂浮光伏：背景与破局逻辑》（`1920×1080` · `03:36`） | [**在线观看 / 下载 MP4**](https://st.yongan.site/share-bj/fpv-ep1-background.mp4) |
| 🎬 **1080p 导读短片 · 下篇** | 《全球湖库漂浮光伏：四端核心结果精讲》（`1920×1080` · `06:32`） | [**在线观看 / 下载 MP4**](https://st.yongan.site/share-bj/fpv-ep2-results.mp4) |
| 📦 **大模型冻结证据包** | 原始提示词协议、4,701 组主响应 + 471 组对照响应及 199,976 水体映射 | [**Release `v1.1.0-llm-v124-v125`**](https://github.com/YonganZhang/global-fpv-evidence-bounds/releases/tag/v1.1.0-llm-v124-v125) |
| ⚖️ **上游数据许可与溯源** | HydroLAKES、GeoDAR、GRanD、NASA POWER、ERA5、WDPA、GLEV、GRIP、OSM、LandScan、CMIP6 署名规范 | [**`DATA_LICENSES.md`**](DATA_LICENSES.md) |

---

<a id="citation"></a>

## 📚 学术引用

若本研究的三级评估框架、代码、语境赋权档案或聚合数据集对您的研究有所助益，欢迎引用：

```bibtex
@article{Zhang2026GlobalFPV,
  title   = {Three-level potential assessment of global floating photovoltaics: potential-reduction mechanisms and spatiotemporal patterns},
  author  = {Zhang, Yongan and Guo, Zhiling and Li, Xiaoyuan and Dong, Kechuan and Chen, Yuntian and Zeng, Zhenzhong and Yan, Jinyue},
  journal = {Manuscript submitted for publication},
  year    = {2026},
  url     = {https://github.com/YonganZhang/global-fpv-evidence-bounds}
}
```

---

## 📜 开源许可协议

- **源代码：** 采用 [**MIT License**](LICENSE) 开源发布。
- **聚合结果与文档：** 采用 **CC BY 4.0** 协议共享；各上游遥感与社会经济数据集遵循其原发布机构许可条款，详见 [**`DATA_LICENSES.md`**](DATA_LICENSES.md)。
