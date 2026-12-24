# 全球水上光伏三级潜力时空演变｜复现包

[English](README.md) · [运行说明](REPRODUCE.md) · [数据来源与发布范围](DATA_LICENSES.md)

主网采用 GRIP4 全等级矢量道路与 2026 GMWID 输电线路。核心下、上端 L3 分别为 1,442 和 1,778 TWh/年，计入保守保护情景后范围为 1,015–1,778 TWh/年。具备气象输入的水体分别节水 26.4 和 32.8 km³/年。142 个有用电量记录的国家中，44 和 52 国达到年用电量的 10%。

2090 年 100 km 人口中心半径下，12 个模型与情景组合的平均送出总量为 3,018 TWh/年。若本地基准也须满足送出成本限制，结果为 3,015 TWh/年。实际线路长度另见[压力测试](data/aggregates/S11h_capacity_tiered_delivery.csv)。

安装依赖后在仓库根目录离线运行。

```bash
python3 -m pip install -r requirements.txt
bash scripts/run_reproduction.sh
```

也可直接运行[自带数据的 Notebook](FPV_NatureSustainability_Repro_Colab.ipynb)。内嵌包和 ZIP 模式各验证 169 项。文件夹模式省略 ZIP 摘要校验，验证 168 项。[主网汇总](data/aggregates/)与[历史对照](data/legacy_2016_raster/)分开存放。仓库与复现胶囊均已移除 IEA 2023 年国别绝对用电量，仅保留衍生需求占比、达标标志和汇总结果。国别占比保留两位小数，全球匹配占比按 142 国合计发电量与已公布的 25,090 TWh 用电总量计算。
