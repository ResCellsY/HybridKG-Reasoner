# HybridKG-Reasoner

> **《人工智能》2026秋学期期末课程论文与系统实现**
> 面向知识图谱多跳推理的“经典启发式搜索（A*/MCTS）+ 遗传算法优化 + 大模型语义引导”混合推理路径搜索框架，融合小样本特征校准与对比式检索增强抑制幻觉。

- **作者**：叶子琦（学号：202425220723）
- **学院**：华南农业大学 数学与信息学院（软件学院）
- **指导教师**：王美华 副教授

---

## 一、项目核心创新

1. **两阶段混合启发式路径搜索（Hybrid A* + MCTS）**：
   - 第一阶段采用 **A* 启发式优先队列** 结合语义引导与度数惩罚，快速剪枝高分支因子组合爆炸并过滤反事实干扰捷径；
   - 第二阶段以 A* 高潜前沿作为种子树，执行 **MCTS（UCB1/UCT）引导模拟与价值回传**，跳出局部最优并深度探索 3~4 跳隐含关系链。
2. **遗传算法（GA）多目标权重演化优化**：
   - 将 7 维搜索与对比重排超参数 $\theta = [w_g, w_h, w_{\text{sem}}, w_{\text{cal}}, w_{\text{uct}}, w_{\text{deg}}, \lambda_{\text{contrast}}]$ 编码为实值染色体，通过锦标赛选择、算术交叉、自适应高斯变异与精英保留自动寻优。
3. **大模型语义引导与小样本特征校准（Few-Shot Feature Calibration）**：
   - 结合双语稠密语义嵌入（本地 TF-IDF + SVD 零依赖离线运行，并支持配置 `OPENAI_API_KEY` 无缝切换在线 LLM）解析查询意图；
   - 针对知识图谱长尾/小样本关系，采用 **Tukey 幂次变换 + 基础类分布迁移 + Ledoit-Wolf 协方差收缩**，消除高维稀疏协方差奇异并显著提升小样本关系跳的召回率。
4. **对比式检索增强与路径忠实度核验（Contrastive RAG）**：
   - 显式构造正样本证据路径与难负样本干扰路径（低置信度捷径、反事实陷阱、中间桥接实体误停），通过对比边界重排与逐步忠实度验证显著降低事实幻觉率（HR）。
5. **前后端一体化交互式可视化系统**：
   - 基于 **FastAPI + 纯原生 SVG 交互前端**（零外部 CDN 依赖），支持 1~4 跳推理路径高亮、被抑制幻觉路径可视化、模块消融实时开关、四模型横向对比以及 300 DPI 实验图表看板。

---

## 二、目录结构

```text
HybridKG-Reasoner/
├── run.py                          # 一键启动入口 (--mode web / bench / demo)
├── requirements.txt                # Python 依赖清单
├── src/
│   ├── kg/
│   │   ├── graph.py                # 知识图谱数据结构与子图导出
│   │   └── benchmark_data.py       # AI-SciKG 领域知识图谱 + 48 题多跳基准集 (1~4跳)
│   ├── algorithms/
│   │   ├── semantic_encoder.py     # 双语语义引导与意图解析模块
│   │   ├── feature_calibration.py  # 小样本特征校准 (Tukey + Ledoit-Wolf 收缩)
│   │   ├── search_engines.py       # BFS / A* / MCTS / Hybrid A*+MCTS 搜索引擎
│   │   ├── genetic_optimizer.py    # 遗传算法 (GA) 权重演化优化器
│   │   ├── contrastive_rag.py      # 对比式检索增强与路径忠实度验证器
│   │   └── pipeline.py             # HybridKGReasoner 统一可配置推理管线
│   └── evaluation/
│       ├── metrics.py              # Hits@1, Hits@3, MRR, Path F1, HR, 扩展节点数
│       ├── run_benchmarks.py       # 完整对比实验、消融实验与 GA 收敛实验脚本
│       └── plot_figures.py         # 300 DPI 论文级中文高清图表生成脚本
├── backend/
│   └── app.py                      # FastAPI REST API 后端
├── frontend/
│   └── index.html                  # 交互式多跳推理与实验看板前端
├── tests/
│   └── test_pipeline.py            # 自动化单元与 API 集成测试
├── results/
│   └── benchmark_results.json      # 可复现实验结果数据
└── docs/
    └── figures/                    # 论文高清实验图表 (fig1 ~ fig4)
```

---

## 三、快速启动指南

### 1. 安装依赖（Python 3.10+）

```bash
pip install -r requirements.txt
```

### 2. 启动前后端交互式可视化系统

```bash
python run.py --mode web
```

浏览器打开：`http://127.0.0.1:8000`

### 3. 一键复现全部对比实验、消融实验并重新生成论文图表

```bash
python run.py --mode bench
```

### 4. 运行命令行推理演示或单元测试

```bash
python run.py --mode demo
python -m unittest discover -s tests -v
```

---

## 四、1 分钟项目运行视频 DEMO 录屏脚本建议

为满足课程考核“录制不超过 1 分钟的项目运行视频 DEMO”的要求，建议按以下节奏录屏（总计约 50~55 秒）：

1. **0:00 – 0:10**：打开 `http://127.0.0.1:8000`，展示顶部知识图谱统计指标与系统标题。
2. **0:10 – 0:25**：选择 4 跳含小样本与幻觉陷阱题目 `Q41`，点击 **「🚀 执行多跳推理」**，展示中央知识图谱中绿色高亮的 4 跳完整证据路径、红色虚线抑制的干扰路径以及右侧低幻觉风险结论与逐步打分。
3. **0:25 – 0:40**：点击 **「⚖️ 四模型对比」**，展示 BFS、A*、MCTS 与 HybridKG-Reasoner 在预测答案、忠实度与幻觉风险上的实时差异。
4. **0:40 – 0:55**：切换到 **「📊 对比实验与消融看板」** 标签页，快速滚动展示 48 题全量对比数据表以及 4 张高清学术实验图（主对比、消融实验、多跳深度分析、GA 收敛曲线）。

---

## 五、推送到 GitHub 仓库指引

本文件夹已初始化为独立 Git 仓库并完成规范提交。将代码推送至您的 GitHub 仓库只需执行：

```bash
git remote add origin https://github.com/ResCellsY/HybridKG-Reasoner.git
git branch -M main
git push -u origin main
```
