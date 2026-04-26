# 质控异常贝叶斯因果追溯引擎

用贝叶斯网络对院感/质控指标异常进行根因追溯的CLI工具。

## 项目简介

当质控指标出现异常（如院感发生率飙升）时，本工具输入质控指标历史数据，输出给定异常模式时各根因的后验概率排名（HTML因果图 + CSV清单），告诉质控办"最可能的原因是什么"。

## 核心功能

- **因果DAG建模**：基于医疗质控领域知识，定义根因节点→中间变量→观测指标的因果图结构
- **条件概率学习**：从历史数据构建贝叶斯网络条件概率表（CPD）
- **贝叶斯推断引擎**：给定异常观测，计算各根因的后验概率
- **HTML因果图可视化**：高亮后验概率高的根因节点，标注边权重
- **CLI工具**：一条命令完成从数据到报告的完整流程

## 技术栈

- Python 3.10+
- pgmpy（贝叶斯网络建模与推断）
- pandas / numpy（数据处理）
- matplotlib / networkx（可视化）
- Flask（可选API服务）

## 安装

```bash
# 克隆项目
git clone <repository-url>
cd qc-bayesian-root-causer

# 安装依赖
pip install -r requirements.txt
```

## 数据格式

### CSV数据文件

质控指标历史数据文件，支持CSV/Excel/JSON格式。数据文件应包含：

| 列名 | 类型 | 说明 |
|------|------|------|
| date | string | 时间标识（年-月，如2024-01） |
| department | string | 科室名称 |
| [指标列1-N] | numeric/categorical | 各质控指标值 |

**数值型指标处理**：工具会自动将连续数值离散化为有限状态（LOW/MED/HIGH或自定义）。

**示例CSV内容**：

```csv
date,department,hand_hygiene_rate,device_usage_rate,cross_infection_rate,device_related_infection_rate,infection_rate
2024-01,ICU,0.65,0.82,0.035,0.025,0.045
2024-01,Surgery,0.72,0.75,0.018,0.012,0.028
2024-02,ICU,0.68,0.85,0.038,0.028,0.048
2024-02,Surgery,0.70,0.78,0.020,0.015,0.030
```

**离散化规则**（自动应用）：
- 数值型指标按分位数分为三档：LOW（<33%分位）、MED（33%-66%分位）、HIGH（>66%分位）
- 二值指标分为：NORMAL/HIGH 或 LOW/NORMAL

### DAG配置文件（YAML）

DAG定义包含三要素：**节点定义**、**边定义**、**节点元数据**。

```yaml
# 节点定义
nodes:
  # 根因节点：可追溯的源头因素
  - name: hand_hygiene_rate
    type: root
    states: [LOW, MED, HIGH]
    description: 医护人员手卫生依从率

  - name: device_usage_rate
    type: root
    states: [LOW, MED, HIGH]
    description: 侵入性设备使用率

  # 中间变量：根因到观测的中间环节
  - name: cross_infection_rate
    type: intermediate
    states: [LOW, MED, HIGH]
    description: 交叉感染率

  - name: device_related_infection_rate
    type: intermediate
    states: [LOW, MED, HIGH]
    description: 器械相关感染率

  # 观测节点：实际可观测的质控指标（异常告警的触发点）
  - name: infection_rate
    type: observed
    states: [NORMAL, HIGH]
    description: 院感发生率

# 因果边定义（from: 因，to: 果）
edges:
  - from: hand_hygiene_rate
    to: cross_infection_rate
  - from: cross_infection_rate
    to: infection_rate
  - from: device_usage_rate
    to: device_related_infection_rate
  - from: device_related_infection_rate
    to: infection_rate
```

**节点类型说明**：

| 类型 | 说明 | 是否可作为根因追溯 |
|------|------|-------------------|
| root | 根因节点，追溯的起点 | ✓（后验概率最高的输出） |
| intermediate | 中间变量，路径上的传导节点 | ✗（不输出） |
| observed | 观测指标，异常信号的来源 | ✗（作为证据输入） |

**节点states说明**：定义该节点的离散状态，每个节点必须定义2-5个互斥状态。

## CLI使用详解

### 完整参数列表

```bash
python -m src.main [参数]
```

**必需参数**：

| 参数 | 简写 | 说明 |
|------|------|------|
| --data | -d | 质控指标数据文件路径（CSV/Excel/JSON） |
| --output-dir | -o | 输出目录路径 |

**DAG配置（二选一）**：

| 参数 | 简写 | 说明 |
|------|------|------|
| --dag-config | -c | DAG YAML配置文件路径 |
| --template | -t | 使用预置模板（infection/surgery/transfusion/drug_reaction） |

**异常配置**：

| 参数 | 简写 | 说明 |
|------|------|------|
| --anomaly | -a | 异常节点配置，格式：`节点:状态`（多个用逗号分隔） |
| --auto-anomaly | | 自动从数据中检测异常节点 |

**推断选项**：

| 参数 | 说明 | 默认值 |
|------|------|--------|
| --algorithm | 推断算法（variable_elimination/belief_propagation/mcmc） | variable_elimination |
| --cpd-method | CPD构建方法 | discrete |

**交互与输出**：

| 参数 | 简写 | 说明 |
|------|------|------|
| --interactive | -i | 交互式模式，支持what-if分析 |
| --verbose | -v | 显示详细日志 |
| --batch | | 批量推断模式 |
| --department-column | | 数据中科室列名（批量模式用） |

### 使用示例

**基本用法（单次推断）**：

```bash
python -m src.main \
  --data data/infection_synthetic.csv \
  --dag-config data/example_dag_infection.yaml \
  --anomaly infection_rate:HIGH \
  --output-dir output
```

**使用预置模板**：

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --output-dir output
```

**多节点异常（逗号分隔）**：

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH,cross_infection_rate:HIGH \
  --output-dir output
```

**自动异常检测**：

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --auto-anomaly \
  --output-dir output
```

**交互式what-if分析**：

```bash
python -m src.main \
  --interactive \
  --template infection \
  --data data/infection_synthetic.csv \
  --output-dir output
```
交互模式下可逐节点输入异常值，实时观察后验概率变化。

**批量多科室推断**：

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --batch \
  --department-column department \
  --output-dir output_batch
```

**指定推断算法**：

```bash
python -m src.main \
  --template infection \
  --data data/infection_synthetic.csv \
  --anomaly infection_rate:HIGH \
  --algorithm belief_propagation \
  --output-dir output
```

## 输出解读

### 输出文件清单

推断完成后，输出目录包含以下文件：

| 文件 | 说明 |
|------|------|
| `root_causes.csv` | 根因排名明细表 |
| `*_dag.html` | 因果图可视化（HTML） |
| `inference_summary.json` | 推断摘要（JSON格式） |

### CSV输出字段说明

`root_causes.csv` 包含以下列：

| 列名 | 说明 |
|------|------|
| rank | 根因排名（1为最可能） |
| node_id | 根因节点ID |
| description | 节点中文描述 |
| most_likely_state | 最可能状态（LOW/MED/HIGH等） |
| probability | 后验概率（0-1） |
| probability_pct | 后验概率（百分比形式） |
| explanation | 结构化解释文本 |

**示例CSV内容**：

```csv
rank,node_id,description,most_likely_state,probability,probability_pct,explanation
1,hand_hygiene_rate,医护人员手卫生依从率,HIGH,0.452,45.2%,手卫生依从率异常高可能导致交叉感染率上升
2,device_usage_rate,侵入性设备使用率,MED,0.312,31.2%,器械使用处于中等水平，影响相对较小
3,staff_training_rate,员工培训完成率,LOW,0.156,15.6%,培训不足可能间接影响手卫生依从性
```

### HTML因果图解读

`xxx_dag.html` 在浏览器中打开，包含：

- **节点颜色**：根因节点按后验概率着色（红色=高概率，黄色=中等，绿色=低概率）
- **节点大小**：观测节点按异常程度放大
- **边权重**：因果边的粗细表示该路径的贡献度
- **图例**：右上角显示颜色与概率对照表

### 推断结果置信度

后验概率的置信度评估：

| 置信区间 | 解读 |
|----------|------|
| >80% | 高置信：建议优先排查 |
| 50%-80% | 中置信：需要结合其他线索确认 |
| <50% | 低置信：建议获取更多数据 |

## 项目结构

```
qc-bayesian-root-causer/
├── data/               # 示例数据与DAG配置
│   ├── example_dag_infection.yaml  # 院感DAG配置
│   ├── example_dag_surgery.yaml   # 手术DAG配置
│   ├── infection_synthetic.csv     # 合成院感数据
│   └── surgery_synthetic.csv      # 合成手术数据
├── src/                # 源代码
│   ├── main.py         # CLI入口（argparse）
│   ├── cli.py          # CLI交互界面类
│   ├── data_loader.py  # 数据加载（CSV/Excel/JSON）
│   ├── dag_model.py    # 因果DAG建模（基于networkx）
│   ├── cpd_builder.py  # 条件概率表构建
│   ├── inference_engine.py  # 贝叶斯推断（pgmpy）
│   ├── root_cause_ranker.py # 根因排名与解释
│   ├── visualizer.py   # HTML因果图可视化
│   └── report_generator.py  # 报告生成（CSV/HTML）
├── templates/          # HTML模板文件
├── tests/              # 单元测试
├── scripts/            # 运行脚本与示例
├── README.md
└── requirements.txt
```

## 使用场景

- **院感异常根因追溯**：当院感发生率异常时，追溯是手卫生、设备还是其他原因
- **手术并发症原因分析**：分析手术并发症的潜在根因
- **输血反应调查**：追溯输血反应的可能原因
- **药品不良反应分析**：分析ADR报告的因果链
- **质控指标异常告警**：多指标联合异常时的根因定位

## 常见问题

**Q: 数据格式必须严格按示例吗？**
A: 不必。只需包含date、department列（如果做批量分析），其他指标列名可自定义，只需在DAG配置中引用对应列名。

**Q: 如何确定节点的状态数？**
A: 建议根因节点2-3个状态（LOW/HIGH或LOW/MED/HIGH），过多状态会增加推断复杂度。

**Q: 推断结果如何应用？**
A: 后验概率最高的根因应优先排查，但最终确认仍需人工现场核查。

## License

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！
Wechat:gdgdmp
![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
