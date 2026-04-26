#!/bin/bash
# =============================================================================
# 质控异常贝叶斯因果追溯引擎 - 示例运行脚本
# QC Bayesian Root Cause Engine - Example Run Script
# =============================================================================
# 本脚本演示完整流程：加载数据 → 配置DAG → 注入异常 → 推断 → 生成报告
# =============================================================================

set -e  # 遇到错误立即退出

# 配置路径
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"
DATA_DIR="$PROJECT_DIR/data"
OUTPUT_DIR="$PROJECT_DIR/output_example"

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

echo -e "${BLUE}=============================================================================${NC}"
echo -e "${BLUE}质控异常贝叶斯因果追溯引擎 - 示例运行${NC}"
echo -e "${BLUE}QC Bayesian Root Cause Engine - Example Run${NC}"
echo -e "${BLUE}=============================================================================${NC}"

# 1. 清理旧输出
echo -e "\n${YELLOW}[1/5] 清理旧输出目录...${NC}"
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"
echo "输出目录: $OUTPUT_DIR"

# 2. 检查数据文件
echo -e "\n${YELLOW}[2/5] 检查数据文件...${NC}"
if [ ! -f "$DATA_DIR/infection_synthetic.csv" ]; then
    echo -e "${RED}错误: 数据文件不存在: $DATA_DIR/infection_synthetic.csv${NC}"
    exit 1
fi
echo "数据文件: $DATA_DIR/infection_synthetic.csv"

# 3. 检查DAG配置文件
echo -e "\n${YELLOW}[3/5] 检查DAG配置文件...${NC}"
if [ ! -f "$DATA_DIR/example_dag_infection.yaml" ]; then
    echo -e "${RED}错误: DAG配置文件不存在: $DATA_DIR/example_dag_infection.yaml${NC}"
    exit 1
fi
echo "DAG配置: $DATA_DIR/example_dag_infection.yaml"

# 4. 运行推断
echo -e "\n${YELLOW}[4/5] 运行贝叶斯推断...${NC}"
echo "异常配置: infection_rate:HIGH"
echo -e "-------------------------------------------------------------------------------"

cd "$PROJECT_DIR"
python -m src.main \
    --data "$DATA_DIR/infection_synthetic.csv" \
    --dag-config "$DATA_DIR/example_dag_infection.yaml" \
    --anomaly infection_rate:HIGH \
    --output-dir "$OUTPUT_DIR" \
    --verbose

echo -e "-------------------------------------------------------------------------------"

# 5. 检查输出
echo -e "\n${YELLOW}[5/5] 检查输出结果...${NC}"
if [ -d "$OUTPUT_DIR" ]; then
    echo -e "${GREEN}输出目录内容:${NC}"
    ls -la "$OUTPUT_DIR/"
    echo -e "\n${GREEN}✓ 推断流程完成!${NC}"
    echo "输出目录: $OUTPUT_DIR"
else
    echo -e "${RED}错误: 输出目录未生成${NC}"
    exit 1
fi

echo -e "\n${BLUE}=============================================================================${NC}"
echo -e "${BLUE}示例运行完成!${NC}"
echo -e "${BLUE}=============================================================================${NC}"
echo ""
echo "下一步建议:"
echo "  1. 查看输出目录中的 HTML 报告"
echo "  2. 查看根因排名 CSV 文件"
echo "  3. 尝试其他异常配置，如:"
echo "     python -m src.main --data $DATA_DIR/infection_synthetic.csv \\"
echo "         --template infection --anomaly catheter_infection:HIGH --output-dir <output>"
echo "  4. 尝试交互模式:"
echo "     python -m src.main --interactive --template infection \\"
echo "         --data $DATA_DIR/infection_synthetic.csv --output-dir <output>"