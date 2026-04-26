#!/usr/bin/env python3
"""
CLI交互界面模块
支持加载数据、配置DAG、注入异常、运行推断、导出报告的完整流程
"""

import sys
import os
from pathlib import Path
from typing import Optional, Dict, List, Any

# 添加src目录到路径
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

# 确保从src目录导入本地模块
from src.data_loader import load_and_validate, validate_dataframe  # noqa: E402
from src.dag_model import QCIndicatorDAG  # noqa: E402
from src.cpd_builder import CPDBuilder  # noqa: E402
from src.inference_engine import BayesianInferenceEngine, InferenceResult, AlgorithmType  # noqa: E402
from src.root_cause_ranker import RootCauseRanker, RootCauseItem  # noqa: E402
from src.report_generator import ReportGenerator  # noqa: E402
from src.visualizer import DAGVisualizer  # noqa: E402


class CLI:
    """
    CLI交互界面类

    提供完整的命令行交互流程：
    1. 加载数据
    2. 配置/加载DAG
    3. 构建CPD
    4. 注入异常
    5. 运行推断
    6. 生成报告
    """

    def __init__(self, verbose: bool = False):
        """
        初始化CLI

        Args:
            verbose: 是否显示详细日志
        """
        self.verbose = verbose
        self.data = None
        self.dag: Optional[QCIndicatorDAG] = None
        self.cpds: Dict[str, Any] = {}
        self.inference_engine: Optional[BayesianInferenceEngine] = None
        self.root_causes: List[RootCauseItem] = []
        self.last_result: Optional[InferenceResult] = None

    def log(self, message: str, level: str = "INFO") -> None:
        """输出日志"""
        if self.verbose or level in ("ERROR", "WARN"):
            print(f"[CLI/{level}] {message}")
        elif level == "PROGRESS":
            print(f"[CLI] {message}")

    def step(self, message: str) -> None:
        """输出进度信息"""
        print(f"[CLI] ▶ {message}")

    def success(self, message: str) -> None:
        """输出成功信息"""
        print(f"[CLI] ✓ {message}")

    def error(self, message: str) -> None:
        """输出错误信息"""
        print(f"[CLI] ✗ {message}", file=sys.stderr)

    def load_data(self, data_path: str, required_columns: Optional[List[str]] = None) -> bool:
        """
        加载数据

        Args:
            data_path: 数据文件路径
            required_columns: 必需列

        Returns:
            是否成功
        """
        self.step(f"正在加载数据: {data_path}")

        try:
            if not os.path.exists(data_path):
                self.error(f"数据文件不存在: {data_path}")
                return False

            self.data = load_and_validate(data_path, required_columns=required_columns)
            self.log(f"数据加载成功: {len(self.data)} 行 × {len(self.data.columns)} 列", "INFO")

            # 显示数据基本信息
            validation = validate_dataframe(self.data)
            self.log(f"数值列: {len(validation['numeric_columns'])}", "INFO")
            self.log(f"类别列: {len(validation['categorical_columns'])}", "INFO")

            self.success("数据加载完成")
            return True

        except Exception as e:
            self.error(f"数据加载失败: {e}")
            return False

    def load_dag(self, dag_config_path: str) -> bool:
        """
        加载DAG配置

        Args:
            dag_config_path: DAG YAML配置文件路径

        Returns:
            是否成功
        """
        self.step(f"正在加载DAG配置: {dag_config_path}")

        try:
            if not os.path.exists(dag_config_path):
                self.error(f"DAG配置文件不存在: {dag_config_path}")
                return False

            self.dag = QCIndicatorDAG.from_yaml(dag_config_path)
            is_valid, errors = self.dag.validate()

            if not is_valid:
                self.error(f"DAG验证失败: {errors}")
                return False

            root_nodes = self.dag.get_root_cause_nodes()
            intermediate_nodes = self.dag.get_intermediate_nodes()
            observable_nodes = self.dag.get_observable_nodes()

            self.log("DAG加载成功", "INFO")
            self.log(f"  - 根因节点: {len(root_nodes)}", "INFO")
            self.log(f"  - 中间变量: {len(intermediate_nodes)}", "INFO")
            self.log(f"  - 观测指标: {len(observable_nodes)}", "INFO")

            self.success("DAG配置加载完成")
            return True

        except Exception as e:
            self.error(f"DAG加载失败: {e}")
            return False

    def build_cpds(self, method: str = 'discrete') -> bool:
        """
        构建CPD

        Args:
            method: CPD构建方法

        Returns:
            是否成功
        """
        if self.dag is None:
            self.error("DAG未加载，请先加载DAG配置")
            return False

        if self.data is None:
            self.error("数据未加载，请先加载数据")
            return False

        self.step("正在构建条件概率表(CPD)...")

        try:
            builder = CPDBuilder(self.dag)
            self.cpds = builder.build_all_cpds(self.data, method=method)

            self.log(f"CPD构建完成: {len(self.cpds)} 个节点", "INFO")
            self.success("条件概率表构建完成")
            return True

        except Exception as e:
            self.error(f"CPD构建失败: {e}")
            return False

    def setup_inference_engine(self) -> bool:
        """
        设置推断引擎

        Returns:
            是否成功
        """
        if self.dag is None:
            self.error("DAG未加载")
            return False

        if not self.cpds:
            self.error("CPD未构建")
            return False

        self.step("正在初始化推断引擎...")

        try:
            self.inference_engine = BayesianInferenceEngine(self.dag, self.cpds)
            model_info = self.inference_engine.get_model_info()
            self.log(f"推断引擎就绪: {model_info['nodes']} 节点", "INFO")
            self.success("推断引擎初始化完成")
            return True

        except Exception as e:
            self.error(f"推断引擎初始化失败: {e}")
            return False

    def run_inference(
        self,
        evidence: Dict[str, str],
        algorithm: str = "variable_elimination"
    ) -> bool:
        """
        运行推断

        Args:
            evidence: 证据节点及其状态 {节点ID: 状态}
            algorithm: 推断算法

        Returns:
            是否成功
        """
        if self.inference_engine is None:
            self.error("推断引擎未初始化")
            return False

        if not evidence:
            self.error("未提供证据")
            return False

        self.step(f"正在运行推断 (算法: {algorithm})...")
        self.log(f"证据: {evidence}", "INFO")

        try:
            # 转换算法字符串
            algo_type = AlgorithmType.VARIABLE_ELIMINATION
            if algorithm == "belief_propagation":
                algo_type = AlgorithmType.BELIEF_PROPAGATION

            # 执行推断
            self.last_result = self.inference_engine.infer(
                evidence=evidence,
                query_nodes=self.dag.get_root_cause_nodes(),
                algorithm=algo_type
            )

            self.log("推断完成", "INFO")

            # 排名根因
            ranker = RootCauseRanker(dag=self.dag)
            self.root_causes = ranker.rank(self.last_result)

            # 显示TOP结果
            self.log("推断结果 - TOP5根因:", "INFO")
            for i, rc in enumerate(self.root_causes[:5], 1):
                state_label = ranker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state)
                self.log(
                    f"  {i}. {rc.description or rc.node_id}: {state_label} ({rc.probability*100:.1f}%)",
                    "INFO"
                )

            self.success("推断完成")
            return True

        except Exception as e:
            self.error(f"推断执行失败: {e}")
            return False

    def generate_reports(self, output_dir: str, prefix: str = "qc_analysis") -> bool:
        """
        生成报告

        Args:
            output_dir: 输出目录
            prefix: 文件名前缀

        Returns:
            是否成功
        """
        if not self.root_causes:
            self.error("无推断结果，请先运行推断")
            return False

        if self.last_result is None:
            self.error("推断结果无效")
            return False

        self.step("正在生成报告...")

        try:
            # 生成报告
            generator = ReportGenerator(output_dir=output_dir)
            evidence = self.last_result.observed_evidence

            reports = generator.generate_full_report(
                root_causes=self.root_causes,
                observed_evidence=evidence,
                inference_result=self.last_result,
                prefix=prefix
            )

            self.log("报告已生成:", "INFO")
            for report_type, report_path in reports.items():
                self.log(f"  - {report_type}: {report_path}", "INFO")

            # 生成HTML因果图
            if self.dag is not None:
                self.step("正在生成因果图...")
                posterior_probs = {}
                node_states = {}

                for rc in self.root_causes:
                    posterior_probs[rc.node_id] = rc.probability
                    node_states[rc.node_id] = rc.most_likely_state

                visualizer = DAGVisualizer(self.dag)
                dag_output_path = os.path.join(output_dir, f"{prefix}_dag.html")
                visualizer.generate_html(
                    output_path=dag_output_path,
                    posterior_probs=posterior_probs,
                    node_states=node_states,
                    title="质控异常因果追溯图"
                )
                self.log(f"因果图: {dag_output_path}", "INFO")

            self.success("报告生成完成")
            return True

        except Exception as e:
            self.error(f"报告生成失败: {e}")
            return False

    def run_full_pipeline(
        self,
        data_path: str,
        dag_config_path: str,
        evidence: Dict[str, str],
        output_dir: str,
        algorithm: str = "variable_elimination",
        cpd_method: str = "discrete",
        auto_anomaly: bool = False,
        template_name: Optional[str] = None
    ) -> bool:
        """
        运行完整推断流程

        Args:
            data_path: 数据文件路径
            dag_config_path: DAG配置文件路径
            evidence: 证据字典
            output_dir: 输出目录
            algorithm: 推断算法
            cpd_method: CPD构建方法
            auto_anomaly: 是否自动检测异常
            template_name: DAG模板名称（与dag_config_path互斥）

        Returns:
            是否成功
        """
        print("=" * 60)
        print("质控异常贝叶斯因果追溯引擎 - CLI")
        print("=" * 60)
        print()

        # 1. 加载数据
        if not self.load_data(data_path):
            return False
        print()

        # 2. 加载DAG
        if template_name:
            from src.dag_templates import get_template
            self.dag = get_template(template_name)
            is_valid, errors = self.dag.validate()
            if not is_valid:
                self.error(f"DAG验证失败: {errors}")
                return False
            root_nodes = self.dag.get_root_cause_nodes()
            intermediate_nodes = self.dag.get_intermediate_nodes()
            observable_nodes = self.dag.get_observable_nodes()
            self.log(f"DAG模板加载成功: {template_name}", "INFO")
            self.log(f"  - 根因节点: {len(root_nodes)}", "INFO")
            self.log(f"  - 中间变量: {len(intermediate_nodes)}", "INFO")
            self.log(f"  - 观测指标: {len(observable_nodes)}", "INFO")
            self.success("DAG配置加载完成")
        elif dag_config_path:
            if not self.load_dag(dag_config_path):
                return False
        else:
            self.error("未指定DAG配置或模板")
            return False
        print()

        # 3. 构建CPD
        if not self.build_cpds(method=cpd_method):
            return False
        print()

        # 3.5. 自动异常检测（如果启用）
        if auto_anomaly:
            from src.anomaly_detector import detect_anomalies
            self.step("正在自动检测异常节点...")
            dag_node_ids = [n for n in self.dag.graph.nodes()]
            anomaly_dicts, suggestions = detect_anomalies(
                self.data,
                method='iqr',
                dag_nodes=dag_node_ids
            )

            if suggestions:
                print(f"  检测到 {len(suggestions)} 个异常节点:")
                for sugg in suggestions:
                    print(f"    - {sugg}")
                # 将检测到的异常注入evidence字典
                for sugg in suggestions:
                    if ':' in sugg:
                        node_id, severity = sugg.split(':', 1)
                        evidence[node_id.strip()] = severity.strip()
            else:
                print("  未检测到显著异常，将使用正常数据运行推断")
            print()

        # 4. 初始化推断引擎
        if not self.setup_inference_engine():
            return False
        print()

        # 5. 运行推断
        if not self.run_inference(evidence, algorithm):
            return False
        print()

        # 6. 生成报告
        if not self.generate_reports(output_dir):
            return False
        print()

        print("=" * 60)
        print("分析完成！")
        print(f"输出目录: {output_dir}")
        print("=" * 60)

        return True

    def interactive_mode(self, dag_config_path: str, data_path: Optional[str] = None) -> None:
        """
        交互式模式 - 支持what-if实时分析

        Args:
            dag_config_path: DAG配置文件路径
            data_path: 数据文件路径（可选）
        """
        print("=" * 60)
        print("质控异常贝叶斯因果追溯引擎 - 交互模式 (What-If分析)")
        print("=" * 60)
        print()

        # 加载DAG
        if not self.load_dag(dag_config_path):
            return

        print()
        print("可用节点:")
        for node_id in self.dag.graph.nodes():
            node_info = self.dag.get_node_info(node_id)
            node_type = node_info['type']
            states = node_info['states']
            desc = node_info['description'] or node_id
            print(f"  - {node_id}: {desc} ({node_type}), 状态: {states}")

        print()
        print("提示: 输入格式为 node_id:STATE，例如: infection_rate:HIGH")
        print("      每添加一个异常，系统实时更新根因后验概率 (What-If分析)")
        print("      输入 'run' 执行完整推断并生成报告")
        print("      输入 'clear' 清除所有异常")
        print("      输入 'quit' 或 'exit' 退出")
        print()

        # 加载数据（如提供）
        if data_path:
            print()
            if not self.load_data(data_path):
                return
            print()

            if not self.build_cpds():
                return
            print()

            if not self.setup_inference_engine():
                return
            print()

        # 交互循环
        evidence = {}
        while True:
            try:
                # 显示当前evidence状态
                if evidence:
                    print("\n当前异常配置:")
                    for k, v in evidence.items():
                        print(f"  - {k} = {v}")
                    print()

                user_input = input("请输入异常节点 (node:state): ").strip()

                if user_input.lower() in ('quit', 'exit', 'q'):
                    print("退出交互模式")
                    break

                if user_input.lower() == 'run':
                    if not evidence:
                        print("请先输入至少一个异常节点")
                        continue

                    if self.inference_engine is None:
                        print("推断引擎未初始化")
                        continue

                    print()
                    if not self.run_inference(evidence):
                        continue
                    print()

                    # 生成报告
                    output_dir = input("输出目录 [output_interactive]: ").strip() or "output_interactive"
                    if output_dir:
                        print()
                        self.generate_reports(output_dir)
                        print()

                    evidence = {}  # 重置，准备下一次分析
                    continue

                if user_input.lower() == 'clear':
                    evidence = {}
                    print("已清除所有异常节点")
                    continue

                if user_input.lower() == 'show':
                    # 显示当前what-if结果
                    if evidence and self.inference_engine:
                        print("\n[What-If分析] 当前后验概率:")
                        if not self._run_whatif_inference(evidence):
                            print("  (无法计算，请检查异常配置)")
                    else:
                        print("无异常配置或推断引擎未就绪")
                    continue

                # 解析输入
                if ':' not in user_input:
                    print("格式错误，请使用 node:state 格式")
                    continue

                node_id, state = user_input.split(':', 1)
                node_id = node_id.strip()
                state = state.strip().upper()

                if node_id not in self.dag.graph.nodes():
                    print(f"节点不存在: {node_id}")
                    continue

                node_info = self.dag.get_node_info(node_id)
                if state not in node_info['states']:
                    print(f"状态无效: {state}，可用状态: {node_info['states']}")
                    continue

                evidence[node_id] = state
                print(f"已添加异常: {node_id} = {state}")

                # What-If分析：实时显示后验概率变化
                if self.inference_engine:
                    print("\n[What-If分析] 后验概率更新:")
                    self._run_whatif_inference(evidence)
                    print()

            except KeyboardInterrupt:
                print("\n退出交互模式")
                break
            except EOFError:
                break

    def _run_whatif_inference(self, evidence: Dict[str, str]) -> bool:
        """
        运行what-if推断并显示实时结果

        Args:
            evidence: 当前证据配置

        Returns:
            是否成功
        """
        if self.inference_engine is None or self.dag is None:
            return False

        try:
            # 查询根因节点，但排除已经在evidence中的节点
            all_root_nodes = self.dag.get_root_cause_nodes()
            query_nodes = [n for n in all_root_nodes if n not in evidence]

            if not query_nodes:
                print("  (所有根因节点已在异常配置中，无剩余可查询节点)")
                return True

            result = self.inference_engine.infer(
                evidence=evidence,
                query_nodes=query_nodes,
                algorithm=AlgorithmType.VARIABLE_ELIMINATION
            )

            # 排名根因
            ranker = RootCauseRanker(dag=self.dag)
            root_causes = ranker.rank(result)

            # 显示TOP5根因
            for i, rc in enumerate(root_causes[:5], 1):
                state_label = ranker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state)
                prob_pct = rc.probability * 100
                bar_len = int(prob_pct / 5)
                bar = '█' * bar_len + '░' * (20 - bar_len)
                print(f"  {i}. {rc.description or rc.node_id}: {state_label} [{bar}] {prob_pct:.1f}%")

            return True

        except Exception as e:
            print(f"  (推断计算失败: {e})")
            return False


def main():
    """CLI入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description='质控异常贝叶斯因果追溯引擎 - CLI交互界面',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 完整推断流程
  python -m src.cli --data data/infection_synthetic.csv \\
                    --dag-config data/example_dag_infection.yaml \\
                    --anomaly infection_rate:HIGH \\
                    --output-dir output

  # 交互模式
  python -m src.cli --interactive \\
                    --dag-config data/example_dag_infection.yaml \\
                    --data data/infection_synthetic.csv

  # 指定推断算法
  python -m src.cli --data data/infection_synthetic.csv \\
                    --dag-config data/example_dag_infection.yaml \\
                    --anomaly infection_rate:HIGH \\
                    --algorithm belief_propagation \\
                    --output-dir output

  # 自动异常检测
  python -m src.cli --data data/infection_synthetic.csv \\
                    --template infection \\
                    --auto-anomaly \\
                    --output-dir output
        """
    )

    # 输入输出参数
    parser.add_argument('--data', '-d', type=str,
                        help='质控指标数据文件路径 (CSV/Excel/JSON)')
    parser.add_argument('--dag-config', '-c', type=str,
                        help='DAG YAML配置文件路径')
    parser.add_argument('--template', '-t', type=str,
                        choices=['infection', 'surgery', 'transfusion', 'drug_reaction'],
                        help='使用预置DAG模板')
    parser.add_argument('--output-dir', '-o', type=str, default='output',
                        help='输出目录 (默认: output)')

    # 自动异常检测
    parser.add_argument('--auto-anomaly', action='store_true',
                        help='自动从数据中检测异常节点')

    # 异常配置
    parser.add_argument('--anomaly', '-a', type=str,
                        help='异常节点配置，格式: node:value')

    # 推断选项
    parser.add_argument('--algorithm', type=str,
                        choices=['variable_elimination', 'belief_propagation'],
                        default='variable_elimination',
                        help='推断算法 (默认: variable_elimination)')
    parser.add_argument('--cpd-method', type=str,
                        choices=['discrete'],
                        default='discrete',
                        help='CPD构建方法 (默认: discrete)')

    # 交互模式
    parser.add_argument('--interactive', '-i', action='store_true',
                        help='交互式模式')

    # 详细输出
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='显示详细日志')

    args = parser.parse_args()

    # 创建CLI实例
    cli = CLI(verbose=args.verbose)

    # 交互模式
    if args.interactive:
        if not args.dag_config:
            parser.error("交互模式需要指定 --dag-config")
        cli.interactive_mode(args.dag_config, args.data)
        return

    # 完整流程模式
    if not args.data:
        parser.error("需要指定 --data 参数")

    if not args.dag_config and not args.template:
        parser.error("需要指定 --dag-config 或 --template 参数")

    if not args.anomaly and not args.auto_anomaly:
        parser.error("需要指定 --anomaly 参数或使用 --auto-anomaly 自动检测异常")

    # 解析异常配置
    evidence = {}
    if args.anomaly:
        for pair in args.anomaly.split(','):
            if ':' in pair:
                node, value = pair.split(':', 1)
                evidence[node.strip()] = value.strip().upper()

    # 运行完整流程
    success = cli.run_full_pipeline(
        data_path=args.data,
        dag_config_path=args.dag_config or '',
        evidence=evidence,
        output_dir=args.output_dir,
        algorithm=args.algorithm,
        cpd_method=args.cpd_method,
        auto_anomaly=args.auto_anomaly,
        template_name=args.template
    )

    sys.exit(0 if success else 1)


if __name__ == '__main__':
    main()
