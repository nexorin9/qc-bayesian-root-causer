#!/usr/bin/env python3
"""
质控异常贝叶斯因果追溯引擎 - 主入口
QC Bayesian Root Cause Engine - Main Entry Point

Usage:
    python -m src.main --data <data_file> --dag-config <dag_yaml> --anomaly <node:value> --output-dir <output_dir>
    python -m src.main --template <template_name> --data <data_file> --anomaly <node:value> --output-dir <output_dir>
"""

import argparse
import sys
import os


def parse_anomaly_string(anomaly_str: str) -> dict:
    """
    解析异常字符串，格式: node_name:value
    例如: infection_rate:HIGH, catheter_infection:MEDIUM
    """
    result = {}
    if not anomaly_str:
        return result

    pairs = anomaly_str.split(',')
    for pair in pairs:
        if ':' in pair:
            node, value = pair.split(':', 1)
            result[node.strip()] = value.strip()
    return result


def validate_args(args) -> bool:
    """验证命令行参数"""
    if not args.data:
        print("错误: 必须指定 --data 参数")
        return False

    if not os.path.exists(args.data):
        print(f"错误: 数据文件不存在: {args.data}")
        return False

    if not args.dag_config and not args.template:
        print("错误: 必须指定 --dag-config 或 --template 参数")
        return False

    if args.dag_config and not os.path.exists(args.dag_config):
        print(f"错误: DAG配置文件不存在: {args.dag_config}")
        return False

    if not args.output_dir:
        print("错误: 必须指定 --output-dir 参数")
        return False

    if not args.anomaly and not args.auto_anomaly:
        print("错误: 必须指定 --anomaly 参数或使用 --auto-anomaly 自动检测异常")
        return False

    return True


def run_inference(args):
    """
    运行贝叶斯推断流程
    """
    import sys
    # 确保src模块可导入
    src_dir = os.path.join(os.path.dirname(__file__))
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    print("=" * 60)
    print("质控异常贝叶斯因果追溯引擎")
    print("QC Bayesian Root Cause Engine")
    print("=" * 60)

    # 解析异常配置
    anomalies = parse_anomaly_string(args.anomaly)
    print("\n[配置]")
    print(f"  数据文件: {args.data}")
    print(f"  DAG配置: {args.dag_config or 'N/A (使用模板)'}")
    print(f"  DAG模板: {args.template or 'N/A'}")
    print(f"  异常节点: {anomalies}")
    print(f"  输出目录: {args.output_dir}")

    try:
        # 1. 加载数据
        print("\n[1/6] 加载数据...")
        from data_loader import load_and_validate
        df = load_and_validate(args.data, clean=True, fillna_method='mode')
        print(f"  数据加载成功: {len(df)} 行 × {len(df.columns)} 列")

        # 2. 加载DAG
        print("\n[2/6] 加载因果DAG...")
        from dag_model import QCIndicatorDAG

        if args.dag_config:
            dag = QCIndicatorDAG.from_yaml(args.dag_config)
            print(f"  DAG加载成功: {len(dag.graph.nodes())} 节点, {len(dag.graph.edges())} 边")
        else:
            # 使用模板
            from dag_templates import get_template
            dag = get_template(args.template)
            print(f"  DAG模板加载成功: {args.template}")

        # 3. 构建CPD
        print("\n[3/6] 构建条件概率表...")
        from cpd_builder import CPDBuilder
        cpd_builder = CPDBuilder(dag)
        cpds = cpd_builder.build_all_cpds(df, method='discrete')
        print(f"  CPD构建完成: {len(cpds)} 个节点")

        # 3.5. 自动异常检测（如果启用）
        if args.auto_anomaly:
            print("\n[3.5/6] 自动检测异常节点...")
            from anomaly_detector import detect_anomalies
            dag_node_ids = [n for n in dag.graph.nodes()]
            anomaly_dicts, suggestions = detect_anomalies(
                df,
                method='iqr',
                dag_nodes=dag_node_ids
            )

            if suggestions:
                print(f"  检测到 {len(suggestions)} 个异常节点:")
                for sugg in suggestions:
                    print(f"    - {sugg}")
                # 将检测到的异常注入anomalies字典
                for sugg in suggestions:
                    if ':' in sugg:
                        node_id, severity = sugg.split(':', 1)
                        anomalies[node_id.strip()] = severity.strip()
            else:
                print("  未检测到显著异常，将使用正常数据运行推断")

        # 4. 运行推断
        print("\n[4/6] 运行贝叶斯推断...")
        from inference_engine import BayesianInferenceEngine, AlgorithmType
        engine = BayesianInferenceEngine(dag, cpds)

        algo_map = {
            'variable_elimination': AlgorithmType.VARIABLE_ELIMINATION,
            'belief_propagation': AlgorithmType.BELIEF_PROPAGATION,
        }
        algo = algo_map.get(args.algorithm, AlgorithmType.VARIABLE_ELIMINATION)

        result = engine.infer(
            evidence=anomalies,
            query_nodes=None,
            algorithm=algo
        )
        print(f"  推断完成，使用算法: {args.algorithm}")

        # 5. 根因排名
        print("\n[5/6] 生成根因排名...")
        from root_cause_ranker import RootCauseRanker
        from visualizer import DAGVisualizer
        from report_generator import ReportGenerator

        # 节点描述
        node_descriptions = {}
        for node_id in dag.graph.nodes():
            info = dag.get_node_info(node_id)
            node_descriptions[node_id] = info.get('description', '')

        ranker = RootCauseRanker(dag=dag, node_descriptions=node_descriptions)
        root_causes = ranker.rank(result)
        summary = ranker.generate_summary(root_causes, anomalies)
        print(f"  根因排名完成: {len(root_causes)} 个候选根因")
        print(summary)

        # 6. 生成报告
        print("\n[6/6] 生成报告...")
        os.makedirs(args.output_dir, exist_ok=True)

        # 生成结构化数据
        posterior_probs = {}
        node_states = {}
        for rc in root_causes:
            posterior_probs[rc.node_id] = rc.probability
            node_states[rc.node_id] = rc.most_likely_state

        # HTML因果图
        visualizer = DAGVisualizer(dag)
        html_path = os.path.join(args.output_dir, 'causal_graph.html')
        visualizer.generate_html(
            output_path=html_path,
            posterior_probs=posterior_probs,
            node_states=node_states,
            title="质控异常贝叶斯根因追溯因果图"
        )

        # HTML报告
        report_gen = ReportGenerator(output_dir=args.output_dir)
        reports = report_gen.generate_full_report(
            root_causes=root_causes,
            observed_evidence=anomalies,
            inference_result=result,
            prefix="qc_analysis"
        )

        print("\n[完成] 报告已生成:")
        print(f"  - 因果图: {html_path}")
        print(f"  - CSV明细: {reports.get('csv_detail', 'N/A')}")
        print(f"  - CSV汇总: {reports.get('csv_summary', 'N/A')}")
        print(f"  - HTML报告: {reports.get('html_report', 'N/A')}")

    except Exception as e:
        import traceback
        print(f"\n[错误] 推断流程失败: {e}")
        traceback.print_exc()
        sys.exit(1)


def run_interactive_mode(args):
    """
    运行交互式what-if分析模式
    """
    from src.cli import CLI

    print("=" * 60)
    print("质控异常贝叶斯因果追溯引擎 - 交互模式")
    print("=" * 60)

    cli = CLI(verbose=args.verbose)

    # 交互模式
    if args.interactive:
        if not args.dag_config and not args.template:
            print("错误: 交互模式需要指定 --dag-config 或 --template 参数")
            sys.exit(1)

        dag_config = args.dag_config
        if args.template:
            # 从模板生成临时配置文件
            from src.dag_templates import get_template
            _ = get_template(args.template)
            # 将dag导出为yaml（如果支持）或使用默认配置
            temp_dag_config = f"data/example_dag_{args.template}.yaml"
            if os.path.exists(temp_dag_config):
                dag_config = temp_dag_config
            else:
                print(f"错误: 找不到模板对应的DAG配置文件: {temp_dag_config}")
                sys.exit(1)

        cli.interactive_mode(dag_config, args.data)
        return

    # 非交互模式继续原有流程
    run_inference(args)


def main():
    parser = argparse.ArgumentParser(
        description='质控异常贝叶斯因果追溯引擎 - 用贝叶斯网络对院感/质控指标异常进行根因追溯',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  # 使用DAG配置文件
  python -m src.main --data data/infection_synthetic.csv \\
                     --dag-config data/example_dag_infection.yaml \\
                     --anomaly infection_rate:HIGH \\
                     --output-dir output

  # 使用预置模板
  python -m src.main --template infection \\
                     --data data/infection_synthetic.csv \\
                     --anomaly infection_rate:HIGH \\
                     --output-dir output

  # 自动异常检测
  python -m src.main --template infection \\
                     --data data/infection_synthetic.csv \\
                     --auto-anomaly \\
                     --output-dir output

  # 交互模式
  python -m src.main --interactive \\
                     --dag-config data/example_dag_infection.yaml \\
                     --data data/infection_synthetic.csv \\
                     --output-dir output
        """
    )

    # 必需参数
    parser.add_argument('--data', '-d',
                        type=str,
                        required=True,
                        help='质控指标数据文件路径 (CSV/Excel/JSON)')

    # DAG配置参数（与template互斥）
    parser.add_argument('--dag-config', '-c',
                        type=str,
                        help='DAG YAML配置文件路径')

    # 模板参数（与dag-config互斥）
    parser.add_argument('--template', '-t',
                        type=str,
                        choices=['infection', 'surgery', 'transfusion', 'drug_reaction'],
                        help='使用预置DAG模板')

    # 自动异常检测（与--anomaly互斥，但可省略--anomaly）
    parser.add_argument('--auto-anomaly',
                        action='store_true',
                        help='自动从数据中检测异常节点')

    # 异常配置
    parser.add_argument('--anomaly', '-a',
                        type=str,
                        help='异常节点配置，格式: node:value (多个用逗号分隔)')

    # 交互模式
    parser.add_argument('--interactive', '-i',
                        action='store_true',
                        help='交互式模式，支持what-if分析')

    # 输出目录
    parser.add_argument('--output-dir', '-o',
                        type=str,
                        required=True,
                        help='输出目录路径')

    # 推断算法选择
    parser.add_argument('--algorithm',
                        type=str,
                        choices=['variable_elimination', 'belief_propagation', 'mcmc'],
                        default='variable_elimination',
                        help='贝叶斯推断算法 (默认: variable_elimination)')

    # 详细输出
    parser.add_argument('--verbose', '-v',
                        action='store_true',
                        help='显示详细日志')

    # 批量模式
    parser.add_argument('--batch',
                        action='store_true',
                        help='批量推断模式')

    # 科室列名（用于批量推断）
    parser.add_argument('--department-column',
                        type=str,
                        default='department',
                        help='数据中科室列的名称 (默认: department)')

    # 版本
    parser.add_argument('--version', action='version', version='%(prog)s 0.1.0')

    args = parser.parse_args()

    # 交互模式
    if args.interactive:
        run_interactive_mode(args)
        return

    # 验证参数
    if not validate_args(args):
        parser.print_help()
        sys.exit(1)

    # 执行推断
    run_inference(args)


if __name__ == '__main__':
    main()
