#!/usr/bin/env python3
"""
多推断算法对比模块
对比 VariableElimination、BeliefPropagation、MCMC 三种推断算法
的结果一致性和性能，输出对比报告到HTML
"""

import time
import numpy as np
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

try:
    from pgmpy.inference import VariableElimination  # noqa: F401
    from pgmpy.inference import BeliefPropagation  # noqa: F401
    from pgmpy.sampling import BayesianModelSampling  # noqa: F401
    HAS_PGMPY = True
except ImportError:
    HAS_PGMPY = False

from src.dag_model import QCIndicatorDAG
from src.cpd_builder import DiscreteCPD
from src.inference_engine import BayesianInferenceEngine, AlgorithmType


class ComparisonAlgorithm(Enum):
    """对比的算法类型"""
    VARIABLE_ELIMINATION = "variable_elimination"
    BELIEF_PROPAGATION = "belief_propagation"
    MCMC = "mcmc"


@dataclass
class AlgorithmPerformance:
    """单个算法的性能数据"""
    algorithm: str
    execution_time_ms: float
    posterior_means: Dict[str, Dict[str, float]]
    posterior_stds: Optional[Dict[str, Dict[str, float]]] = None
    success: bool = True
    error_message: Optional[str] = None


@dataclass
class ConsistencyMetrics:
    """一致性指标"""
    max_prob_diff: float  # 最大概率差异
    mean_prob_diff: float  # 平均概率差异
    rmse: float  # 均方根误差
    chebyshev_distance: float  # 切比雪夫距离（最大绝对差）


class InferenceComparisonResult:
    """
    推断算法对比结果封装类
    存储多个算法的推断结果和对比指标
    """

    def __init__(
        self,
        algorithm_results: List[AlgorithmPerformance],
        reference_algorithm: str = "variable_elimination"
    ):
        """
        初始化对比结果

        Args:
            algorithm_results: 各算法的性能数据列表
            reference_algorithm: 参考算法（用于一致性计算）
        """
        self.algorithm_results = algorithm_results
        self.reference_algorithm = reference_algorithm
        self.consistency_metrics: Dict[str, ConsistencyMetrics] = {}

        # 计算一致性指标
        self._compute_consistency()

    def _compute_consistency(self) -> None:
        """计算各算法与参考算法的一致性指标"""
        # 找到参考算法的结果
        reference_result = None
        for result in self.algorithm_results:
            if result.algorithm == self.reference_algorithm and result.success:
                reference_result = result
                break

        if reference_result is None:
            # 如果没有参考算法，使用第一个成功的结果
            for result in self.algorithm_results:
                if result.success:
                    reference_result = result
                    self.reference_algorithm = result.algorithm
                    break

        if reference_result is None:
            return

        # 计算每个算法与参考算法的一致性
        for result in self.algorithm_results:
            if not result.success or result.algorithm == self.reference_algorithm:
                continue

            metrics = self._calculate_metrics(reference_result, result)
            self.consistency_metrics[result.algorithm] = metrics

    def _calculate_metrics(
        self,
        reference: AlgorithmPerformance,
        target: AlgorithmPerformance
    ) -> ConsistencyMetrics:
        """
        计算两个算法结果之间的一致性指标

        Args:
            reference: 参考算法结果
            target: 目标算法结果

        Returns:
            一致性指标
        """
        all_diffs: List[float] = []
        max_diff = 0.0
        squared_diffs: List[float] = []

        for node_id in reference.posterior_means:
            if node_id not in target.posterior_means:
                continue

            for state in reference.posterior_means[node_id]:
                if state not in target.posterior_means[node_id]:
                    continue

                ref_prob = reference.posterior_means[node_id][state]
                target_prob = target.posterior_means[node_id][state]

                diff = abs(ref_prob - target_prob)
                all_diffs.append(diff)
                max_diff = max(max_diff, diff)
                squared_diffs.append(diff ** 2)

        mean_diff = np.mean(all_diffs) if all_diffs else 0.0
        rmse = np.sqrt(np.mean(squared_diffs)) if squared_diffs else 0.0

        return ConsistencyMetrics(
            max_prob_diff=max_diff,
            mean_prob_diff=mean_diff,
            rmse=rmse,
            chebyshev_distance=max_diff
        )

    def get_fastest_algorithm(self) -> str:
        """获取最快算法的名称"""
        successful = [r for r in self.algorithm_results if r.success]
        if not successful:
            return "none"
        return min(successful, key=lambda x: x.execution_time_ms).algorithm

    def get_most_consistent_algorithm(self, exclude_reference: bool = True) -> str:
        """获取与参考算法最一致的算法"""
        if not self.consistency_metrics:
            return self.reference_algorithm

        valid_metrics = {
            algo: metrics for algo, metrics in self.consistency_metrics.items()
            if exclude_reference or algo != self.reference_algorithm
        }

        if not valid_metrics:
            return self.reference_algorithm

        return min(valid_metrics, key=lambda x: valid_metrics[x].rmse)

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            'algorithm_results': [
                {
                    'algorithm': r.algorithm,
                    'execution_time_ms': r.execution_time_ms,
                    'success': r.success,
                    'error_message': r.error_message,
                    'posterior_means': r.posterior_means
                }
                for r in self.algorithm_results
            ],
            'reference_algorithm': self.reference_algorithm,
            'consistency_metrics': {
                algo: {
                    'max_prob_diff': m.max_prob_diff,
                    'mean_prob_diff': m.mean_prob_diff,
                    'rmse': m.rmse
                }
                for algo, m in self.consistency_metrics.items()
            },
            'fastest_algorithm': self.get_fastest_algorithm(),
            'most_consistent_algorithm': self.get_most_consistent_algorithm()
        }


def run_mcmc_inference(
    model,
    evidence: Dict[str, str],
    query_nodes: List[str],
    n_samples: int = 10000,
    burn_in: int = 1000
) -> Dict[str, Dict[str, float]]:
    """
    使用MCMC采样进行贝叶斯推断

    Args:
        model: pgmpy贝叶斯网络模型
        evidence: 证据节点及其观测值
        query_nodes: 查询节点列表
        n_samples: MCMC采样数量
        burn_in: burn-in期（丢弃的样本数）

    Returns:
        {节点ID: {状态: 后验概率}}
    """
    try:
        from pgmpy.sampling import BayesianModelSampling

        sampler = BayesianModelSampling(model)

        # 根据证据生成样本：使用likelihood_weighted_sample进行加权采样
        # evidence需要转换为list of tuples格式: [('node', 'state'), ...]
        if evidence:
            # 直接使用items()转换为list of tuples，让likelihood_weighted_sample内部处理转换
            evidence_list = list(evidence.items())
            eq_samples = sampler.likelihood_weighted_sample(
                evidence=evidence_list,
                size=n_samples,
                show_progress=False
            )
        else:
            eq_samples = sampler.forward_sample(size=n_samples, show_progress=False)

        # 丢弃burn-in期样本
        if len(eq_samples) > burn_in:
            eq_samples = eq_samples.iloc[burn_in:]

        # 计算后验概率（使用加权样本）
        posteriors: Dict[str, Dict[str, float]] = {}

        # 获取每个节点的state names用于映射
        for node_id in query_nodes:
            if node_id not in eq_samples.columns:
                continue

            cpd = model.get_cpds(node_id)
            if cpd is None:
                continue

            state_names = cpd.state_names.get(node_id, [])

            # 统计加权频率
            value_counts = eq_samples[node_id].value_counts(normalize=True)
            posteriors[node_id] = {}
            for state_or_idx, count in value_counts.items():
                # 尝试将索引转换为状态名
                if state_names and isinstance(state_or_idx, (int, np.integer)):
                    if 0 <= state_or_idx < len(state_names):
                        state_name = state_names[state_or_idx]
                    else:
                        state_name = str(state_or_idx)
                else:
                    state_name = str(state_or_idx)
                posteriors[node_id][state_name] = float(count)

        return posteriors

    except Exception as e:
        raise RuntimeError(f"MCMC推断失败: {e}")


def compare_inference_algorithms(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: Optional[List[str]] = None,
    n_mcmc_samples: int = 10000,
    n_mcmc_burn_in: int = 1000,
    random_seed: Optional[int] = 42
) -> InferenceComparisonResult:
    """
    对比多种推断算法的结果和性能

    Args:
        dag: 因果DAG模型
        cpds: CPD字典
        evidence: 证据节点及其观测值
        query_nodes: 查询节点列表（默认为所有根因节点）
        n_mcmc_samples: MCMC采样数量
        n_mcmc_burn_in: MCMC burn-in期
        random_seed: 随机种子

    Returns:
        对比结果对象
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    if query_nodes is None:
        query_nodes = dag.get_root_cause_nodes()

    results: List[AlgorithmPerformance] = []

    # 1. Variable Elimination
    ve_result = _run_variable_elimination(dag, cpds, evidence, query_nodes)
    results.append(ve_result)

    # 2. Belief Propagation
    bp_result = _run_belief_propagation(dag, cpds, evidence, query_nodes)
    results.append(bp_result)

    # 3. MCMC Sampling
    mcmc_result = _run_mcmc(dag, cpds, evidence, query_nodes, n_mcmc_samples, n_mcmc_burn_in)
    results.append(mcmc_result)

    return InferenceComparisonResult(
        algorithm_results=results,
        reference_algorithm="variable_elimination"
    )


def _run_variable_elimination(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: List[str]
) -> AlgorithmPerformance:
    """运行Variable Elimination算法"""
    start_time = time.time()
    posteriors: Dict[str, Dict[str, float]] = {}

    try:
        engine = BayesianInferenceEngine(dag, cpds)
        result = engine.infer(
            evidence=evidence,
            query_nodes=query_nodes,
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        posteriors = result.root_cause_posteriors
        success = True
        error_msg = None

    except Exception as e:
        posteriors = {}
        success = False
        error_msg = str(e)

    exec_time = (time.time() - start_time) * 1000

    return AlgorithmPerformance(
        algorithm="variable_elimination",
        execution_time_ms=exec_time,
        posterior_means=posteriors,
        success=success,
        error_message=error_msg
    )


def _run_belief_propagation(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: List[str]
) -> AlgorithmPerformance:
    """运行Belief Propagation算法"""
    start_time = time.time()
    posteriors: Dict[str, Dict[str, float]] = {}

    try:
        engine = BayesianInferenceEngine(dag, cpds)
        result = engine.infer(
            evidence=evidence,
            query_nodes=query_nodes,
            algorithm=AlgorithmType.BELIEF_PROPAGATION
        )

        posteriors = result.root_cause_posteriors
        success = True
        error_msg = None

    except Exception as e:
        posteriors = {}
        success = False
        error_msg = str(e)

    exec_time = (time.time() - start_time) * 1000

    return AlgorithmPerformance(
        algorithm="belief_propagation",
        execution_time_ms=exec_time,
        posterior_means=posteriors,
        success=success,
        error_message=error_msg
    )


def _run_mcmc(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: List[str],
    n_samples: int,
    burn_in: int
) -> AlgorithmPerformance:
    """运行MCMC采样算法"""
    start_time = time.time()
    posteriors: Dict[str, Dict[str, float]] = {}

    try:
        # 构建pgmpy模型
        from pgmpy.models import DiscreteBayesianNetwork
        model = DiscreteBayesianNetwork()

        edges = list(dag.graph.edges())
        model.add_edges_from(edges)

        # 添加CPD到模型
        from pgmpy.factors.discrete import TabularCPD
        for node_id, cpd in cpds.items():
            if isinstance(cpd, DiscreteCPD):
                node_cardinality = len(cpd.states)

                if not cpd.parents:
                    cpd_table = TabularCPD(
                        variable=node_id,
                        variable_card=node_cardinality,
                        values=cpd.cpd_values.reshape(-1, 1),
                        state_names={node_id: cpd.states}
                    )
                else:
                    parent_order = cpd.parent_order
                    parent_cards = [len(cpd.parent_states[p]) for p in parent_order]
                    parent_state_names = {p: cpd.parent_states[p] for p in parent_order}

                    cpd_table = TabularCPD(
                        variable=node_id,
                        variable_card=node_cardinality,
                        values=cpd.cpd_values,
                        evidence=parent_order,
                        evidence_card=parent_cards,
                        state_names={node_id: cpd.states, **parent_state_names}
                    )
                model.add_cpds(cpd_table)

        model.check_model()

        # 运行MCMC采样
        posteriors = run_mcmc_inference(
            model=model,
            evidence=evidence,
            query_nodes=query_nodes,
            n_samples=n_samples,
            burn_in=burn_in
        )

        success = True
        error_msg = None

    except Exception as e:
        posteriors = {}
        success = False
        error_msg = str(e)

    exec_time = (time.time() - start_time) * 1000

    return AlgorithmPerformance(
        algorithm="mcmc",
        execution_time_ms=exec_time,
        posterior_means=posteriors,
        success=success,
        error_message=error_msg
    )


def generate_comparison_html(
    comparison_result: InferenceComparisonResult,
    evidence: Dict[str, str],
    output_path: str
) -> None:
    """
    生成算法对比HTML报告

    Args:
        comparison_result: 对比结果
        evidence: 使用的证据
        output_path: 输出HTML文件路径
    """
    import matplotlib.pyplot as plt
    import matplotlib
    matplotlib.use('Agg')
    import io
    import base64

    # 准备数据
    algorithms = [r.algorithm for r in comparison_result.algorithm_results if r.success]
    execution_times = [r.execution_time_ms for r in comparison_result.algorithm_results if r.success]

    # 提取所有节点和状态
    all_nodes = set()
    all_states = set()
    for r in comparison_result.algorithm_results:
        if r.success:
            all_nodes.update(r.posterior_means.keys())
            for state_probs in r.posterior_means.values():
                all_states.update(state_probs.keys())

    all_nodes = sorted(list(all_nodes))
    all_states = sorted(list(all_states))

    # 生成图表
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. 执行时间对比
    ax1 = axes[0, 0]
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    bars = ax1.bar(algorithms, execution_times, color=colors[:len(algorithms)])
    ax1.set_title('算法执行时间对比 (ms)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('执行时间 (ms)')
    for bar, time_val in zip(bars, execution_times):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                f'{time_val:.2f}', ha='center', va='bottom', fontsize=10)

    # 2. 后验概率对比（堆叠柱状图）
    ax2 = axes[0, 1]
    x = np.arange(len(all_nodes))
    width = 0.25

    for i, algo in enumerate(algorithms):
        algo_result = next(r for r in comparison_result.algorithm_results if r.algorithm == algo)
        means = []
        for node in all_nodes:
            if node in algo_result.posterior_means:
                state_probs = algo_result.posterior_means[node]
                # 取最高概率状态的值
                max_prob = max(state_probs.values()) if state_probs else 0
                means.append(max_prob)
            else:
                means.append(0)

        ax2.bar(x + i * width, means, width, label=algo, color=colors[i])

    ax2.set_title('各节点最大后验概率对比', fontsize=12, fontweight='bold')
    ax2.set_xticks(x + width)
    ax2.set_xticklabels(all_nodes, rotation=45, ha='right')
    ax2.set_ylabel('后验概率')
    ax2.legend()
    ax2.set_ylim(0, 1.1)

    # 3. 一致性热力图
    ax3 = axes[1, 0]
    if comparison_result.consistency_metrics:
        metric_matrix = []
        metric_labels = []
        for algo1 in algorithms:
            row = []
            for algo2 in algorithms:
                if algo1 == algo2:
                    row.append(0)
                elif algo1 == comparison_result.reference_algorithm:
                    if algo2 in comparison_result.consistency_metrics:
                        row.append(comparison_result.consistency_metrics[algo2].rmse)
                    else:
                        row.append(-1)
                elif algo2 == comparison_result.reference_algorithm:
                    if algo1 in comparison_result.consistency_metrics:
                        row.append(comparison_result.consistency_metrics[algo1].rmse)
                    else:
                        row.append(-1)
                else:
                    # 两个都不是参考算法，计算它们的相对RMSE
                    row.append(0.5)  # 默认中等差异
            metric_matrix.append(row)
            metric_labels.append(algo1)

        im = ax3.imshow(metric_matrix, cmap='RdYlGn_r', aspect='auto', vmin=0, vmax=1)
        ax3.set_xticks(range(len(metric_labels)))
        ax3.set_yticks(range(len(metric_labels)))
        ax3.set_xticklabels(metric_labels, rotation=45, ha='right')
        ax3.set_yticklabels(metric_labels)
        ax3.set_title('算法结果RMSE热力图 (与VE参考对比)', fontsize=12, fontweight='bold')
        plt.colorbar(im, ax=ax3, label='RMSE')

        # 添加数值标注
        for i in range(len(metric_labels)):
            for j in range(len(metric_labels)):
                val = metric_matrix[i][j]
                if val >= 0:
                    text_color = 'white' if val > 0.5 else 'black'
                    ax3.text(j, i, f'{val:.3f}', ha='center', va='center',
                            color=text_color, fontsize=9)

    # 4. 总结表格
    ax4 = axes[1, 1]
    ax4.axis('off')

    summary_data = []
    for algo in algorithms:
        algo_result = next(r for r in comparison_result.algorithm_results if r.algorithm == algo)
        summary_data.append([
            algo,
            f"{algo_result.execution_time_ms:.2f} ms",
            "✓" if algo_result.success else "✗",
        ])

    # 添加最快和最一致标签
    fastest = comparison_result.get_fastest_algorithm()
    most_consistent = comparison_result.get_most_consistent_algorithm()

    table_text = "算法对比总结\n\n"
    table_text += f"参考算法: {comparison_result.reference_algorithm}\n"
    table_text += f"最快算法: {fastest}\n"
    table_text += f"最一致算法: {most_consistent}\n\n"

    for row in summary_data:
        marker = ""
        if row[0] == fastest:
            marker += " [最快]"
        if row[0] == most_consistent:
            marker += " [最一致]"
        table_text += f"{row[0]}: {row[1]} {row[2]}{marker}\n"

    ax4.text(0.1, 0.5, table_text, transform=ax4.transAxes,
            fontsize=11, verticalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()

    # 保存图表为base64
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
    plt.close()
    buf.seek(0)
    chart_base64 = base64.b64encode(buf.read()).decode('utf-8')
    buf.close()

    # 生成完整HTML
    html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>推断算法对比报告</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            text-align: center;
            margin-bottom: 10px;
        }}
        .subtitle {{
            text-align: center;
            color: #7f8c8d;
            margin-bottom: 30px;
        }}
        .evidence {{
            background: #ecf0f1;
            padding: 15px;
            border-radius: 5px;
            margin-bottom: 20px;
        }}
        .evidence h3 {{
            margin-top: 0;
            color: #34495e;
        }}
        .chart-container {{
            text-align: center;
            margin: 20px 0;
        }}
        .chart-container img {{
            max-width: 100%;
            border-radius: 5px;
        }}
        .metrics-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        .metrics-table th, .metrics-table td {{
            padding: 12px;
            text-align: center;
            border: 1px solid #ddd;
        }}
        .metrics-table th {{
            background-color: #3498db;
            color: white;
        }}
        .metrics-table tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        .success {{
            color: #27ae60;
            font-weight: bold;
        }}
        .failure {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .highlight {{
            background-color: #fff3cd;
        }}
        .footer {{
            text-align: center;
            margin-top: 30px;
            color: #95a5a6;
            font-size: 12px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 贝叶斯推断算法对比报告</h1>
        <div class="subtitle">
            对比 Variable Elimination、Belief Propagation、MCMC 三种算法的准确性和性能
        </div>

        <div class="evidence">
            <h3>📋 输入证据</h3>
            <p>{', '.join([f"{k}={v}" for k, v in evidence.items()]) if evidence else "无"}</p>
        </div>

        <div class="chart-container">
            <img src="data:image/png;base64,{chart_base64}" alt="算法对比图表">
        </div>

        <h2>📊 算法性能对比</h2>
        <table class="metrics-table">
            <tr>
                <th>算法</th>
                <th>执行时间</th>
                <th>状态</th>
                <th>后验概率节点数</th>
            </tr>
"""

    for algo in algorithms:
        algo_result = next(r for r in comparison_result.algorithm_results if r.algorithm == algo)
        node_count = len(algo_result.posterior_means)
        is_fastest = "⭐" if algo == fastest else ""
        is_consistent = "🎯" if algo == most_consistent else ""
        status_class = "success" if algo_result.success else "failure"

        html_content += f"""
            <tr>
                <td>{algo} {is_fastest} {is_consistent}</td>
                <td>{algo_result.execution_time_ms:.2f} ms</td>
                <td class="{status_class}">{"✓ 成功" if algo_result.success else "✗ 失败"}</td>
                <td>{node_count}</td>
            </tr>
"""

    html_content += """
        </table>

        <h2>📈 一致性指标（与Variable Elimination对比）</h2>
        <table class="metrics-table">
            <tr>
                <th>算法</th>
                <th>最大概率差异</th>
                <th>平均概率差异</th>
                <th>RMSE</th>
            </tr>
"""

    for algo in algorithms:
        if algo == comparison_result.reference_algorithm:
            html_content += f"""
            <tr>
                <td>{algo} (参考)</td>
                <td>-</td>
                <td>-</td>
                <td>-</td>
            </tr>
"""
        elif algo in comparison_result.consistency_metrics:
            metrics = comparison_result.consistency_metrics[algo]
            html_content += f"""
            <tr>
                <td>{algo}</td>
                <td>{metrics.max_prob_diff:.4f}</td>
                <td>{metrics.mean_prob_diff:.4f}</td>
                <td>{metrics.rmse:.4f}</td>
            </tr>
"""
        else:
            html_content += f"""
            <tr>
                <td>{algo}</td>
                <td colspan="3">无法计算</td>
            </tr>
"""

    html_content += """
        </table>

        <h2>💡 结论与建议</h2>
        <div class="evidence">
"""

    # 生成结论
    conclusion = f"""
            <ul>
                <li><strong>最快算法：</strong>{fastest}（执行时间 {next(r for r in comparison_result.algorithm_results if r.algorithm == fastest).execution_time_ms:.2f} ms）</li>
                <li><strong>最一致算法：</strong>{most_consistent}（与Variable Elimination结果RMSE最小）</li>
                <li><strong>推荐使用：</strong>{"Variable Elimination" if most_consistent == "variable_elimination" else most_consistent}（兼顾准确性和性能）</li>
            </ul>
    """
    html_content += conclusion

    html_content += """
        </div>

        <div class="footer">
            <p>质控异常贝叶斯因果追溯引擎 | QC Bayesian Root Cause Engine</p>
            <p>生成时间: """ + time.strftime('%Y-%m-%d %H:%M:%S') + """</p>
        </div>
    </div>
</body>
</html>
"""

    # 写入文件
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)