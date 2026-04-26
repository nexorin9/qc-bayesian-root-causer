#!/usr/bin/env python3
"""
推断结果可复现性验证模块
对同一输入（数据+DAG+异常）运行多次推断，验证结果一致性，输出重现性报告
"""

import numpy as np
import json
from typing import Dict, List, Optional, Any, Tuple
from pathlib import Path
from datetime import datetime

from src.inference_engine import (
    BayesianInferenceEngine,
    AlgorithmType
)
from src.dag_model import QCIndicatorDAG
from src.cpd_builder import DiscreteCPD


class ReproducibilityError(Exception):
    """可复现性验证异常"""
    pass


class ReproducibilityReport:
    """
    可复现性报告封装类
    存储多次推断结果的一致性分析
    """

    def __init__(
        self,
        run_count: int,
        identical_results: bool,
        max_abs_diff: float,
        mean_abs_diff: float,
        max_rel_diff: float,
        results: List[Dict[str, Any]],
        timestamp: str
    ):
        """
        初始化可复现性报告

        Args:
            run_count: 运行次数
            identical_results: 是否所有结果完全一致
            max_abs_diff: 最大绝对差异
            mean_abs_diff: 平均绝对差异
            max_rel_diff: 最大相对差异
            results: 各次运行的推断结果
            timestamp: 验证时间戳
        """
        self.run_count = run_count
        self.identical_results = identical_results
        self.max_abs_diff = max_abs_diff
        self.mean_abs_diff = mean_abs_diff
        self.max_rel_diff = max_rel_diff
        self.results = results
        self.timestamp = timestamp

    def is_reproducible(self, tolerance: float = 1e-6) -> bool:
        """
        判断结果是否可复现（基于绝对差异容差）

        Args:
            tolerance: 容差阈值（默认1e-6）

        Returns:
            是否可复现
        """
        return self.max_abs_diff < tolerance

    def get_summary(self) -> Dict[str, Any]:
        """获取报告摘要"""
        return {
            'run_count': self.run_count,
            'identical_results': self.identical_results,
            'max_abs_diff': self.max_abs_diff,
            'mean_abs_diff': self.mean_abs_diff,
            'max_rel_diff': self.max_rel_diff,
            'is_reproducible': self.is_reproducible(),
            'timestamp': self.timestamp
        }

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            'run_count': self.run_count,
            'identical_results': self.identical_results,
            'max_abs_diff': self.max_abs_diff,
            'mean_abs_diff': self.mean_abs_diff,
            'max_rel_diff': self.max_rel_diff,
            'is_reproducible': self.is_reproducible(),
            'results': self.results,
            'timestamp': self.timestamp
        }

    def to_html(self) -> str:
        """生成HTML格式报告"""
        summary = self.get_summary()
        reproducibility_status = "✅ 可复现" if summary['is_reproducible'] else "⚠️ 存在差异"

        html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>推断可复现性验证报告</title>
    <style>
        body {{ font-family: Arial, sans-serif; margin: 20px; }}
        .header {{ background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }}
        .summary {{ margin: 20px 0; }}
        .metric {{ display: inline-block; margin: 10px 20px 10px 0; padding: 15px; background: #ecf0f1; border-radius: 5px; }}
        .metric-label {{ font-size: 12px; color: #7f8c8d; }}
        .metric-value {{ font-size: 24px; font-weight: bold; color: #2c3e50; }}
        .status {{ padding: 15px; border-radius: 5px; margin: 20px 0; }}
        .status-pass {{ background: #d5f5e3; color: #27ae60; }}
        .status-fail {{ background: #fadbd8; color: #e74c3c; }}
        table {{ border-collapse: collapse; width: 100%; margin: 20px 0; }}
        th, td {{ border: 1px solid #ddd; padding: 12px; text-align: left; }}
        th {{ background: #34495e; color: white; }}
        tr:nth-child(even) {{ background: #f9f9f9; }}
        .node-section {{ margin: 20px 0; padding: 15px; background: #f8f9fa; border-radius: 5px; }}
    </style>
</head>
<body>
    <div class="header">
        <h1>🔄 推断可复现性验证报告</h1>
        <p>生成时间: {summary['timestamp']}</p>
    </div>

    <div class="summary">
        <h2>📊 验证摘要</h2>
        <div class="metric">
            <div class="metric-label">运行次数</div>
            <div class="metric-value">{summary['run_count']}</div>
        </div>
        <div class="metric">
            <div class="metric-label">最大绝对差异</div>
            <div class="metric-value">{summary['max_abs_diff']:.2e}</div>
        </div>
        <div class="metric">
            <div class="metric-label">平均绝对差异</div>
            <div class="metric-value">{summary['mean_abs_diff']:.2e}</div>
        </div>
        <div class="metric">
            <div class="metric-label">最大相对差异</div>
            <div class="metric-value">{summary['max_rel_diff']:.2e}</div>
        </div>
    </div>

    <div class="status {'status-pass' if summary['is_reproducible'] else 'status-fail'}">
        <h3>{reproducibility_status}</h3>
        <p>结论: {"所有推断结果完全一致，模型具有良好可复现性" if summary['identical_results'] else "推断结果存在数值差异，请检查模型稳定性"}</p>
    </div>
</body>
</html>
"""
        return html


def run_reproducibility_check(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: Optional[List[str]] = None,
    n_runs: int = 5,
    algorithm: AlgorithmType = AlgorithmType.VARIABLE_ELIMINATION,
    random_seed: Optional[int] = None
) -> ReproducibilityReport:
    """
    对同一输入运行多次推断，验证结果一致性

    Args:
        dag: 因果DAG模型
        cpds: CPD字典
        evidence: 证据节点及其观测值
        query_nodes: 查询节点列表
        n_runs: 运行次数（默认5）
        algorithm: 推断算法
        random_seed: 随机种子（如果指定，每次运行使用相同种子）

    Returns:
        可复现性报告

    Raises:
        ReproducibilityError: 验证失败
    """
    if n_runs < 2:
        raise ReproducibilityError("运行次数必须至少为2")

    results: List[Dict[str, Any]] = []
    all_posteriors: List[Dict[str, Dict[str, float]]] = []

    for i in range(n_runs):
        try:
            # 每次运行使用相同种子以确保完全可复现
            if random_seed is not None:
                np.random.seed(random_seed + i)

            # 重建推断引擎（模拟真实使用场景）
            engine = BayesianInferenceEngine(dag, cpds)

            # 执行推断
            result = engine.infer(
                evidence=evidence,
                query_nodes=query_nodes,
                algorithm=algorithm
            )

            # 收集结果
            results.append(result.to_dict())
            all_posteriors.append(result.root_cause_posteriors)

        except Exception as e:
            raise ReproducibilityError(f"第{i+1}次推断失败: {e}")

    # 计算一致性指标
    max_abs_diff = 0.0
    max_rel_diff = 0.0
    diff_sum = 0.0
    total_comparisons = 0

    # 比较所有成对结果
    for i in range(len(all_posteriors)):
        for j in range(i + 1, len(all_posteriors)):
            posteriors_i = all_posteriors[i]
            posteriors_j = all_posteriors[j]

            # 比较每个节点的每个状态
            all_nodes = set(posteriors_i.keys()) | set(posteriors_j.keys())
            for node_id in all_nodes:
                if node_id not in posteriors_i or node_id not in posteriors_j:
                    continue

                states_i = posteriors_i[node_id]
                states_j = posteriors_j[node_id]
                all_states = set(states_i.keys()) | set(states_j.keys())

                for state in all_states:
                    if state not in states_i or state not in states_j:
                        continue

                    val_i = states_i[state]
                    val_j = states_j[state]

                    abs_diff = abs(val_i - val_j)
                    max_abs_diff = max(max_abs_diff, abs_diff)
                    diff_sum += abs_diff
                    total_comparisons += 1

                    # 计算相对差异
                    avg_val = (val_i + val_j) / 2
                    if avg_val > 1e-10:
                        rel_diff = abs_diff / avg_val
                        max_rel_diff = max(max_rel_diff, rel_diff)

    mean_abs_diff = diff_sum / total_comparisons if total_comparisons > 0 else 0.0
    identical_results = (max_abs_diff < 1e-10)

    return ReproducibilityReport(
        run_count=n_runs,
        identical_results=identical_results,
        max_abs_diff=max_abs_diff,
        mean_abs_diff=mean_abs_diff,
        max_rel_diff=max_rel_diff,
        results=results,
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    )


def verify_inference_reproducibility(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: Optional[List[str]] = None,
    n_runs: int = 5,
    tolerance: float = 1e-6,
    algorithm: AlgorithmType = AlgorithmType.VARIABLE_ELIMINATION,
    output_path: Optional[str] = None,
    random_seed: Optional[int] = None
) -> Tuple[bool, ReproducibilityReport]:
    """
    便捷函数：验证推断可复现性

    Args:
        dag: 因果DAG模型
        cpds: CPD字典
        evidence: 证据节点及其观测值
        query_nodes: 查询节点列表
        n_runs: 运行次数
        tolerance: 容差阈值
        algorithm: 推断算法
        output_path: 输出报告路径（可选）
        random_seed: 随机种子

    Returns:
        (是否可复现, 报告)
    """
    report = run_reproducibility_check(
        dag=dag,
        cpds=cpds,
        evidence=evidence,
        query_nodes=query_nodes,
        n_runs=n_runs,
        algorithm=algorithm,
        random_seed=random_seed
    )

    is_reproducible = report.is_reproducible(tolerance)

    # 如果指定输出路径，保存报告
    if output_path:
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        if output_file.suffix == '.json':
            with open(output_file, 'w', encoding='utf-8') as f:
                json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)
        elif output_file.suffix == '.html':
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(report.to_html())
        else:
            # 默认保存JSON
            json_path = output_file.with_suffix('.json')
            with open(json_path, 'w', encoding='utf-8') as f:
                json.dump(report.to_dict(), f, ensure_ascii=False, indent=2)

    return is_reproducible, report