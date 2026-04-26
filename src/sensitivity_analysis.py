#!/usr/bin/env python3
"""
CPD敏感性分析模块
当CPD参数有微小扰动时，分析根因后验概率的变化幅度，
输出敏感性报告，识别脆弱的CPD参数
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, field
from copy import deepcopy

from src.dag_model import QCIndicatorDAG
from src.cpd_builder import DiscreteCPD
from src.inference_engine import (
    BayesianInferenceEngine,
    InferenceResult,
    AlgorithmType
)


@dataclass
class SensitivityResult:
    """
    敏感性分析结果封装
    存储单个节点的敏感性指标
    """
    node_id: str
    cpd_param_index: Tuple[int, int]
    perturbation_scale: float
    posterior_before: float
    posterior_after: float
    absolute_change: float
    relative_change: float
    is_fragile: bool = False


@dataclass
class NodeSensitivitySummary:
    """
    节点敏感性汇总
    汇总某个节点所有CPD参数扰动后的敏感性指标
    """
    node_id: str
    max_absolute_change: float
    max_relative_change: float
    avg_absolute_change: float
    fragile_param_count: int
    total_perturbations: int
    sensitivity_score: float  # 0-10, 越高越敏感
    most_fragile_param: Optional[Tuple[int, int]] = None


@dataclass
class CPDSensitivityReport:
    """
    CPD敏感性分析完整报告
    """
    dag_name: str
    base_inference_result: Dict[str, Any]
    evidence: Dict[str, str]
    node_summaries: Dict[str, NodeSensitivitySummary]
    fragile_nodes: List[str]  # 按敏感度降序排列的脆弱节点列表
    most_fragile_param: Optional[Tuple[str, Tuple[int, int], float]] = None  # (节点ID, param_idx, max_change)
    perturbation_levels: List[float] = field(default_factory=lambda: [0.01, 0.05, 0.1, 0.2])
    robustness_ranking: List[Tuple[str, float]] = field(default_factory=list)  # (节点ID, sensitivity_score)


class CPDParameterPerturbator:
    """
    CPD参数扰动器
    对CPD表中的参数添加可控扰动
    """

    @staticmethod
    def perturb_discrete_cpd(
        cpd: DiscreteCPD,
        param_idx: Tuple[int, int],
        scale: float,
        method: str = 'multiplicative'
    ) -> DiscreteCPD:
        """
        扰动离散CPD中的指定参数

        Args:
            cpd: 原始CPD
            param_idx: 参数索引 (state_idx, parent_comb_idx)
            scale: 扰动幅度（相对值）
            method: 'multiplicative'（乘性噪声）或 'additive'（加性噪声）

        Returns:
            扰动后的新CPD
        """
        new_cpd_values = cpd.cpd_values.copy()
        state_idx, parent_idx = param_idx

        original_value = new_cpd_values[state_idx, parent_idx]

        if method == 'multiplicative':
            # 乘性噪声：value * (1 + noise)
            noise = np.random.normal(0, scale)
            new_value = original_value * (1 + noise)
        else:
            # 加性噪声
            noise = np.random.normal(0, scale)
            new_value = original_value + noise

        # 限制在有效概率范围内
        new_value = np.clip(new_value, 0.001, 0.999)

        # 需要重新归一化该列（因为概率和必须为1）
        col_values = new_cpd_values[:, parent_idx].copy()
        col_values[state_idx] = new_value

        # 归一化
        col_sum = col_values.sum()
        if col_sum > 0:
            col_values = col_values / col_sum

        new_cpd_values[:, parent_idx] = col_values

        return DiscreteCPD(
            node_id=cpd.node_id,
            node_type=cpd.node_type,
            states=cpd.states.copy(),
            parent_states={k: v.copy() for k, v in cpd.parent_states.items()},
            cpd_values=new_cpd_values
        )

    @staticmethod
    def get_all_param_indices(cpd: DiscreteCPD) -> List[Tuple[int, int]]:
        """
        获取CPD所有参数的索引

        Returns:
            [(state_idx, parent_comb_idx), ...]
        """
        indices = []
        for state_idx in range(len(cpd.states)):
            for parent_idx in range(cpd.cpd_values.shape[1]):
                indices.append((state_idx, parent_idx))
        return indices

    @staticmethod
    def sample_param_indices(
        cpd: DiscreteCPD,
        n_samples: int,
        random_seed: Optional[int] = None
    ) -> List[Tuple[int, int]]:
        """
        随机采样参数索引

        Args:
            cpd: CPD对象
            n_samples: 采样数量
            random_seed: 随机种子

        Returns:
            采样的参数索引列表
        """
        if random_seed is not None:
            np.random.seed(random_seed)

        all_indices = CPDParameterPerturbator.get_all_param_indices(cpd)
        if n_samples >= len(all_indices):
            return all_indices
        indices = np.random.choice(
            len(all_indices),
            size=n_samples,
            replace=False
        )
        return [all_indices[i] for i in indices]


class CPDSensitivityAnalyzer:
    """
    CPD敏感性分析器
    分析各节点CPD参数变化对推断结果的影响
    """

    def __init__(
        self,
        dag: QCIndicatorDAG,
        cpds: Dict[str, DiscreteCPD],
        evidence: Dict[str, str],
        base_inference_result: InferenceResult,
        query_nodes: Optional[List[str]] = None
    ):
        """
        初始化敏感性分析器

        Args:
            dag: 因果DAG模型
            cpds: 原始CPD字典
            evidence: 证据节点及其观测值
            base_inference_result: 基准推断结果
            query_nodes: 待分析的根因节点列表
        """
        self.dag = dag
        self.cpds = cpds
        self.evidence = evidence
        self.base_result = base_inference_result
        self.query_nodes = query_nodes or list(base_inference_result.root_cause_posteriors.keys())
        self.reports: List[CPDSensitivityReport] = []

    def analyze_node(
        self,
        node_id: str,
        perturbation_scales: List[float] = None,
        n_samples: int = 10,
        fragility_threshold: float = 0.1,
        random_seed: Optional[int] = None
    ) -> NodeSensitivitySummary:
        """
        分析单个节点的CPD敏感性

        Args:
            node_id: 节点ID
            perturbation_scales: 扰动幅度列表
            n_samples: 每个扰动幅度下采样参数数量
            fragility_threshold: 脆弱性判定阈值（后验概率相对变化超过此值认为脆弱）
            random_seed: 随机种子

        Returns:
            节点敏感性汇总
        """
        if perturbation_scales is None:
            perturbation_scales = [0.01, 0.05, 0.1]

        if node_id not in self.cpds:
            raise ValueError(f"节点不存在于CPD中: {node_id}")

        cpd = self.cpds[node_id]
        if not isinstance(cpd, DiscreteCPD):
            raise ValueError(f"敏感性分析仅支持离散CPD，节点 {node_id} 不是离散CPD")

        results: List[SensitivityResult] = []

        for scale in perturbation_scales:
            # 采样参数索引
            sampled_indices = CPDParameterPerturbator.sample_param_indices(
                cpd, n_samples, random_seed
            )

            for param_idx in sampled_indices:
                # 扰动CPD参数
                perturbed_cpd = CPDParameterPerturbator.perturb_discrete_cpd(
                    cpd, param_idx, scale
                )

                # 重建推断引擎
                perturbed_cpds = deepcopy(self.cpds)
                perturbed_cpds[node_id] = perturbed_cpd

                try:
                    engine = BayesianInferenceEngine(self.dag, perturbed_cpds)
                    result = engine.infer(
                        evidence=self.evidence,
                        query_nodes=self.query_nodes,
                        algorithm=AlgorithmType.VARIABLE_ELIMINATION
                    )

                    # 获取该节点的后验概率变化
                    base_probs = self.base_result.root_cause_posteriors.get(node_id, {})
                    perturbed_probs = result.root_cause_posteriors.get(node_id, {})

                    # 对比每个状态
                    for state in base_probs:
                        base_p = base_probs[state]
                        pert_p = perturbed_probs.get(state, base_p)

                        abs_change = abs(pert_p - base_p)
                        rel_change = abs_change / base_p if base_p > 0 else 0

                        sensitivity_result = SensitivityResult(
                            node_id=node_id,
                            cpd_param_index=param_idx,
                            perturbation_scale=scale,
                            posterior_before=base_p,
                            posterior_after=pert_p,
                            absolute_change=abs_change,
                            relative_change=rel_change,
                            is_fragile=rel_change > fragility_threshold
                        )
                        results.append(sensitivity_result)

                except Exception as e:
                    print(f"[敏感性分析] 警告: 节点 {node_id} 参数 {param_idx} 扰动失败: {e}")
                    continue

        if not results:
            return NodeSensitivitySummary(
                node_id=node_id,
                max_absolute_change=0.0,
                max_relative_change=0.0,
                avg_absolute_change=0.0,
                fragile_param_count=0,
                total_perturbations=0,
                sensitivity_score=0.0
            )

        # 计算汇总指标
        abs_changes = [r.absolute_change for r in results]
        rel_changes = [r.relative_change for r in results]
        fragile_count = sum(1 for r in results if r.is_fragile)

        max_abs = max(abs_changes) if abs_changes else 0.0
        max_rel = max(rel_changes) if rel_changes else 0.0
        avg_abs = np.mean(abs_changes)

        # 计算敏感性分数 (0-10)
        # 基于最大相对变化和脆弱参数比例
        sensitivity_score = min(10.0, max_rel * 5 + (fragile_count / len(results)) * 5)

        # 找出最脆弱的参数
        most_fragile_param = None
        if results:
            most_fragile = max(results, key=lambda r: r.relative_change)
            most_fragile_param = most_fragile.cpd_param_index

        return NodeSensitivitySummary(
            node_id=node_id,
            max_absolute_change=max_abs,
            max_relative_change=max_rel,
            avg_absolute_change=avg_abs,
            fragile_param_count=fragile_count,
            total_perturbations=len(results),
            sensitivity_score=sensitivity_score,
            most_fragile_param=most_fragile_param
        )

    def analyze_all_nodes(
        self,
        perturbation_scales: List[float] = None,
        n_samples: int = 10,
        fragility_threshold: float = 0.1,
        random_seed: Optional[int] = 42
    ) -> CPDSensitivityReport:
        """
        分析所有根因节点的CPD敏感性

        Args:
            perturbation_scales: 扰动幅度列表
            n_samples: 每个扰动幅度下采样参数数量
            fragility_threshold: 脆弱性判定阈值
            random_seed: 随机种子

        Returns:
            敏感性分析完整报告
        """
        print(f"[敏感性分析] 开始分析 {len(self.query_nodes)} 个根因节点...")

        node_summaries: Dict[str, NodeSensitivitySummary] = {}

        for i, node_id in enumerate(self.query_nodes):
            print(f"[敏感性分析] 分析节点 {i+1}/{len(self.query_nodes)}: {node_id}")
            try:
                summary = self.analyze_node(
                    node_id,
                    perturbation_scales,
                    n_samples,
                    fragility_threshold,
                    random_seed + i if random_seed else None
                )
                node_summaries[node_id] = summary
                print(f"[敏感性分析]   敏感度分数: {summary.sensitivity_score:.2f}, "
                      f"最大相对变化: {summary.max_relative_change:.4f}, "
                      f"脆弱参数数: {summary.fragile_param_count}/{summary.total_perturbations}")
            except Exception as e:
                print(f"[敏感性分析]   警告: {node_id} 分析失败 - {e}")

        # 找出所有脆弱节点（按敏感度降序）
        fragile_nodes = sorted(
            [
                (node_id, summary.sensitivity_score)
                for node_id, summary in node_summaries.items()
                if summary.fragile_param_count > 0
            ],
            key=lambda x: x[1],
            reverse=True
        )
        fragile_node_ids = [n[0] for n in fragile_nodes]

        # 找出最脆弱的参数
        most_fragile = None
        max_change = 0.0
        for node_id, summary in node_summaries.items():
            if summary.max_absolute_change > max_change:
                max_change = summary.max_absolute_change
                most_fragile = (node_id, summary.most_fragile_param, max_change)

        # 稳健性排名（敏感度越低越稳健）
        robustness_ranking = sorted(
            [
                (node_id, summary.sensitivity_score)
                for node_id, summary in node_summaries.items()
            ],
            key=lambda x: x[1]
        )

        report = CPDSensitivityReport(
            dag_name=getattr(self.dag, 'name', 'unknown'),
            base_inference_result=self.base_result.to_dict(),
            evidence=self.evidence,
            node_summaries=node_summaries,
            fragile_nodes=fragile_node_ids,
            most_fragile_param=most_fragile,
            perturbation_levels=perturbation_scales or [0.01, 0.05, 0.1, 0.2],
            robustness_ranking=robustness_ranking
        )

        self.reports.append(report)
        return report

    def compare_perturbation_methods(
        self,
        node_id: str,
        param_idx: Tuple[int, int],
        scales: List[float] = None
    ) -> Dict[str, List[float]]:
        """
        对比乘性噪声和加性噪声两种扰动方法的效果

        Args:
            node_id: 节点ID
            param_idx: 参数索引
            scales: 扰动幅度列表

        Returns:
            {method: [posterior_changes]} 字典
        """
        if scales is None:
            scales = [0.01, 0.05, 0.1]

        cpd = self.cpds[node_id]
        base_probs = self.base_result.root_cause_posteriors.get(node_id, {})

        results = {'multiplicative': [], 'additive': []}

        for scale in scales:
            for method in ['multiplicative', 'additive']:
                perturbed_cpd = CPDParameterPerturbator.perturb_discrete_cpd(
                    cpd, param_idx, scale, method
                )

                perturbed_cpds = deepcopy(self.cpds)
                perturbed_cpds[node_id] = perturbed_cpd

                try:
                    engine = BayesianInferenceEngine(self.dag, perturbed_cpds)
                    result = engine.infer(
                        evidence=self.evidence,
                        query_nodes=self.query_nodes,
                        algorithm=AlgorithmType.VARIABLE_ELIMINATION
                    )

                    pert_probs = result.root_cause_posteriors.get(node_id, {})
                    total_change = sum(
                        abs(pert_probs.get(s, 0) - base_probs.get(s, 0))
                        for s in base_probs
                    )
                    results[method].append(total_change)

                except Exception:
                    results[method].append(0.0)

        return results


def analyze_cpd_sensitivity(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    base_inference_result: InferenceResult,
    query_nodes: Optional[List[str]] = None,
    perturbation_scales: List[float] = None,
    n_samples: int = 10,
    fragility_threshold: float = 0.1
) -> CPDSensitivityReport:
    """
    便捷函数：执行CPD敏感性分析

    Args:
        dag: 因果DAG模型
        cpds: CPD字典
        evidence: 证据
        base_inference_result: 基准推断结果
        query_nodes: 待分析节点列表
        perturbation_scales: 扰动幅度
        n_samples: 采样数量
        fragility_threshold: 脆弱性阈值

    Returns:
        敏感性分析报告
    """
    analyzer = CPDSensitivityAnalyzer(
        dag, cpds, evidence, base_inference_result, query_nodes
    )
    return analyzer.analyze_all_nodes(
        perturbation_scales, n_samples, fragility_threshold
    )


def print_sensitivity_report(report: CPDSensitivityReport) -> str:
    """
    打印敏感性分析报告为格式化字符串

    Args:
        report: 敏感性分析报告

    Returns:
        格式化的报告字符串
    """
    lines = [
        "=" * 70,
        "CPD敏感性分析报告",
        "=" * 70,
        f"DAG名称: {report.dag_name}",
        f"证据: {report.evidence}",
        f"分析节点数: {len(report.node_summaries)}",
        f"脆弱节点数: {len(report.fragile_nodes)}",
        "",
        "-" * 70,
        "节点敏感性排名（敏感度从高到低）:",
        "-" * 70,
    ]

    # 按敏感度降序排列
    sorted_nodes = sorted(
        report.node_summaries.items(),
        key=lambda x: x[1].sensitivity_score,
        reverse=True
    )

    for rank, (node_id, summary) in enumerate(sorted_nodes, 1):
        fragile_flag = " [脆弱]" if summary.fragile_param_count > 0 else ""
        lines.append(
            f"{rank}. {node_id}{fragile_flag}: "
            f"敏感度分数={summary.sensitivity_score:.2f}, "
            f"最大相对变化={summary.max_relative_change:.4f}, "
            f"最大绝对变化={summary.max_absolute_change:.4f}, "
            f"脆弱参数={summary.fragile_param_count}/{summary.total_perturbations}"
        )

    if report.most_fragile_param:
        node_id, param_idx, max_change = report.most_fragile_param
        lines.append("")
        lines.append(f"最脆弱参数: 节点={node_id}, 参数索引={param_idx}, 最大变化={max_change:.4f}")

    lines.append("")
    lines.append("-" * 70)
    lines.append("稳健性排名（敏感度从低到高，越靠前越稳健）:")
    lines.append("-" * 70)

    for rank, (node_id, score) in enumerate(report.robustness_ranking, 1):
        lines.append(f"{rank}. {node_id}: 敏感度分数={score:.2f}")

    lines.append("")
    lines.append("=" * 70)

    return "\n".join(lines)


def export_sensitivity_report_to_dict(
    report: CPDSensitivityReport
) -> Dict[str, Any]:
    """
    导出敏感性分析报告为字典格式

    Args:
        report: 敏感性分析报告

    Returns:
        字典格式的报告
    """
    return {
        'dag_name': report.dag_name,
        'evidence': report.evidence,
        'node_count': len(report.node_summaries),
        'fragile_node_count': len(report.fragile_nodes),
        'fragile_nodes': report.fragile_nodes,
        'most_fragile_param': (
            {
                'node_id': report.most_fragile_param[0],
                'param_index': report.most_fragile_param[1],
                'max_change': report.most_fragile_param[2]
            }
            if report.most_fragile_param else None
        ),
        'perturbation_levels': report.perturbation_levels,
        'node_summaries': {
            node_id: {
                'max_absolute_change': s.max_absolute_change,
                'max_relative_change': s.max_relative_change,
                'avg_absolute_change': s.avg_absolute_change,
                'fragile_param_count': s.fragile_param_count,
                'total_perturbations': s.total_perturbations,
                'sensitivity_score': s.sensitivity_score,
                'most_fragile_param': s.most_fragile_param
            }
            for node_id, s in report.node_summaries.items()
        },
        'robustness_ranking': report.robustness_ranking
    }