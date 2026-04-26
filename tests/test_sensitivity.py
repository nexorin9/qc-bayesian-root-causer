#!/usr/bin/env python3
"""
CPD敏感性分析模块单元测试
"""

import pytest
import numpy as np
from pathlib import Path
import sys

# 添加项目根目录到路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.sensitivity_analysis import (
    CPDParameterPerturbator,
    CPDSensitivityAnalyzer,
    SensitivityResult,
    NodeSensitivitySummary,
    CPDSensitivityReport,
    analyze_cpd_sensitivity,
    print_sensitivity_report,
    export_sensitivity_report_to_dict
)
from src.dag_model import QCIndicatorDAG, NodeType
from src.cpd_builder import CPDBuilder, DiscreteCPD
from src.inference_engine import BayesianInferenceEngine, InferenceResult, AlgorithmType


@pytest.fixture
def simple_dag():
    """创建一个简单的测试DAG"""
    dag = QCIndicatorDAG()
    dag.name = "test_infection_dag"  # 手动设置name属性

    # 添加节点
    dag.add_node("hand_hygiene", NodeType.ROOT_CAUSE, states=["GOOD", "POOR"], description="手卫生依从性")
    dag.add_node("device_usage", NodeType.ROOT_CAUSE, states=["LOW", "HIGH"], description="器械使用率")
    dag.add_node("infection_rate", NodeType.OBSERVABLE, states=["LOW", "HIGH"], description="院感发生率")

    # 添加边（因果关系）
    dag.add_edge("hand_hygiene", "infection_rate")
    dag.add_edge("device_usage", "infection_rate")

    return dag


@pytest.fixture
def simple_cpds(simple_dag):
    """创建简单的测试CPD"""
    cpds = {}

    # hand_hygiene的边缘概率 P(hand_hygiene)
    hand_cpd = DiscreteCPD(
        node_id="hand_hygiene",
        node_type=NodeType.ROOT_CAUSE,
        states=["GOOD", "POOR"],
        parent_states={},
        cpd_values=np.array([[0.7], [0.3]])
    )
    cpds["hand_hygiene"] = hand_cpd

    # device_usage的边缘概率 P(device_usage)
    device_cpd = DiscreteCPD(
        node_id="device_usage",
        node_type=NodeType.ROOT_CAUSE,
        states=["LOW", "HIGH"],
        parent_states={},
        cpd_values=np.array([[0.6], [0.4]])
    )
    cpds["device_usage"] = device_cpd

    # infection_rate的CPD P(infection_rate | hand_hygiene, device_usage)
    # 4种父节点组合: (GOOD, LOW), (GOOD, HIGH), (POOR, LOW), (POOR, HIGH)
    # 两种感染率状态: LOW, HIGH
    infection_cpd = DiscreteCPD(
        node_id="infection_rate",
        node_type=NodeType.OBSERVABLE,
        states=["LOW", "HIGH"],
        parent_states={
            "hand_hygiene": ["GOOD", "POOR"],
            "device_usage": ["LOW", "HIGH"]
        },
        cpd_values=np.array([
            # LOW概率: GOOD+LOW=0.9, GOOD+HIGH=0.7, POOR+LOW=0.5, POOR+HIGH=0.2
            # HIGH概率 = 1 - LOW
            [0.9, 0.7, 0.5, 0.2],  # LOW
            [0.1, 0.3, 0.5, 0.8]   # HIGH
        ])
    )
    cpds["infection_rate"] = infection_cpd

    return cpds


@pytest.fixture
def base_inference_result():
    """创建基准推断结果"""
    posteriors = {
        "hand_hygiene": {"GOOD": 0.7, "POOR": 0.3},
        "device_usage": {"LOW": 0.6, "HIGH": 0.4}
    }
    return InferenceResult(
        root_cause_posteriors=posteriors,
        observed_evidence={"infection_rate": "HIGH"},
        algorithm="variable_elimination",
        query_nodes=["hand_hygiene", "device_usage"]
    )


class TestCPDParameterPerturbator:
    """测试CPD参数扰动器"""

    def test_get_all_param_indices(self, simple_cpds):
        """测试获取所有参数索引"""
        cpd = simple_cpds["infection_rate"]
        indices = CPDParameterPerturbator.get_all_param_indices(cpd)

        # 2个状态 * 4个父节点组合 = 8个参数
        assert len(indices) == 8

        # 检查索引范围
        for state_idx, parent_idx in indices:
            assert 0 <= state_idx < 2  # 2个状态
            assert 0 <= parent_idx < 4  # 4种父节点组合

    def test_sample_param_indices(self, simple_cpds):
        """测试随机采样参数索引"""
        cpd = simple_cpds["infection_rate"]
        indices = CPDParameterPerturbator.sample_param_indices(cpd, n_samples=3, random_seed=42)

        assert len(indices) == 3

        # 使用相同种子应得到相同结果
        indices2 = CPDParameterPerturbator.sample_param_indices(cpd, n_samples=3, random_seed=42)
        assert indices == indices2

    def test_sample_param_indices_more_than_total(self, simple_cpds):
        """测试采样数量大于总数时应返回所有索引"""
        cpd = simple_cpds["infection_rate"]
        indices = CPDParameterPerturbator.sample_param_indices(cpd, n_samples=20, random_seed=42)

        # 应该返回所有8个索引
        assert len(indices) == 8

    def test_perturb_discrete_cpd_multiplicative(self, simple_cpds):
        """测试乘性扰动"""
        cpd = simple_cpds["infection_rate"]
        param_idx = (0, 0)  # 第一个状态，第一列

        original_value = cpd.cpd_values[0, 0]

        np.random.seed(42)
        perturbed_cpd = CPDParameterPerturbator.perturb_discrete_cpd(
            cpd, param_idx, scale=0.1, method='multiplicative'
        )

        # 值应该发生变化
        assert perturbed_cpd.cpd_values[0, 0] != original_value

        # 值应该在有效范围内
        assert 0 < perturbed_cpd.cpd_values[0, 0] < 1
        assert perturbed_cpd.cpd_values[:, 0].sum() == pytest.approx(1.0, rel=1e-5)

    def test_perturb_discrete_cpd_additive(self, simple_cpds):
        """测试加性扰动"""
        cpd = simple_cpds["infection_rate"]
        param_idx = (1, 2)  # 第二种状态，第三列

        original_value = cpd.cpd_values[1, 2]

        np.random.seed(42)
        perturbed_cpd = CPDParameterPerturbator.perturb_discrete_cpd(
            cpd, param_idx, scale=0.05, method='additive'
        )

        # 值应该发生变化
        assert perturbed_cpd.cpd_values[1, 2] != original_value

        # 值应该在有效范围内
        assert 0 < perturbed_cpd.cpd_values[1, 2] < 1
        # 该列应该归一化
        assert perturbed_cpd.cpd_values[:, 2].sum() == pytest.approx(1.0, rel=1e-5)


class TestCPDSensitivityAnalyzer:
    """测试CPD敏感性分析器"""

    def test_analyzer_initialization(self, simple_dag, simple_cpds, base_inference_result):
        """测试分析器初始化"""
        evidence = {"infection_rate": "HIGH"}

        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        assert analyzer.dag == simple_dag
        assert analyzer.cpds == simple_cpds
        assert analyzer.evidence == evidence

    def test_analyze_node(self, simple_dag, simple_cpds, base_inference_result):
        """测试单个节点敏感性分析"""
        evidence = {"infection_rate": "HIGH"}

        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        summary = analyzer.analyze_node(
            "hand_hygiene",
            perturbation_scales=[0.01, 0.05],
            n_samples=5,
            fragility_threshold=0.1,
            random_seed=42
        )

        assert isinstance(summary, NodeSensitivitySummary)
        assert summary.node_id == "hand_hygiene"
        assert summary.total_perturbations > 0
        assert 0 <= summary.sensitivity_score <= 10
        assert summary.max_absolute_change >= 0
        assert summary.max_relative_change >= 0

    def test_analyze_node_invalid_node(self, simple_dag, simple_cpds, base_inference_result):
        """测试无效节点"""
        evidence = {"infection_rate": "HIGH"}

        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        with pytest.raises(ValueError, match="节点不存在于CPD中"):
            analyzer.analyze_node("nonexistent_node")

    def test_analyze_all_nodes(self, simple_dag, simple_cpds, base_inference_result):
        """测试所有节点敏感性分析"""
        evidence = {"infection_rate": "HIGH"}

        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        report = analyzer.analyze_all_nodes(
            perturbation_scales=[0.01, 0.05],
            n_samples=3,
            fragility_threshold=0.1,
            random_seed=42
        )

        assert isinstance(report, CPDSensitivityReport)
        assert len(report.node_summaries) == 2  # 2个根因节点
        assert isinstance(report.fragile_nodes, list)
        assert isinstance(report.robustness_ranking, list)

    def test_compare_perturbation_methods(self, simple_dag, simple_cpds, base_inference_result):
        """测试对比不同扰动方法"""
        evidence = {"infection_rate": "HIGH"}

        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        results = analyzer.compare_perturbation_methods(
            "infection_rate",
            param_idx=(0, 0),
            scales=[0.01, 0.05]
        )

        assert "multiplicative" in results
        assert "additive" in results
        assert len(results["multiplicative"]) == 2
        assert len(results["additive"]) == 2


class TestSensitivityResultClasses:
    """测试敏感性结果数据类"""

    def test_sensitivity_result_creation(self):
        """测试SensitivityResult创建"""
        result = SensitivityResult(
            node_id="test_node",
            cpd_param_index=(0, 0),
            perturbation_scale=0.05,
            posterior_before=0.5,
            posterior_after=0.55,
            absolute_change=0.05,
            relative_change=0.1,
            is_fragile=True
        )

        assert result.node_id == "test_node"
        assert result.cpd_param_index == (0, 0)
        assert result.absolute_change == 0.05
        assert result.relative_change == 0.1
        assert result.is_fragile is True

    def test_node_sensitivity_summary(self):
        """测试NodeSensitivitySummary"""
        summary = NodeSensitivitySummary(
            node_id="test_node",
            max_absolute_change=0.1,
            max_relative_change=0.2,
            avg_absolute_change=0.05,
            fragile_param_count=3,
            total_perturbations=10,
            sensitivity_score=7.5,
            most_fragile_param=(0, 1)
        )

        assert summary.node_id == "test_node"
        assert summary.sensitivity_score == 7.5
        assert summary.most_fragile_param == (0, 1)


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_analyze_cpd_sensitivity(self, simple_dag, simple_cpds, base_inference_result):
        """测试便捷敏感性分析函数"""
        evidence = {"infection_rate": "HIGH"}

        report = analyze_cpd_sensitivity(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result,
            perturbation_scales=[0.01],
            n_samples=3,
            fragility_threshold=0.1
        )

        assert isinstance(report, CPDSensitivityReport)
        assert len(report.node_summaries) == 2

    def test_print_sensitivity_report(self, simple_dag, simple_cpds, base_inference_result):
        """测试报告打印"""
        evidence = {"infection_rate": "HIGH"}

        report = analyze_cpd_sensitivity(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result,
            perturbation_scales=[0.01],
            n_samples=3
        )

        report_text = print_sensitivity_report(report)

        assert isinstance(report_text, str)
        assert "CPD敏感性分析报告" in report_text
        assert "hand_hygiene" in report_text
        assert "device_usage" in report_text

    def test_export_sensitivity_report_to_dict(self, simple_dag, simple_cpds, base_inference_result):
        """测试报告导出为字典"""
        evidence = {"infection_rate": "HIGH"}

        report = analyze_cpd_sensitivity(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result,
            perturbation_scales=[0.01],
            n_samples=3
        )

        report_dict = export_sensitivity_report_to_dict(report)

        assert isinstance(report_dict, dict)
        assert "node_summaries" in report_dict
        assert "robustness_ranking" in report_dict
        assert len(report_dict["node_summaries"]) == 2


class TestIntegration:
    """集成测试"""

    def test_end_to_end_sensitivity_analysis(self, simple_dag, simple_cpds, base_inference_result):
        """端到端敏感性分析测试"""
        evidence = {"infection_rate": "HIGH"}

        # 创建分析器
        analyzer = CPDSensitivityAnalyzer(
            dag=simple_dag,
            cpds=simple_cpds,
            evidence=evidence,
            base_inference_result=base_inference_result
        )

        # 分析所有节点
        report = analyzer.analyze_all_nodes(
            perturbation_scales=[0.01, 0.05, 0.1],
            n_samples=5,
            fragility_threshold=0.1,
            random_seed=123
        )

        # 验证报告
        assert len(report.node_summaries) == 2
        assert all(node_id in report.node_summaries for node_id in ["hand_hygiene", "device_usage"])

        # 验证每个节点的汇总
        for node_id, summary in report.node_summaries.items():
            assert summary.total_perturbations > 0
            assert 0 <= summary.sensitivity_score <= 10
            assert summary.max_absolute_change >= 0

        # 导出报告
        report_dict = export_sensitivity_report_to_dict(report)
        assert report_dict["node_count"] == 2

        # 打印报告（验证可读性）
        report_text = print_sensitivity_report(report)
        assert len(report_text) > 0
        assert "=" in report_text  # 分隔符


if __name__ == "__main__":
    pytest.main([__file__, "-v"])