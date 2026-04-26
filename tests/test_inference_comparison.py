#!/usr/bin/env python3
"""
多推断算法对比单元测试
"""

import pytest
import numpy as np
from pathlib import Path
from enum import Enum
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType
from cpd_builder import DiscreteCPD
from inference_engine import HAS_PGMPY
from inference_comparison import (
    ComparisonAlgorithm,
    AlgorithmPerformance,
    ConsistencyMetrics,
    InferenceComparisonResult,
    compare_inference_algorithms,
    generate_comparison_html,
    run_mcmc_inference
)


class TestAlgorithmPerformance:
    """测试算法性能数据类"""

    def test_algorithm_performance_creation(self):
        """测试创建算法性能数据"""
        posteriors = {
            'node1': {'HIGH': 0.5, 'LOW': 0.5}
        }
        perf = AlgorithmPerformance(
            algorithm='variable_elimination',
            execution_time_ms=10.5,
            posterior_means=posteriors
        )

        assert perf.algorithm == 'variable_elimination'
        assert perf.execution_time_ms == 10.5
        assert perf.posterior_means == posteriors
        assert perf.success is True
        assert perf.error_message is None

    def test_algorithm_performance_with_error(self):
        """测试失败算法性能数据"""
        perf = AlgorithmPerformance(
            algorithm='mcmc',
            execution_time_ms=0,
            posterior_means={},
            success=False,
            error_message="MCMC sampling failed"
        )

        assert perf.success is False
        assert perf.error_message == "MCMC sampling failed"


class TestConsistencyMetrics:
    """测试一致性指标类"""

    def test_consistency_metrics_creation(self):
        """测试创建一致性指标"""
        metrics = ConsistencyMetrics(
            max_prob_diff=0.1,
            mean_prob_diff=0.05,
            rmse=0.06,
            chebyshev_distance=0.1
        )

        assert metrics.max_prob_diff == 0.1
        assert metrics.mean_prob_diff == 0.05
        assert metrics.rmse == 0.06

    def test_consistency_metrics_comparison(self):
        """测试一致性指标比较"""
        metrics1 = ConsistencyMetrics(0.1, 0.05, 0.06, 0.1)
        metrics2 = ConsistencyMetrics(0.2, 0.1, 0.12, 0.2)

        # metrics1 比 metrics2 更一致（RMSE更小）
        assert metrics1.rmse < metrics2.rmse


class TestInferenceComparisonResult:
    """测试推断对比结果类"""

    def _create_sample_results(self) -> InferenceComparisonResult:
        """创建示例对比结果"""
        results = [
            AlgorithmPerformance(
                algorithm='variable_elimination',
                execution_time_ms=15.0,
                posterior_means={
                    'root1': {'HIGH': 0.6, 'LOW': 0.4},
                    'root2': {'HIGH': 0.3, 'LOW': 0.7}
                },
                success=True
            ),
            AlgorithmPerformance(
                algorithm='belief_propagation',
                execution_time_ms=12.0,
                posterior_means={
                    'root1': {'HIGH': 0.58, 'LOW': 0.42},
                    'root2': {'HIGH': 0.32, 'LOW': 0.68}
                },
                success=True
            ),
            AlgorithmPerformance(
                algorithm='mcmc',
                execution_time_ms=500.0,
                posterior_means={
                    'root1': {'HIGH': 0.55, 'LOW': 0.45},
                    'root2': {'HIGH': 0.28, 'LOW': 0.72}
                },
                success=True
            )
        ]

        return InferenceComparisonResult(results, reference_algorithm='variable_elimination')

    def test_get_fastest_algorithm(self):
        """测试获取最快算法"""
        result = self._create_sample_results()
        assert result.get_fastest_algorithm() == 'belief_propagation'

    def test_get_most_consistent_algorithm(self):
        """测试获取最一致算法"""
        result = self._create_sample_results()
        # belief_propagation 结果最接近 variable_elimination
        assert result.get_most_consistent_algorithm() == 'belief_propagation'

    def test_consistency_metrics_computed(self):
        """测试一致性指标计算"""
        result = self._create_sample_results()

        # 检查一致性指标是否被计算
        assert 'belief_propagation' in result.consistency_metrics
        assert 'mcmc' in result.consistency_metrics

        # 检查RMSE值是否合理
        bp_rmse = result.consistency_metrics['belief_propagation'].rmse
        mcmc_rmse = result.consistency_metrics['mcmc'].rmse

        # belief_propagation 应该比 mcmc 更一致（RMSE更小）
        assert bp_rmse < mcmc_rmse

    def test_to_dict_export(self):
        """测试导出为字典"""
        result = self._create_sample_results()
        d = result.to_dict()

        assert 'algorithm_results' in d
        assert 'reference_algorithm' in d
        assert 'consistency_metrics' in d
        assert 'fastest_algorithm' in d
        assert 'most_consistent_algorithm' in d

        assert d['fastest_algorithm'] == 'belief_propagation'


class TestCompareInferenceAlgorithms:
    """测试多算法对比函数"""

    def _create_test_dag_and_cpds(self):
        """创建测试用DAG和CPD"""
        dag = QCIndicatorDAG()

        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('cross_infection', NodeType.INTERMEDIATE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('infection_rate', NodeType.OBSERVABLE, states=['HIGH', 'MEDIUM', 'LOW'])

        dag.add_edge('hand_hygiene', 'cross_infection')
        dag.add_edge('cross_infection', 'infection_rate')

        hand_hygiene_cpd = DiscreteCPD(
            node_id='hand_hygiene',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.3, 0.4, 0.3]).reshape(3, 1)
        )

        cross_infection_cpd = DiscreteCPD(
            node_id='cross_infection',
            node_type=NodeType.INTERMEDIATE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={'hand_hygiene': ['HIGH', 'MEDIUM', 'LOW']},
            cpd_values=np.array([
                [0.1, 0.3, 0.6],
                [0.2, 0.5, 0.3],
                [0.7, 0.2, 0.1]
            ]).T
        )

        infection_rate_cpd = DiscreteCPD(
            node_id='infection_rate',
            node_type=NodeType.OBSERVABLE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={'cross_infection': ['HIGH', 'MEDIUM', 'LOW']},
            cpd_values=np.array([
                [0.7, 0.2, 0.1],
                [0.3, 0.5, 0.2],
                [0.1, 0.3, 0.6]
            ]).T
        )

        cpds = {
            'hand_hygiene': hand_hygiene_cpd,
            'cross_infection': cross_infection_cpd,
            'infection_rate': infection_rate_cpd
        }

        return dag, cpds

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_compare_algorithms(self):
        """测试多算法对比"""
        dag, cpds = self._create_test_dag_and_cpds()

        result = compare_inference_algorithms(
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            n_mcmc_samples=1000,
            n_mcmc_burn_in=100,
            random_seed=42
        )

        # 检查所有算法都运行
        assert len(result.algorithm_results) == 3

        # 检查参考算法是 variable_elimination
        assert result.reference_algorithm == 'variable_elimination'

        # 检查一致性指标被计算（至少BP相对于VE应该有结果，MCMC可能失败）
        assert len(result.consistency_metrics) >= 1  # 至少BP相对于VE

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_compare_algorithms_timing(self):
        """测试算法执行时间记录"""
        dag, cpds = self._create_test_dag_and_cpds()

        result = compare_inference_algorithms(
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            random_seed=42
        )

        for algo_result in result.algorithm_results:
            assert algo_result.execution_time_ms >= 0
            if algo_result.success:
                assert len(algo_result.posterior_means) > 0

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_fastest_algorithm(self):
        """测试最快算法判断"""
        dag, cpds = self._create_test_dag_and_cpds()

        result = compare_inference_algorithms(
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            random_seed=42
        )

        fastest = result.get_fastest_algorithm()
        # MCMC通常最慢，所以最快应该是VE或BP
        assert fastest in ['variable_elimination', 'belief_propagation']


class TestGenerateComparisonHtml:
    """测试HTML报告生成"""

    def _create_sample_comparison_result(self) -> InferenceComparisonResult:
        """创建示例对比结果"""
        results = [
            AlgorithmPerformance(
                algorithm='variable_elimination',
                execution_time_ms=15.0,
                posterior_means={
                    'root1': {'HIGH': 0.6, 'LOW': 0.4},
                },
                success=True
            ),
            AlgorithmPerformance(
                algorithm='belief_propagation',
                execution_time_ms=12.0,
                posterior_means={
                    'root1': {'HIGH': 0.58, 'LOW': 0.42},
                },
                success=True
            ),
        ]

        return InferenceComparisonResult(results, reference_algorithm='variable_elimination')

    def test_generate_html(self, tmp_path):
        """测试HTML报告生成"""
        result = self._create_sample_comparison_result()
        output_path = tmp_path / "comparison_report.html"

        generate_comparison_html(
            comparison_result=result,
            evidence={'observable': 'HIGH'},
            output_path=str(output_path)
        )

        # 检查文件是否生成
        assert output_path.exists()

        # 检查HTML内容
        content = output_path.read_text(encoding='utf-8')
        assert '<html' in content.lower()
        assert '贝叶斯推断算法对比报告' in content
        assert 'variable_elimination' in content
        assert 'belief_propagation' in content


class TestComparisonAlgorithmEnum:
    """测试算法类型枚举"""

    def test_algorithm_enum_values(self):
        """测试算法类型枚举值"""
        assert ComparisonAlgorithm.VARIABLE_ELIMINATION.value == 'variable_elimination'
        assert ComparisonAlgorithm.BELIEF_PROPAGATION.value == 'belief_propagation'
        assert ComparisonAlgorithm.MCMC.value == 'mcmc'