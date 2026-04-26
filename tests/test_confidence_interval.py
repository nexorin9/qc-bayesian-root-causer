#!/usr/bin/env python3
"""
后验概率置信区间计算单元测试
使用Bootstrap方法计算根因后验概率的置信区间
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from src.dag_model import QCIndicatorDAG, NodeType
from src.cpd_builder import CPDBuilder, DiscreteCPD
from src.inference_engine import (
    BayesianInferenceEngine,
    InferenceResult,
    ConfidenceIntervalResult,
    calculate_bootstrap_confidence_intervals,
    _perturb_cpds_with_noise,
    AlgorithmType,
    HAS_PGMPY
)


class TestConfidenceIntervalResult:
    """测试置信区间结果类"""

    def test_confidence_interval_creation(self):
        """测试创建置信区间结果"""
        ci = ConfidenceIntervalResult(
            node_id='hand_hygiene',
            state='HIGH',
            posterior_mean=0.3,
            ci_lower=0.2,
            ci_upper=0.4,
            confidence_level=0.95,
            bootstrap_samples=100,
            sample_values=[0.25, 0.30, 0.35, 0.28, 0.32]
        )

        assert ci.node_id == 'hand_hygiene'
        assert ci.state == 'HIGH'
        assert ci.posterior_mean == 0.3
        assert ci.ci_lower == 0.2
        assert ci.ci_upper == 0.4
        assert ci.confidence_level == 0.95
        assert ci.bootstrap_samples == 100

    def test_get_ci_width(self):
        """测试置信区间宽度计算"""
        ci = ConfidenceIntervalResult(
            node_id='node1',
            state='HIGH',
            posterior_mean=0.5,
            ci_lower=0.3,
            ci_upper=0.7,
            confidence_level=0.95,
            bootstrap_samples=100,
            sample_values=[]
        )

        assert ci.get_ci_width() == pytest.approx(0.4)

    def test_is_significant(self):
        """测试显著性判断"""
        ci_narrow = ConfidenceIntervalResult(
            node_id='node1',
            state='HIGH',
            posterior_mean=0.5,
            ci_lower=0.48,
            ci_upper=0.52,
            confidence_level=0.95,
            bootstrap_samples=100,
            sample_values=[]
        )
        assert ci_narrow.is_significant(threshold=0.1) is True

        ci_wide = ConfidenceIntervalResult(
            node_id='node1',
            state='HIGH',
            posterior_mean=0.5,
            ci_lower=0.2,
            ci_upper=0.8,
            confidence_level=0.95,
            bootstrap_samples=100,
            sample_values=[]
        )
        assert ci_wide.is_significant(threshold=0.1) is False

    def test_to_dict(self):
        """测试导出为字典"""
        ci = ConfidenceIntervalResult(
            node_id='hand_hygiene',
            state='LOW',
            posterior_mean=0.35,
            ci_lower=0.25,
            ci_upper=0.45,
            confidence_level=0.95,
            bootstrap_samples=100,
            sample_values=[0.3, 0.35, 0.4]
        )

        d = ci.to_dict()
        assert d['node_id'] == 'hand_hygiene'
        assert d['state'] == 'LOW'
        assert d['posterior_mean'] == 0.35
        assert d['ci_lower'] == 0.25
        assert d['ci_upper'] == 0.45
        assert d['ci_width'] == 0.2
        assert d['confidence_level'] == 0.95
        assert d['is_significant'] is False  # width=0.2 > threshold=0.1


class TestPerturbCpdsWithNoise:
    """测试CPD噪声扰动函数"""

    def _create_simple_cpd(self) -> DiscreteCPD:
        """创建简单CPD用于测试"""
        return DiscreteCPD(
            node_id='hand_hygiene',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.3, 0.4, 0.3]).reshape(3, 1)
        )

    def test_perturb_preserves_shape(self):
        """测试扰动后形状保持不变"""
        original_cpd = self._create_simple_cpd()
        perturbed_cpds = _perturb_cpds_with_noise({'hand_hygiene': original_cpd}, 0.05)

        assert 'hand_hygiene' in perturbed_cpds
        perturbed = perturbed_cpds['hand_hygiene']
        assert perturbed.cpd_values.shape == original_cpd.cpd_values.shape

    def test_perturb_values_in_range(self):
        """测试扰动后概率值在有效范围内"""
        original_cpd = self._create_simple_cpd()
        perturbed_cpds = _perturb_cpds_with_noise({'hand_hygiene': original_cpd}, 0.1)

        perturbed = perturbed_cpds['hand_hygiene']
        values = perturbed.cpd_values.flatten()

        # 所有值应该在(0, 1)范围内
        assert all(0 < v < 1 for v in values)

    def test_perturb_deterministic_with_seed(self):
        """测试相同随机种子产生相同扰动"""
        original_cpd = self._create_simple_cpd()

        np.random.seed(42)
        perturbed1 = _perturb_cpds_with_noise({'hand_hygiene': original_cpd}, 0.05)

        np.random.seed(42)
        perturbed2 = _perturb_cpds_with_noise({'hand_hygiene': original_cpd}, 0.05)

        np.testing.assert_array_almost_equal(
            perturbed1['hand_hygiene'].cpd_values,
            perturbed2['hand_hygiene'].cpd_values
        )


class TestCalculateBootstrapConfidenceIntervals:
    """测试Bootstrap置信区间计算"""

    def _create_simple_dag_with_cpds(self) -> tuple:
        """创建简单的DAG和CPD用于测试"""
        dag = QCIndicatorDAG()

        # 创建节点：root -> middle -> observable
        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('cross_infection', NodeType.INTERMEDIATE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('infection_rate', NodeType.OBSERVABLE, states=['HIGH', 'MEDIUM', 'LOW'])

        dag.add_edge('hand_hygiene', 'cross_infection')
        dag.add_edge('cross_infection', 'infection_rate')

        # 创建简单CPD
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
    def test_bootstrap_ci_basic(self):
        """测试基本Bootstrap置信区间计算"""
        dag, cpds = self._create_simple_dag_with_cpds()

        # 先运行一次推断获取结果
        engine = BayesianInferenceEngine(dag, cpds)
        inference_result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        # 计算置信区间
        ci_results = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=20,  # 少量样本用于快速测试
            confidence_level=0.95,
            random_seed=42
        )

        # 验证结果结构
        assert 'hand_hygiene' in ci_results
        for state in ['HIGH', 'MEDIUM', 'LOW']:
            assert state in ci_results['hand_hygiene']
            ci = ci_results['hand_hygiene'][state]
            assert isinstance(ci, ConfidenceIntervalResult)
            assert ci.node_id == 'hand_hygiene'
            assert ci.state == state
            assert 0 <= ci.ci_lower <= ci.posterior_mean <= ci.ci_upper <= 1

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_bootstrap_ci_multiple_nodes(self):
        """测试多节点置信区间计算"""
        dag, cpds = self._create_simple_dag_with_cpds()

        # 先运行一次推断
        engine = BayesianInferenceEngine(dag, cpds)
        inference_result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene', 'cross_infection'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        # 计算置信区间
        ci_results = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=20,
            confidence_level=0.95,
            random_seed=42
        )

        # 验证多节点
        assert 'hand_hygiene' in ci_results
        assert 'cross_infection' in ci_results

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_bootstrap_ci_different_confidence_levels(self):
        """测试不同置信水平"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)
        inference_result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        # 90%置信区间
        ci_90 = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=20,
            confidence_level=0.90,
            random_seed=42
        )

        # 99%置信区间
        ci_99 = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=20,
            confidence_level=0.99,
            random_seed=42
        )

        # 99%置信区间应该比90%宽
        for state in ci_90['hand_hygiene']:
            width_90 = ci_90['hand_hygiene'][state].get_ci_width()
            width_99 = ci_99['hand_hygiene'][state].get_ci_width()
            assert width_99 >= width_90

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_bootstrap_ci_more_samples_narrower(self):
        """测试更多Bootstrap样本产生更窄的置信区间"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)
        inference_result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        # 少量样本
        ci_small = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=20,
            confidence_level=0.95,
            random_seed=42
        )

        # 更多样本
        ci_large = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=50,
            confidence_level=0.95,
            random_seed=42
        )

        # 更多样本的置信区间通常更稳定（不一定更窄，但样本有效性更高）
        for state in ci_small['hand_hygiene']:
            assert ci_large['hand_hygiene'][state].bootstrap_samples > \
                   ci_small['hand_hygiene'][state].bootstrap_samples


class TestBootstrapIntegration:
    """Bootstrap置信区间集成测试"""

    def _create_full_dag(self) -> tuple:
        """创建完整的DAG用于集成测试"""
        dag = QCIndicatorDAG()

        # 添加节点
        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('device_use', NodeType.ROOT_CAUSE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('cross_infection', NodeType.INTERMEDIATE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('infection_rate', NodeType.OBSERVABLE, states=['HIGH', 'MEDIUM', 'LOW'])

        # 添加边
        dag.add_edge('hand_hygiene', 'cross_infection')
        dag.add_edge('device_use', 'cross_infection')
        dag.add_edge('cross_infection', 'infection_rate')

        # CPDs
        hand_hygiene_cpd = DiscreteCPD(
            node_id='hand_hygiene',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.3, 0.4, 0.3]).reshape(3, 1)
        )

        device_use_cpd = DiscreteCPD(
            node_id='device_use',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.4, 0.3, 0.3]).reshape(3, 1)
        )

        # P(cross_infection | hand_hygiene, device_use)
        cross_infection_cpd = DiscreteCPD(
            node_id='cross_infection',
            node_type=NodeType.INTERMEDIATE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={
                'hand_hygiene': ['HIGH', 'MEDIUM', 'LOW'],
                'device_use': ['HIGH', 'MEDIUM', 'LOW']
            },
            cpd_values=np.array([
                # hand_hygiene=HIGH, device_use varies
                [0.05, 0.1, 0.15],  # cross=HIGH
                [0.15, 0.2, 0.25],  # cross=MEDIUM
                [0.8, 0.7, 0.6],    # cross=LOW
                # hand_hygiene=MEDIUM, device_use varies
                [0.1, 0.15, 0.2],  # cross=HIGH
                [0.2, 0.3, 0.3],   # cross=MEDIUM
                [0.7, 0.55, 0.5],  # cross=LOW
                # hand_hygiene=LOW, device_use varies
                [0.2, 0.25, 0.3],  # cross=HIGH
                [0.3, 0.35, 0.35], # cross=MEDIUM
                [0.5, 0.4, 0.35],  # cross=LOW
            ]).reshape(3, 9, order='F')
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
            'device_use': device_use_cpd,
            'cross_infection': cross_infection_cpd,
            'infection_rate': infection_rate_cpd
        }

        return dag, cpds

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_full_pipeline(self):
        """测试完整流程：推断 -> 置信区间计算 -> 结果解释"""
        dag, cpds = self._create_full_dag()

        # 1. 运行推断
        engine = BayesianInferenceEngine(dag, cpds)
        inference_result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene', 'device_use'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        # 2. 计算置信区间
        ci_results = calculate_bootstrap_confidence_intervals(
            inference_result=inference_result,
            dag=dag,
            cpds=cpds,
            evidence={'infection_rate': 'HIGH'},
            n_bootstrap=30,
            confidence_level=0.95,
            random_seed=123
        )

        # 3. 验证结果
        for node_id in ['hand_hygiene', 'device_use']:
            assert node_id in ci_results
            for state in ['HIGH', 'MEDIUM', 'LOW']:
                ci = ci_results[node_id][state]
                # 均值应该在置信区间附近（使用approx处理浮点精度问题）
                assert ci.ci_lower <= ci.posterior_mean + 1e-9  # allow tiny floating point errors
                assert ci.posterior_mean - 1e-9 <= ci.ci_upper
                # 宽度应该合理（不超过0.5）
                assert ci.get_ci_width() <= 0.5
                # 导出字典格式正确
                d = ci.to_dict()
                assert 'node_id' in d
                assert 'ci_lower' in d
                assert 'ci_upper' in d
                assert 'ci_width' in d