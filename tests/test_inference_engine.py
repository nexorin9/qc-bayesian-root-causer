#!/usr/bin/env python3
"""
贝叶斯推断引擎单元测试
"""

import pytest
import numpy as np
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType
from cpd_builder import CPDBuilder, DiscreteCPD
from inference_engine import (
    BayesianInferenceEngine,
    InferenceResult,
    InferenceError,
    InferenceEngineError,
    AlgorithmType,
    build_inference_engine,
    run_inference,
    HAS_PGMPY
)


class TestInferenceResult:
    """测试推断结果类"""

    def test_get_root_cause_ranking(self):
        """测试根因排名"""
        posteriors = {
            'hand_hygiene': {'HIGH': 0.2, 'MEDIUM': 0.5, 'LOW': 0.3},
            'cross_infection': {'HIGH': 0.6, 'MEDIUM': 0.3, 'LOW': 0.1},
            'device_use': {'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7}
        }
        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={'infection_rate': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=list(posteriors.keys())
        )

        ranking = result.get_root_cause_ranking()
        # 应该按最大概率降序排列
        # device_use 的最大概率是 0.7 (LOW)
        # cross_infection 的最大概率是 0.6 (HIGH)
        # hand_hygiene 的最大概率是 0.5 (MEDIUM)
        assert ranking[0][0] == 'device_use'  # 0.7 最高
        assert ranking[0][2] == 0.7
        assert ranking[1][0] == 'cross_infection'  # 0.6
        assert ranking[1][2] == 0.6
        assert ranking[2][0] == 'hand_hygiene'  # 0.5

    def test_get_marginal_probability(self):
        """测试获取边缘概率"""
        posteriors = {
            'hand_hygiene': {'HIGH': 0.3, 'MEDIUM': 0.4, 'LOW': 0.3}
        }
        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=['hand_hygiene']
        )

        assert result.get_marginal_probability('hand_hygiene', 'HIGH') == 0.3
        assert result.get_marginal_probability('hand_hygiene', 'MEDIUM') == 0.4

    def test_get_marginal_probability_invalid_node(self):
        """测试获取不存在节点的边缘概率"""
        result = InferenceResult(
            root_cause_posteriors={},
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=[]
        )

        with pytest.raises(InferenceError, match="节点不在推断结果中"):
            result.get_marginal_probability('nonexistent', 'HIGH')

    def test_to_dict(self):
        """测试导出为字典"""
        posteriors = {
            'node1': {'HIGH': 0.5, 'LOW': 0.5}
        }
        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={'obs1': 'HIGH'},
            algorithm='belief_propagation',
            query_nodes=['node1']
        )

        d = result.to_dict()
        assert 'root_cause_posteriors' in d
        assert 'observed_evidence' in d
        assert d['algorithm'] == 'belief_propagation'
        assert 'ranking' in d


class TestBayesianInferenceEngine:
    """测试贝叶斯推断引擎"""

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
        # P(hand_hygiene) - 根节点
        hand_hygiene_cpd = DiscreteCPD(
            node_id='hand_hygiene',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.3, 0.4, 0.3]).reshape(3, 1)
        )

        # P(cross_infection | hand_hygiene)
        # 父节点 hand_hygiene: [HIGH, MEDIUM, LOW]
        cross_infection_cpd = DiscreteCPD(
            node_id='cross_infection',
            node_type=NodeType.INTERMEDIATE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={'hand_hygiene': ['HIGH', 'MEDIUM', 'LOW']},
            cpd_values=np.array([
                # hand_hygiene=HIGH: cross感染率低
                [0.1, 0.3, 0.6],  # HIGH
                [0.2, 0.5, 0.3],  # MEDIUM
                [0.7, 0.2, 0.1]   # LOW
            ]).T  # 转置以匹配 pgmpy 格式 (states, parent_combinations)
        )

        # P(infection_rate | cross_infection)
        infection_rate_cpd = DiscreteCPD(
            node_id='infection_rate',
            node_type=NodeType.OBSERVABLE,
            states=['HIGH', 'MEDIUM', 'LOW'],
            parent_states={'cross_infection': ['HIGH', 'MEDIUM', 'LOW']},
            cpd_values=np.array([
                [0.7, 0.2, 0.1],  # cross=HIGH
                [0.3, 0.5, 0.2],  # cross=MEDIUM
                [0.1, 0.3, 0.6]   # cross=LOW
            ]).T
        )

        cpds = {
            'hand_hygiene': hand_hygiene_cpd,
            'cross_infection': cross_infection_cpd,
            'infection_rate': infection_rate_cpd
        }

        return dag, cpds

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_build_inference_engine(self):
        """测试构建推断引擎"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)

        info = engine.get_model_info()
        assert info['status'] == 'ready'
        assert 'hand_hygiene' in info['nodes']
        assert 'infection_rate' in info['nodes']
        assert info['node_count'] == 3
        assert info['edge_count'] == 2

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_infer_with_evidence(self):
        """测试带证据的推断"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)

        # 给定 infection_rate = HIGH，查询根因
        result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        assert 'hand_hygiene' in result.root_cause_posteriors
        # 如果 hand_hygiene=LOW, cross_infection 更可能 HIGH -> infection_rate 更可能 HIGH
        # 因此 hand_hygiene=LOW 的后验概率应该较高
        assert sum(result.root_cause_posteriors['hand_hygiene'].values()) == pytest.approx(1.0)

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_infer_belief_propagation(self):
        """测试置信传播算法"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)

        result = engine.infer(
            evidence={'infection_rate': 'HIGH'},
            algorithm=AlgorithmType.BELIEF_PROPAGATION
        )

        assert result.algorithm == 'belief_propagation'
        assert len(result.root_cause_posteriors) > 0

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_map_query(self):
        """测试MAP查询"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = BayesianInferenceEngine(dag, cpds)

        map_result = engine.map_query(
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene']
        )

        assert 'hand_hygiene' in map_result

    def test_build_inference_engine_no_pgmpy(self):
        """测试无pgmpy时的错误处理"""
        if HAS_PGMPY:
            pytest.skip("pgmpy is installed")

        dag, cpds = self._create_simple_dag_with_cpds()

        with pytest.raises(InferenceEngineError, match="pgmpy未安装"):
            BayesianInferenceEngine(dag, cpds)


class TestInferenceConvenienceFunctions:
    """测试便捷函数"""

    def _create_simple_dag_with_cpds(self) -> tuple:
        """创建简单的DAG和CPD用于测试"""
        dag = QCIndicatorDAG()

        dag.add_node('root1', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('root2', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('observable', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])

        dag.add_edge('root1', 'observable')
        dag.add_edge('root2', 'observable')

        root1_cpd = DiscreteCPD(
            node_id='root1',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.5, 0.5]).reshape(2, 1)
        )

        root2_cpd = DiscreteCPD(
            node_id='root2',
            node_type=NodeType.ROOT_CAUSE,
            states=['HIGH', 'LOW'],
            parent_states={},
            cpd_values=np.array([0.5, 0.5]).reshape(2, 1)
        )

        # P(observable | root1, root2)
        # Parent order: root1 varies slowest, root2 fastest
        # Values: each column is (P(HIGH|parents), P(LOW|parents)) for a parent combo
        # Column index = root1_idx * 2 + root2_idx
        observable_cpd = DiscreteCPD(
            node_id='observable',
            node_type=NodeType.OBSERVABLE,
            states=['HIGH', 'LOW'],
            parent_states={'root1': ['HIGH', 'LOW'], 'root2': ['HIGH', 'LOW']},
            cpd_values=np.array([
                # root1=HIGH, root2=HIGH: P(HIGH)=0.9, P(LOW)=0.1
                0.9, 0.1,
                # root1=HIGH, root2=LOW: P(HIGH)=0.7, P(LOW)=0.3
                0.7, 0.3,
                # root1=LOW, root2=HIGH: P(HIGH)=0.7, P(LOW)=0.3
                0.7, 0.3,
                # root1=LOW, root2=LOW: P(HIGH)=0.1, P(LOW)=0.9
                0.1, 0.9
            ]).reshape(2, 4, order='F')  # Fortran order: col0=[0.9,0.1], col1=[0.7,0.3], etc.
        )

        cpds = {
            'root1': root1_cpd,
            'root2': root2_cpd,
            'observable': observable_cpd
        }

        return dag, cpds

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_build_inference_engine_function(self):
        """测试build_inference_engine便捷函数"""
        dag, cpds = self._create_simple_dag_with_cpds()

        engine = build_inference_engine(dag, cpds)
        assert engine is not None
        assert engine.model is not None

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_run_inference_function(self):
        """测试run_inference便捷函数"""
        dag, cpds = self._create_simple_dag_with_cpds()

        result = run_inference(
            dag=dag,
            cpds=cpds,
            evidence={'observable': 'HIGH'},
            query_nodes=['root1', 'root2']
        )

        assert isinstance(result, InferenceResult)
        assert 'root1' in result.root_cause_posteriors
        assert 'root2' in result.root_cause_posteriors

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_run_inference_string_algorithm(self):
        """测试字符串算法参数"""
        dag, cpds = self._create_simple_dag_with_cpds()

        result = run_inference(
            dag=dag,
            cpds=cpds,
            evidence={'observable': 'HIGH'},
            algorithm='belief_propagation'
        )

        assert result.algorithm == 'belief_propagation'


class TestAlgorithmType:
    """测试算法类型枚举"""

    def test_algorithm_type_values(self):
        """测试算法类型枚举值"""
        assert AlgorithmType.VARIABLE_ELIMINATION.value == "variable_elimination"
        assert AlgorithmType.BELIEF_PROPAGATION.value == "belief_propagation"

    def test_algorithm_type_from_string(self):
        """测试从字符串创建算法类型"""
        assert AlgorithmType("variable_elimination") == AlgorithmType.VARIABLE_ELIMINATION
        assert AlgorithmType("belief_propagation") == AlgorithmType.BELIEF_PROPAGATION


class TestInferenceEdgeCases:
    """测试边界情况"""

    def _create_empty_cpd_dag(self) -> tuple:
        """创建只有节点没有CPD的DAG"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('leaf', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'leaf')

        # 不创建任何CPD
        return dag, {}

    @pytest.mark.skipif(not HAS_PGMPY, reason="pgmpy not installed")
    def test_inference_with_missing_cpd(self):
        """测试缺少CPD时的行为"""
        dag, cpds = self._create_empty_cpd_dag()

        with pytest.raises(InferenceEngineError, match="构建贝叶斯网络模型失败"):
            BayesianInferenceEngine(dag, cpds)

    def test_infer_without_model(self):
        """测试模型未构建时的推断"""
        engine = BayesianInferenceEngine.__new__(BayesianInferenceEngine)
        engine.model = None

        with pytest.raises(InferenceError, match="模型未构建"):
            engine.infer(evidence={'node': 'HIGH'})