#!/usr/bin/env python3
"""
可复现性验证单元测试
"""

import pytest
import numpy as np
from pathlib import Path
from unittest.mock import Mock, patch, MagicMock
from typing import Dict

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from reproducibility import (
    ReproducibilityReport,
    ReproducibilityError,
    run_reproducibility_check,
    verify_inference_reproducibility
)
from dag_model import QCIndicatorDAG, NodeType
from cpd_builder import DiscreteCPD
from inference_engine import AlgorithmType


class TestReproducibilityReport:
    """测试可复现性报告类"""

    def test_report_creation(self):
        """测试报告创建"""
        results = [
            {
                'root_cause_posteriors': {
                    'node1': {'HIGH': 0.5, 'LOW': 0.5}
                }
            },
            {
                'root_cause_posteriors': {
                    'node1': {'HIGH': 0.5, 'LOW': 0.5}
                }
            }
        ]

        report = ReproducibilityReport(
            run_count=2,
            identical_results=True,
            max_abs_diff=0.0,
            mean_abs_diff=0.0,
            max_rel_diff=0.0,
            results=results,
            timestamp="2024-01-01 12:00:00"
        )

        assert report.run_count == 2
        assert report.identical_results is True
        assert report.max_abs_diff == 0.0

    def test_is_reproducible_within_tolerance(self):
        """测试容差范围内的可复现性判断"""
        report = ReproducibilityReport(
            run_count=3,
            identical_results=False,
            max_abs_diff=1e-7,
            mean_abs_diff=5e-8,
            max_rel_diff=1e-6,
            results=[],
            timestamp="2024-01-01 12:00:00"
        )

        # 1e-6容差，应该返回True
        assert report.is_reproducible(tolerance=1e-6) is True

    def test_is_reproducible_outside_tolerance(self):
        """测试超出容差范围的可复现性判断"""
        report = ReproducibilityReport(
            run_count=3,
            identical_results=False,
            max_abs_diff=1e-4,
            mean_abs_diff=5e-5,
            max_rel_diff=1e-3,
            results=[],
            timestamp="2024-01-01 12:00:00"
        )

        # 1e-6容差，应该返回False
        assert report.is_reproducible(tolerance=1e-6) is False

    def test_get_summary(self):
        """测试获取报告摘要"""
        report = ReproducibilityReport(
            run_count=5,
            identical_results=False,
            max_abs_diff=1e-7,
            mean_abs_diff=5e-8,
            max_rel_diff=1e-6,
            results=[],
            timestamp="2024-01-01 12:00:00"
        )

        summary = report.get_summary()
        assert summary['run_count'] == 5
        assert summary['identical_results'] is False
        assert summary['max_abs_diff'] == 1e-7
        assert 'is_reproducible' in summary

    def test_to_dict(self):
        """测试导出为字典"""
        report = ReproducibilityReport(
            run_count=3,
            identical_results=True,
            max_abs_diff=0.0,
            mean_abs_diff=0.0,
            max_rel_diff=0.0,
            results=[{'test': 'data'}],
            timestamp="2024-01-01 12:00:00"
        )

        d = report.to_dict()
        assert 'run_count' in d
        assert 'results' in d
        assert d['results'][0]['test'] == 'data'

    def test_to_html(self):
        """测试生成HTML报告"""
        report = ReproducibilityReport(
            run_count=3,
            identical_results=True,
            max_abs_diff=0.0,
            mean_abs_diff=0.0,
            max_rel_diff=0.0,
            results=[],
            timestamp="2024-01-01 12:00:00"
        )

        html = report.to_html()
        assert '<html>' in html
        assert '可复现性验证报告' in html
        assert '可复现' in html


class TestReproducibilityCheck:
    """测试可复现性验证函数（使用Mock）"""

    def _create_mock_inference_result(self, posteriors: Dict):
        """创建Mock推断结果"""
        mock_result = Mock()
        mock_result.root_cause_posteriors = posteriors
        mock_result.observed_evidence = {}
        mock_result.algorithm = 'variable_elimination'
        mock_result.query_nodes = list(posteriors.keys())
        mock_result.to_dict.return_value = {
            'root_cause_posteriors': posteriors,
            'observed_evidence': {},
            'algorithm': 'variable_elimination',
            'query_nodes': list(posteriors.keys()),
            'ranking': []
        }
        return mock_result

    def test_run_count_validation(self):
        """测试运行次数验证"""
        dag = QCIndicatorDAG()
        dag.add_node('test', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])

        with pytest.raises(ReproducibilityError, match="运行次数必须至少为2"):
            run_reproducibility_check(
                dag=dag,
                cpds={},
                evidence={'test': 'HIGH'},
                n_runs=1  # 太少
            )

    @patch('reproducibility.BayesianInferenceEngine')
    def test_identical_results(self, mock_engine_class):
        """测试相同输入产生相同结果（使用Mock）"""
        dag = QCIndicatorDAG()
        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('infection_rate', NodeType.OBSERVABLE, states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_edge('hand_hygiene', 'infection_rate')

        # 创建相同的Mock结果
        posteriors = {
            'hand_hygiene': {'HIGH': 0.2, 'MEDIUM': 0.5, 'LOW': 0.3}
        }
        mock_result = self._create_mock_inference_result(posteriors)

        # 配置Mock
        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        # 使用固定随机种子
        report = run_reproducibility_check(
            dag=dag,
            cpds={},
            evidence={'infection_rate': 'HIGH'},
            query_nodes=['hand_hygiene'],
            n_runs=3,
            algorithm=AlgorithmType.VARIABLE_ELIMINATION,
            random_seed=42
        )

        assert report.run_count == 3
        assert report.max_abs_diff == 0.0  # 相同结果
        assert report.identical_results is True

    @patch('reproducibility.BayesianInferenceEngine')
    def test_verify_function_returns_tuple(self, mock_engine_class):
        """测试便捷函数返回元组"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        posteriors = {'root': {'HIGH': 0.5, 'LOW': 0.5}}
        mock_result = self._create_mock_inference_result(posteriors)

        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        is_reproducible, report = verify_inference_reproducibility(
            dag=dag,
            cpds={},
            evidence={'obs': 'HIGH'},
            query_nodes=['root'],
            n_runs=3,
            algorithm=AlgorithmType.VARIABLE_ELIMINATION,
            random_seed=42
        )

        assert isinstance(is_reproducible, bool)
        assert isinstance(report, ReproducibilityReport)

    @patch('reproducibility.BayesianInferenceEngine')
    def test_similar_results_still_reproducible(self, mock_engine_class):
        """测试结果相近时仍可复现（使用Mock）"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        # 创建略有不同的结果（数值误差范围内）
        posteriors1 = {'root': {'HIGH': 0.5, 'LOW': 0.5}}
        posteriors2 = {'root': {'HIGH': 0.50000001, 'LOW': 0.49999999}}

        mock_result1 = self._create_mock_inference_result(posteriors1)
        mock_result2 = self._create_mock_inference_result(posteriors2)

        mock_engine = Mock()
        mock_engine.infer.side_effect = [mock_result1, mock_result2]
        mock_engine_class.return_value = mock_engine

        report = run_reproducibility_check(
            dag=dag,
            cpds={},
            evidence={'obs': 'HIGH'},
            n_runs=2,
            algorithm=AlgorithmType.VARIABLE_ELIMINATION,
            random_seed=None
        )

        assert report.run_count == 2
        # 最大绝对差异应该非常小
        assert report.max_abs_diff < 1e-6


class TestReproducibilityEdgeCases:
    """测试边界情况"""

    @patch('reproducibility.BayesianInferenceEngine')
    def test_single_node_query(self, mock_engine_class):
        """测试单节点查询"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('observable', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'observable')

        posteriors = {'root': {'HIGH': 0.7, 'LOW': 0.3}}
        mock_result = Mock()
        mock_result.root_cause_posteriors = posteriors
        mock_result.observed_evidence = {}
        mock_result.algorithm = 'variable_elimination'
        mock_result.query_nodes = ['root']
        mock_result.to_dict.return_value = {
            'root_cause_posteriors': posteriors,
            'observed_evidence': {},
            'algorithm': 'variable_elimination',
            'query_nodes': ['root'],
            'ranking': []
        }

        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        report = run_reproducibility_check(
            dag=dag,
            cpds={},
            evidence={'observable': 'HIGH'},
            query_nodes=['root'],
            n_runs=5,
            algorithm=AlgorithmType.VARIABLE_ELIMINATION
        )

        assert report.run_count == 5
        assert report.max_abs_diff == 0.0

    @patch('reproducibility.BayesianInferenceEngine')
    def test_multiple_runs(self, mock_engine_class):
        """测试多次运行"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        posteriors = {'root': {'HIGH': 0.5, 'LOW': 0.5}}
        mock_result = Mock()
        mock_result.root_cause_posteriors = posteriors
        mock_result.observed_evidence = {}
        mock_result.algorithm = 'belief_propagation'
        mock_result.query_nodes = ['root']
        mock_result.to_dict.return_value = {
            'root_cause_posteriors': posteriors,
            'observed_evidence': {},
            'algorithm': 'belief_propagation',
            'query_nodes': ['root'],
            'ranking': []
        }

        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        report = run_reproducibility_check(
            dag=dag,
            cpds={},
            evidence={'obs': 'HIGH'},
            n_runs=10,
            algorithm=AlgorithmType.BELIEF_PROPAGATION
        )

        assert report.run_count == 10
        assert len(report.results) == 10

    @patch('reproducibility.BayesianInferenceEngine')
    def test_verify_output_path_json(self, mock_engine_class, tmp_path):
        """测试输出JSON报告"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        posteriors = {'root': {'HIGH': 0.5, 'LOW': 0.5}}
        mock_result = Mock()
        mock_result.root_cause_posteriors = posteriors
        mock_result.observed_evidence = {}
        mock_result.algorithm = 'variable_elimination'
        mock_result.query_nodes = ['root']
        mock_result.to_dict.return_value = {
            'root_cause_posteriors': posteriors,
            'observed_evidence': {},
            'algorithm': 'variable_elimination',
            'query_nodes': ['root'],
            'ranking': []
        }

        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        output_path = tmp_path / "report.json"

        is_reproducible, report = verify_inference_reproducibility(
            dag=dag,
            cpds={},
            evidence={'obs': 'HIGH'},
            n_runs=3,
            output_path=str(output_path),
            random_seed=42
        )

        assert output_path.exists()
        assert is_reproducible is True

    @patch('reproducibility.BayesianInferenceEngine')
    def test_verify_output_path_html(self, mock_engine_class, tmp_path):
        """测试输出HTML报告"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        posteriors = {'root': {'HIGH': 0.5, 'LOW': 0.5}}
        mock_result = Mock()
        mock_result.root_cause_posteriors = posteriors
        mock_result.observed_evidence = {}
        mock_result.algorithm = 'variable_elimination'
        mock_result.query_nodes = ['root']
        mock_result.to_dict.return_value = {
            'root_cause_posteriors': posteriors,
            'observed_evidence': {},
            'algorithm': 'variable_elimination',
            'query_nodes': ['root'],
            'ranking': []
        }

        mock_engine = Mock()
        mock_engine.infer.return_value = mock_result
        mock_engine_class.return_value = mock_engine

        output_path = tmp_path / "report.html"

        is_reproducible, report = verify_inference_reproducibility(
            dag=dag,
            cpds={},
            evidence={'obs': 'HIGH'},
            n_runs=3,
            output_path=str(output_path),
            random_seed=42
        )

        assert output_path.exists()
        html_content = output_path.read_text(encoding='utf-8')
        assert '可复现性验证报告' in html_content