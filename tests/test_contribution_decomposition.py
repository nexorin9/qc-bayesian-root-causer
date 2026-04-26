#!/usr/bin/env python3
"""
贡献度分解模块单元测试
测试多根因同时异常时的贡献度分解功能
"""

import pytest
import tempfile
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType
from inference_engine import InferenceResult
from visualizer import (
    ContributionDecomposer,
    render_contribution_stacked_bar,
    DAGVisualizer
)


class TestContributionDecomposer:
    """测试贡献度分解器"""

    def _create_test_dag(self) -> QCIndicatorDAG:
        """创建测试用DAG"""
        dag = QCIndicatorDAG()

        # 添加根因节点
        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE,
                     description='手卫生依从性', states=['HIGH', 'NORMAL', 'LOW'])
        dag.add_node('catheter_usage', NodeType.ROOT_CAUSE,
                     description='导管使用率', states=['HIGH', 'NORMAL', 'LOW'])
        dag.add_node('antibiotic_use', NodeType.ROOT_CAUSE,
                     description='抗菌药物使用', states=['HIGH', 'NORMAL', 'LOW'])

        # 添加中间变量
        dag.add_node('cross_infection', NodeType.INTERMEDIATE,
                     description='交叉感染率', states=['HIGH', 'NORMAL', 'LOW'])
        dag.add_node('catheter_infection', NodeType.INTERMEDIATE,
                     description='导管相关感染', states=['HIGH', 'NORMAL', 'LOW'])

        # 添加观测指标
        dag.add_node('infection_rate', NodeType.OBSERVABLE,
                     description='院感发生率', states=['HIGH', 'NORMAL', 'LOW'])

        # 添加边（带权重）
        dag.add_edge('hand_hygiene', 'cross_infection', weight=0.85)
        dag.add_edge('catheter_usage', 'catheter_infection', weight=0.75)
        dag.add_edge('antibiotic_use', 'cross_infection', weight=0.60)
        dag.add_edge('cross_infection', 'infection_rate', weight=0.90)
        dag.add_edge('catheter_infection', 'infection_rate', weight=0.80)

        return dag

    def _create_mock_inference_result(self) -> InferenceResult:
        """创建模拟推断结果"""
        root_cause_posteriors = {
            'hand_hygiene': {'HIGH': 0.2, 'NORMAL': 0.3, 'LOW': 0.5},
            'catheter_usage': {'HIGH': 0.6, 'NORMAL': 0.3, 'LOW': 0.1},
            'antibiotic_use': {'HIGH': 0.4, 'NORMAL': 0.4, 'LOW': 0.2}
        }
        return InferenceResult(
            root_cause_posteriors=root_cause_posteriors,
            observed_evidence={'infection_rate': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=['hand_hygiene', 'catheter_usage', 'antibiotic_use']
        )

    def test_initialization(self):
        """测试初始化"""
        dag = self._create_test_dag()
        inference_result = self._create_mock_inference_result()
        decomposer = ContributionDecomposer(dag, inference_result)

        assert decomposer.dag is dag
        assert decomposer.inference_result is inference_result

    def test_compute_contributions(self):
        """测试贡献度计算"""
        dag = self._create_test_dag()
        inference_result = self._create_mock_inference_result()
        decomposer = ContributionDecomposer(dag, inference_result)

        contributions = decomposer.compute_contributions()

        # 验证返回值
        assert isinstance(contributions, dict)
        assert len(contributions) == 3
        assert 'hand_hygiene' in contributions
        assert 'catheter_usage' in contributions
        assert 'antibiotic_use' in contributions

        # 验证归一化（总和约为1）
        total = sum(contributions.values())
        assert 0.99 <= total <= 1.01, f"贡献度未归一化: total={total}"

        # 验证所有值在[0,1]范围内
        for v in contributions.values():
            assert 0 <= v <= 1

    def test_get_top_contributors(self):
        """测试获取贡献最大的根因"""
        dag = self._create_test_dag()
        inference_result = self._create_mock_inference_result()
        decomposer = ContributionDecomposer(dag, inference_result)

        top = decomposer.get_top_contributors(top_n=2)

        assert isinstance(top, list)
        assert len(top) <= 2
        # 验证已排序
        if len(top) == 2:
            assert top[0][1] >= top[1][1]

    def test_empty_dag(self):
        """测试空DAG"""
        dag = QCIndicatorDAG()
        inference_result = InferenceResult(
            root_cause_posteriors={},
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=[]
        )
        decomposer = ContributionDecomposer(dag, inference_result)

        contributions = decomposer.compute_contributions()
        assert contributions == {}


class TestRenderContributionStackedBar:
    """测试贡献度堆叠柱状图渲染"""

    def test_render_empty(self):
        """测试空数据渲染"""
        svg_str = render_contribution_stacked_bar({})
        assert svg_str == ""

    def test_render_with_data(self):
        """测试有数据渲染"""
        contributions = {
            'hand_hygiene': 0.4,
            'catheter_usage': 0.35,
            'antibiotic_use': 0.25
        }
        svg_str = render_contribution_stacked_bar(contributions)

        assert isinstance(svg_str, str)
        assert '<svg' in svg_str
        assert '</svg>' in svg_str

    def test_render_with_title(self):
        """测试带标题渲染"""
        contributions = {'root1': 0.6, 'root2': 0.4}
        svg_str = render_contribution_stacked_bar(contributions, title="测试标题")

        assert "测试标题" in svg_str


class TestVisualizerWithContribution:
    """测试可视化器集成贡献度分解"""

    def _create_test_dag(self) -> QCIndicatorDAG:
        """创建测试用DAG"""
        dag = QCIndicatorDAG()

        dag.add_node('root1', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('root2', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('intermediate', NodeType.INTERMEDIATE, states=['HIGH', 'LOW'])
        dag.add_node('observable', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])

        dag.add_edge('root1', 'intermediate', weight=0.8)
        dag.add_edge('root2', 'intermediate', weight=0.6)
        dag.add_edge('intermediate', 'observable', weight=0.9)

        return dag

    def _create_mock_inference_result(self) -> InferenceResult:
        """创建模拟推断结果"""
        return InferenceResult(
            root_cause_posteriors={
                'root1': {'HIGH': 0.7, 'LOW': 0.3},
                'root2': {'HIGH': 0.5, 'LOW': 0.5}
            },
            observed_evidence={'observable': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=['root1', 'root2']
        )

    def test_generate_html_with_contribution(self):
        """测试带贡献度的HTML生成"""
        dag = self._create_test_dag()
        inference_result = self._create_mock_inference_result()
        visualizer = DAGVisualizer(dag)

        posterior_probs = {
            'root1': 0.7,
            'root2': 0.5
        }
        node_states = {
            'root1': 'HIGH',
            'root2': 'HIGH'
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                        delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            visualizer.generate_html(
                output_path,
                posterior_probs,
                node_states,
                inference_result=inference_result
            )

            assert os.path.exists(output_path)
            with open(output_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 验证HTML内容
            assert '<html' in content
            # 验证根因排名部分
            assert 'root1' in content
            assert 'root2' in content
            # 验证贡献度分解部分（通过SVG中的文本或贡献表中的根因）
            assert 'contribution-chart' in content or 'Contribution' in content

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_generate_html_without_contribution(self):
        """测试不带贡献度的HTML生成（向后兼容）"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        posterior_probs = {'root1': 0.7, 'root2': 0.5}
        node_states = {'root1': 'HIGH', 'root2': 'HIGH'}

        with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                        delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            # 不传入inference_result
            visualizer.generate_html(output_path, posterior_probs, node_states)

            assert os.path.exists(output_path)
            with open(output_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 验证基本HTML内容存在
            assert '<html' in content
            assert '根因概率排名' in content

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)