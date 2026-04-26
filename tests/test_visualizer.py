#!/usr/bin/env python3
"""
HTML可视化模块单元测试
"""

import pytest
import tempfile
import os
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType
from visualizer import DAGVisualizer, visualize_dag, VisualizerError


class TestDAGVisualizer:
    """测试DAG可视化器"""

    def _create_test_dag(self) -> QCIndicatorDAG:
        """创建测试用DAG"""
        dag = QCIndicatorDAG()

        # 添加节点
        dag.add_node('hand_hygiene', NodeType.ROOT_CAUSE,
                     description='手卫生依从性', states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('cross_infection', NodeType.INTERMEDIATE,
                     description='交叉感染率', states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('device_use', NodeType.ROOT_CAUSE,
                     description='导管使用率', states=['HIGH', 'MEDIUM', 'LOW'])
        dag.add_node('infection_rate', NodeType.OBSERVABLE,
                     description='院感发生率', states=['HIGH', 'MEDIUM', 'LOW'])

        # 添加边
        dag.add_edge('hand_hygiene', 'cross_infection', weight=1.0)
        dag.add_edge('cross_infection', 'infection_rate', weight=1.0)
        dag.add_edge('device_use', 'infection_rate', weight=0.8)

        return dag

    def test_initialization(self):
        """测试初始化"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        assert visualizer.dag is dag
        assert visualizer._pos is None

    def test_compute_layout(self):
        """测试布局计算"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        pos = visualizer._compute_layout()

        # 检查所有节点都有位置
        assert len(pos) == len(dag.graph.nodes)

        # 检查根因节点在左侧（x接近0）
        assert pos['hand_hygiene'][0] < pos['cross_infection'][0]
        assert pos['device_use'][0] < pos['infection_rate'][0]

        # 检查观测节点在右侧
        assert pos['infection_rate'][0] > 0.5

    def test_render_to_svg(self):
        """测试SVG渲染"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        svg_str = visualizer.render_to_svg()

        assert isinstance(svg_str, str)
        assert '<svg' in svg_str
        assert '</svg>' in svg_str

    def test_render_to_svg_with_posteriors(self):
        """测试带后验概率的SVG渲染"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        posterior_probs = {
            'hand_hygiene': 0.7,
            'device_use': 0.5
        }
        node_states = {
            'hand_hygiene': 'LOW',
            'device_use': 'HIGH'
        }

        svg_str = visualizer.render_to_svg(posterior_probs, node_states)

        assert isinstance(svg_str, str)
        assert '<svg' in svg_str

    def test_generate_html(self):
        """测试HTML生成"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                          delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            visualizer.generate_html(output_path)

            assert os.path.exists(output_path)
            with open(output_path, 'r', encoding='utf-8') as f:
                content = f.read()

            assert '<html' in content
            assert '</html>' in content
            assert '质控异常贝叶斯根因追溯' in content
            assert '<svg' in content

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_generate_html_with_posteriors(self):
        """测试带后验概率的HTML生成"""
        dag = self._create_test_dag()
        visualizer = DAGVisualizer(dag)

        posterior_probs = {
            'hand_hygiene': 0.75,
            'device_use': 0.45
        }
        node_states = {
            'hand_hygiene': 'LOW',
            'device_use': 'HIGH'
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                          delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            visualizer.generate_html(output_path, posterior_probs, node_states)

            assert os.path.exists(output_path)
            with open(output_path, 'r', encoding='utf-8') as f:
                content = f.read()

            # 检查排名表
            assert '根因概率排名' in content
            assert 'hand_hygiene' in content
            assert 'device_use' in content

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestVisualizeDAGFunction:
    """测试便捷函数"""

    def test_visualize_dag_function(self):
        """测试visualize_dag便捷函数"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])
        dag.add_node('obs', NodeType.OBSERVABLE, states=['HIGH', 'LOW'])
        dag.add_edge('root', 'obs')

        with tempfile.NamedTemporaryFile(mode='w', suffix='.html',
                                          delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            visualize_dag(dag, output_path)

            assert os.path.exists(output_path)
            with open(output_path, 'r', encoding='utf-8') as f:
                content = f.read()
            assert '<html' in content

        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)


class TestVisualizerEdgeCases:
    """测试边界情况"""

    def test_empty_dag(self):
        """测试空DAG"""
        dag = QCIndicatorDAG()
        visualizer = DAGVisualizer(dag)

        # 空DAG应该能渲染出空白SVG（只有画布和图例）
        svg_str = visualizer.render_to_svg()
        assert '<svg' in svg_str
        assert '</svg>' in svg_str

    def test_single_node_dag(self):
        """测试单节点DAG"""
        dag = QCIndicatorDAG()
        dag.add_node('only_node', NodeType.ROOT_CAUSE, states=['HIGH', 'LOW'])

        visualizer = DAGVisualizer(dag)
        svg_str = visualizer.render_to_svg()

        assert '<svg' in svg_str
