#!/usr/bin/env python3
"""
DAG建模模块单元测试
"""

import pytest
import tempfile
import yaml
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import (
    QCIndicatorDAG,
    NodeType,
    DAGValidationError,
    DAGLoadError
)


class TestQCIndicatorDAG:
    """测试QCIndicatorDAG类"""

    def test_create_empty_dag(self):
        """测试创建空DAG"""
        dag = QCIndicatorDAG()
        assert len(dag.graph.nodes) == 0
        assert len(dag.graph.edges) == 0

    def test_add_node(self):
        """测试添加节点"""
        dag = QCIndicatorDAG()
        dag.add_node(
            node_id='hand_hygiene',
            node_type=NodeType.ROOT_CAUSE,
            description='手卫生依从性',
            states=['HIGH', 'MEDIUM', 'LOW']
        )
        assert 'hand_hygiene' in dag.graph.nodes
        assert dag.get_node_type('hand_hygiene') == NodeType.ROOT_CAUSE
        assert dag.node_metadata['hand_hygiene']['description'] == '手卫生依从性'

    def test_add_duplicate_node_raises(self):
        """测试添加重复节点会抛异常"""
        dag = QCIndicatorDAG()
        dag.add_node('node1', NodeType.ROOT_CAUSE)
        with pytest.raises(DAGValidationError, match="节点已存在"):
            dag.add_node('node1', NodeType.ROOT_CAUSE)

    def test_add_edge(self):
        """测试添加边"""
        dag = QCIndicatorDAG()
        dag.add_node('parent', NodeType.ROOT_CAUSE)
        dag.add_node('child', NodeType.OBSERVABLE)
        dag.add_edge('parent', 'child', weight=0.8)

        assert ('parent', 'child') in dag.graph.edges
        assert dag.graph['parent']['child']['weight'] == 0.8

    def test_add_edge_nonexistent_node_raises(self):
        """测试对不存在节点添加边会抛异常"""
        dag = QCIndicatorDAG()
        dag.add_node('exists', NodeType.ROOT_CAUSE)
        with pytest.raises(DAGValidationError, match="节点不存在"):
            dag.add_edge('exists', 'not_exists')

    def test_get_parents(self):
        """测试获取父节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('mid', NodeType.INTERMEDIATE)
        dag.add_node('leaf', NodeType.OBSERVABLE)
        dag.add_edge('root', 'mid')
        dag.add_edge('mid', 'leaf')

        assert dag.get_parents('mid') == ['root']
        assert dag.get_parents('leaf') == ['mid']
        assert dag.get_parents('root') == []

    def test_get_children(self):
        """测试获取子节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('mid', NodeType.INTERMEDIATE)
        dag.add_node('leaf', NodeType.OBSERVABLE)
        dag.add_edge('root', 'mid')
        dag.add_edge('mid', 'leaf')

        assert dag.get_children('root') == ['mid']
        assert dag.get_children('mid') == ['leaf']
        assert dag.get_children('leaf') == []

    def test_get_ancestors(self):
        """测试获取祖先节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('mid', NodeType.INTERMEDIATE)
        dag.add_node('leaf', NodeType.OBSERVABLE)
        dag.add_edge('root', 'mid')
        dag.add_edge('mid', 'leaf')

        ancestors = dag.get_ancestors('leaf')
        assert 'root' in ancestors
        assert 'mid' in ancestors

    def test_get_descendants(self):
        """测试获取后代节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('mid', NodeType.INTERMEDIATE)
        dag.add_node('leaf', NodeType.OBSERVABLE)
        dag.add_edge('root', 'mid')
        dag.add_edge('mid', 'leaf')

        descendants = dag.get_descendants('root')
        assert 'mid' in descendants
        assert 'leaf' in descendants

    def test_get_root_nodes(self):
        """测试获取根因节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root1', NodeType.ROOT_CAUSE)
        dag.add_node('root2', NodeType.ROOT_CAUSE)
        dag.add_node('mid', NodeType.INTERMEDIATE)
        dag.add_edge('root1', 'mid')
        dag.add_edge('root2', 'mid')

        roots = dag.get_root_nodes()
        assert len(roots) == 2
        assert set(roots) == {'root1', 'root2'}

    def test_get_leaf_nodes(self):
        """测试获取叶子节点"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('leaf1', NodeType.OBSERVABLE)
        dag.add_node('leaf2', NodeType.OBSERVABLE)
        dag.add_edge('root', 'leaf1')
        dag.add_edge('root', 'leaf2')

        leaves = dag.get_leaf_nodes()
        assert len(leaves) == 2
        assert set(leaves) == {'leaf1', 'leaf2'}

    def test_get_node_info(self):
        """测试获取节点完整信息"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, description='根因')
        dag.add_node('leaf', NodeType.OBSERVABLE, description='观测')
        dag.add_edge('root', 'leaf')

        info = dag.get_node_info('root')
        assert info['id'] == 'root'
        assert info['type'] == 'root_cause'
        assert info['parents'] == []
        assert info['children'] == ['leaf']

    def test_validate_valid_dag(self):
        """测试验证有效DAG"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE)
        dag.add_node('leaf', NodeType.OBSERVABLE)
        dag.add_edge('root', 'leaf')

        is_valid, errors = dag.validate()
        assert is_valid is True
        assert len(errors) == 0

    def test_validate_cycle_detected(self):
        """测试验证能检测环路"""
        dag = QCIndicatorDAG()
        dag.add_node('a', NodeType.ROOT_CAUSE)
        dag.add_node('b', NodeType.INTERMEDIATE)
        dag.add_node('c', NodeType.OBSERVABLE)
        dag.add_edge('a', 'b')
        dag.add_edge('b', 'c')
        dag.add_edge('c', 'a')  # 创建环路

        is_valid, errors = dag.validate()
        assert is_valid is False
        assert any('环路' in e or 'cycle' in e.lower() for e in errors)

    def test_validate_empty_dag(self):
        """测试验证空DAG"""
        dag = QCIndicatorDAG()
        is_valid, errors = dag.validate()
        assert is_valid is False

    def test_get_causal_path(self):
        """测试获取因果路径"""
        dag = QCIndicatorDAG()
        dag.add_node('a', NodeType.ROOT_CAUSE)
        dag.add_node('b', NodeType.INTERMEDIATE)
        dag.add_node('c', NodeType.OBSERVABLE)
        dag.add_edge('a', 'b')
        dag.add_edge('b', 'c')

        path = dag.get_causal_path('a', 'c')
        assert path == ['a', 'b', 'c']

    def test_get_causal_path_no_path(self):
        """测试获取不存在路径"""
        dag = QCIndicatorDAG()
        dag.add_node('a', NodeType.ROOT_CAUSE)
        dag.add_node('b', NodeType.ROOT_CAUSE)
        dag.add_node('c', NodeType.OBSERVABLE)
        dag.add_edge('a', 'c')
        # b 不连接到 c

        path = dag.get_causal_path('b', 'c')
        assert path == []

    def test_to_dict(self):
        """测试导出为字典"""
        dag = QCIndicatorDAG()
        dag.add_node('root', NodeType.ROOT_CAUSE, description='根因')
        dag.add_node('leaf', NodeType.OBSERVABLE, description='观测')
        dag.add_edge('root', 'leaf', weight=0.9)

        d = dag.to_dict()
        assert len(d['nodes']) == 2
        assert len(d['edges']) == 1
        assert d['edges'][0]['weight'] == 0.9


class TestDAGFromYAML:
    """测试从YAML加载DAG"""

    def test_load_from_yaml(self, tmp_path):
        """测试从YAML文件加载DAG"""
        yaml_content = """
nodes:
  - id: hand_hygiene
    type: root_cause
    description: 手卫生依从性
    states: [HIGH, MEDIUM, LOW]
  - id: cross_infection
    type: intermediate
    description: 交叉感染率
  - id: infection_rate
    type: observable
    description: 院感发生率
edges:
  - from: hand_hygiene
    to: cross_infection
    weight: 0.8
    description: 手卫生差导致交叉感染增加
  - from: cross_infection
    to: infection_rate
    weight: 0.9
"""
        yaml_file = tmp_path / "test_dag.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        dag = QCIndicatorDAG.from_yaml(str(yaml_file))

        assert 'hand_hygiene' in dag.graph.nodes
        assert 'infection_rate' in dag.graph.nodes
        assert dag.get_node_type('hand_hygiene') == NodeType.ROOT_CAUSE
        assert dag.get_node_type('infection_rate') == NodeType.OBSERVABLE
        assert ('hand_hygiene', 'cross_infection') in dag.graph.edges

    def test_load_nonexistent_file_raises(self):
        """测试加载不存在文件抛异常"""
        with pytest.raises(DAGLoadError, match="配置文件不存在"):
            QCIndicatorDAG.from_yaml('/nonexistent/path.yaml')

    def test_load_invalid_yaml_raises(self, tmp_path):
        """测试加载无效YAML抛异常"""
        yaml_file = tmp_path / "invalid.yaml"
        yaml_file.write_text("invalid: yaml: content:", encoding='utf-8')

        with pytest.raises(DAGLoadError, match="YAML解析失败"):
            QCIndicatorDAG.from_yaml(str(yaml_file))

    def test_load_missing_node_id_raises(self, tmp_path):
        """测试加载缺少节点ID的YAML抛异常"""
        yaml_content = """
nodes:
  - type: root_cause
    description: 缺少id
edges: []
"""
        yaml_file = tmp_path / "missing_id.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        with pytest.raises(DAGLoadError, match="节点缺少ID"):
            QCIndicatorDAG.from_yaml(str(yaml_file))

    def test_load_invalid_node_type_raises(self, tmp_path):
        """测试加载无效节点类型抛异常"""
        yaml_content = """
nodes:
  - id: test
    type: invalid_type
edges: []
"""
        yaml_file = tmp_path / "invalid_type.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        with pytest.raises(DAGLoadError, match="无效的节点类型"):
            QCIndicatorDAG.from_yaml(str(yaml_file))

    def test_load_empty_nodes_raises(self, tmp_path):
        """测试加载空节点列表抛异常"""
        yaml_content = """
nodes: []
edges: []
"""
        yaml_file = tmp_path / "empty_nodes.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        with pytest.raises(DAGLoadError, match="未找到节点定义"):
            QCIndicatorDAG.from_yaml(str(yaml_file))


class TestNodeType:
    """测试节点类型枚举"""

    def test_node_type_values(self):
        """测试节点类型枚举值"""
        assert NodeType.ROOT_CAUSE.value == "root_cause"
        assert NodeType.INTERMEDIATE.value == "intermediate"
        assert NodeType.OBSERVABLE.value == "observable"

    def test_node_type_from_string(self):
        """测试从字符串创建节点类型"""
        assert NodeType("root_cause") == NodeType.ROOT_CAUSE
        assert NodeType("intermediate") == NodeType.INTERMEDIATE
        assert NodeType("observable") == NodeType.OBSERVABLE


class TestInheritanceQueries:
    """测试DAG继承查询功能"""

    def test_multi_level_inheritance(self):
        """测试多层级继承关系"""
        dag = QCIndicatorDAG()
        # 创建3层级结构
        dag.add_node('r1', NodeType.ROOT_CAUSE)
        dag.add_node('r2', NodeType.ROOT_CAUSE)
        dag.add_node('i1', NodeType.INTERMEDIATE)
        dag.add_node('i2', NodeType.INTERMEDIATE)
        dag.add_node('o1', NodeType.OBSERVABLE)
        dag.add_edge('r1', 'i1')
        dag.add_edge('r2', 'i1')
        dag.add_edge('i1', 'i2')
        dag.add_edge('i2', 'o1')

        # r1的祖先应该为空（它是根）
        assert dag.get_ancestors('r1') == set()

        # o1的祖先应包含r1, r2, i1, i2
        ancestors = dag.get_ancestors('o1')
        assert 'r1' in ancestors
        assert 'r2' in ancestors
        assert 'i1' in ancestors
        assert 'i2' in ancestors
        assert 'o1' not in ancestors

        # r1的后代应包含i1, i2, o1
        descendants = dag.get_descendants('r1')
        assert 'i1' in descendants
        assert 'i2' in descendants
        assert 'o1' in descendants
        assert 'r1' not in descendants

    def test_include_self_flag(self):
        """测试include_self参数"""
        dag = QCIndicatorDAG()
        dag.add_node('a', NodeType.ROOT_CAUSE)
        dag.add_node('b', NodeType.OBSERVABLE)
        dag.add_edge('a', 'b')

        ancestors_with_self = dag.get_ancestors('b', include_self=True)
        ancestors_without_self = dag.get_ancestors('b', include_self=False)

        assert 'b' in ancestors_with_self
        assert 'b' not in ancestors_without_self
