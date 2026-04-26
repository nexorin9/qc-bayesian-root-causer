#!/usr/bin/env python3
"""
DAG拓扑验证器测试
测试各种DAG配置的有效性验证
"""

import pytest
import tempfile
import os
from pathlib import Path

from src.dag_validator import DAGValidator, validate_dag_config, ValidationResult


class TestDAGValidator:
    """DAG验证器测试类"""

    def get_minimal_valid_config(self):
        """获取最小有效配置"""
        return {
            'name': '测试DAG',
            'nodes': [
                {'id': 'root1', 'type': 'root_cause', 'states': ['HIGH', 'NORMAL']},
                {'id': 'obs1', 'type': 'observable', 'states': ['HIGH', 'NORMAL']}
            ],
            'edges': [
                {'from': 'root1', 'to': 'obs1', 'weight': 0.8}
            ]
        }

    def test_valid_dag(self):
        """测试有效DAG配置"""
        config = self.get_minimal_valid_config()
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert result.is_valid, f"有效配置应通过验证: {result.get_summary()}"
        assert len(result.errors) == 0

    def test_empty_config(self):
        """测试空配置"""
        validator = DAGValidator(config={})
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "EMPTY_CONFIG" for e in result.errors)

    def test_no_nodes(self):
        """测试无节点配置"""
        config = {
            'nodes': [],
            'edges': []
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "NO_NODES" for e in result.errors)

    def test_missing_node_id(self):
        """测试缺少ID的节点"""
        config = {
            'nodes': [
                {'type': 'root_cause'},  # 缺少id
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': []
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "MISSING_NODE_ID" for e in result.errors)

    def test_duplicate_node_id(self):
        """测试重复节点ID"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node1', 'type': 'observable'}  # 重复ID
            ],
            'edges': []
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "DUPLICATE_NODE_ID" for e in result.errors)

    def test_invalid_node_type(self):
        """测试无效节点类型"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'invalid_type'}
            ],
            'edges': []
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "INVALID_NODE_TYPE" for e in result.errors)

    def test_missing_edge_from(self):
        """测试缺少from字段的边"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'to': 'node2'}  # 缺少from
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "MISSING_EDGE_FROM" for e in result.errors)

    def test_missing_edge_to(self):
        """测试缺少to字段的边"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1'}  # 缺少to
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "MISSING_EDGE_TO" for e in result.errors)

    def test_edge_from_not_found(self):
        """测试边的from节点不存在"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'nonexistent', 'to': 'node2'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "EDGE_FROM_NOT_FOUND" for e in result.errors)

    def test_edge_to_not_found(self):
        """测试边的to节点不存在"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'nonexistent'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "EDGE_TO_NOT_FOUND" for e in result.errors)

    def test_cycle_detection(self):
        """测试环路检测"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'intermediate'},
                {'id': 'node3', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2'},
                {'from': 'node2', 'to': 'node3'},
                {'from': 'node3', 'to': 'node1'}  # 形成环路
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "CYCLE_DETECTED" for e in result.errors)

    def test_orphan_nodes(self):
        """测试孤立节点"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'},
                {'id': 'orphan', 'type': 'intermediate'}  # 孤立节点
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        # 孤立节点是警告，不是错误
        assert result.is_valid  # 仍然有效，但有警告
        assert any(w.code == "ORPHAN_NODES" for w in result.warnings)

    def test_missing_node_type_warning(self):
        """测试缺少节点类型的警告"""
        config = {
            'nodes': [
                {'id': 'node1'},  # 缺少type
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': []
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        # 缺少type是警告
        assert any(w.code == "MISSING_NODE_TYPE" for w in result.warnings)

    def test_no_edges_warning(self):
        """测试无边的警告"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': []  # 没有边
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert any(w.code == "NO_EDGES" for w in result.warnings)

    def test_no_root_cause_nodes_warning(self):
        """测试无根因节点的警告"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'intermediate'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert any(w.code == "NO_ROOT_CAUSE_NODES" for w in result.warnings)

    def test_no_observable_nodes_warning(self):
        """测试无观测节点的警告"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'intermediate'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert any(w.code == "NO_OBSERVABLE_NODES" for w in result.warnings)

    def test_too_few_states_warning(self):
        """测试状态过少的警告"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause', 'states': ['HIGH']},  # 只有一个状态
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert any(w.code == "TOO_FEW_STATES" for w in result.warnings)

    def test_weight_out_of_range_warning(self):
        """测试权重超出范围的警告"""
        config = {
            'nodes': [
                {'id': 'node1', 'type': 'root_cause'},
                {'id': 'node2', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'node1', 'to': 'node2', 'weight': 1.5}  # 超出[0,1]范围
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert any(w.code == "WEIGHT_OUT_OF_RANGE" for w in result.warnings)


class TestDAGValidatorFile:
    """DAG文件验证测试类"""

    def test_validate_nonexistent_file(self):
        """测试验证不存在的文件"""
        validator = DAGValidator(yaml_path="/nonexistent/path.yaml")
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "YAML_PARSE_ERROR" for e in result.errors)

    def test_validate_valid_file(self, tmp_path):
        """测试验证有效文件"""
        config_content = """
name: "测试DAG"
nodes:
  - id: root1
    type: root_cause
    states: [HIGH, NORMAL]
  - id: obs1
    type: observable
    states: [HIGH, NORMAL]
edges:
  - from: root1
    to: obs1
    weight: 0.8
"""
        yaml_file = tmp_path / "test_dag.yaml"
        yaml_file.write_text(config_content, encoding='utf-8')

        validator = DAGValidator(yaml_path=str(yaml_file))
        result = validator.validate()

        assert result.is_valid, f"有效文件应通过验证: {result.get_summary()}"

    def test_validate_cycle_file(self, tmp_path):
        """测试验证有环路的文件"""
        config_content = """
name: "环路DAG"
nodes:
  - id: node1
    type: root_cause
  - id: node2
    type: observable
edges:
  - from: node1
    to: node2
  - from: node2
    to: node1
"""
        yaml_file = tmp_path / "cycle_dag.yaml"
        yaml_file.write_text(config_content, encoding='utf-8')

        validator = DAGValidator(yaml_path=str(yaml_file))
        result = validator.validate()

        assert not result.is_valid
        assert any(e.code == "CYCLE_DETECTED" for e in result.errors)


class TestValidateDagConfig:
    """便捷函数测试"""

    def test_validate_dag_config_function(self, tmp_path):
        """测试validate_dag_config便捷函数"""
        config_content = """
name: "测试DAG"
nodes:
  - id: root1
    type: root_cause
  - id: obs1
    type: observable
edges:
  - from: root1
    to: obs1
"""
        yaml_file = tmp_path / "test.yaml"
        yaml_file.write_text(config_content, encoding='utf-8')

        is_valid, msg = validate_dag_config(str(yaml_file))
        assert is_valid, f"验证应通过: {msg}"

    def test_validate_dag_config_invalid(self, tmp_path):
        """测试validate_dag_config处理无效配置"""
        config_content = """
name: "无效DAG"
nodes: []
edges: []
"""
        yaml_file = tmp_path / "invalid.yaml"
        yaml_file.write_text(config_content, encoding='utf-8')

        is_valid, msg = validate_dag_config(str(yaml_file))
        assert not is_valid


class TestValidationResult:
    """ValidationResult测试"""

    def test_get_summary_valid(self):
        """测试有效结果的摘要"""
        result = ValidationResult(is_valid=True)
        summary = result.get_summary()
        assert "✅" in summary or "通过" in summary

    def test_get_summary_with_errors(self):
        """测试有错误结果的摘要"""
        result = ValidationResult(is_valid=False)
        result.add_error("TEST_ERROR", "测试错误信息", "location", "修复建议")
        summary = result.get_summary()
        assert "❌" in summary or "失败" in summary
        assert "TEST_ERROR" in summary
        assert "测试错误信息" in summary

    def test_get_summary_with_warnings(self):
        """测试有警告结果的摘要"""
        result = ValidationResult(is_valid=True)
        result.add_warning("TEST_WARNING", "测试警告信息")
        summary = result.get_summary()
        assert "⚠️" in summary or "警告" in summary


class TestComplexDAG:
    """复杂DAG测试"""

    def test_hospital_infection_dag(self, tmp_path):
        """测试医院感染DAG配置"""
        yaml_content = """
name: "院感因果追溯DAG"
description: "医院感染指标异常根因追溯因果模型"

nodes:
  - id: hand_hygiene_compliance
    type: root_cause
    description: "手卫生依从率"
    states: [HIGH, NORMAL, LOW]
    metadata:
      unit: "%"
      typical_range: "60-100"

  - id: catheter_usage_rate
    type: root_cause
    description: "导尿管使用率"
    states: [HIGH, NORMAL, LOW]
    metadata:
      unit: "days/100 patient-days"

  - id: cross_infection_rate
    type: intermediate
    description: "交叉感染率"
    states: [HIGH, NORMAL, LOW]

  - id: infection_rate
    type: observable
    description: "院感发生率"
    states: [HIGH, NORMAL, LOW]

edges:
  - from: hand_hygiene_compliance
    to: cross_infection_rate
    weight: 0.85
  - from: catheter_usage_rate
    to: cross_infection_rate
    weight: 0.75
  - from: cross_infection_rate
    to: infection_rate
    weight: 0.90
"""
        yaml_file = tmp_path / "infection_dag.yaml"
        yaml_file.write_text(yaml_content, encoding='utf-8')

        validator = DAGValidator(yaml_path=str(yaml_file))
        result = validator.validate()

        assert result.is_valid, f"院感DAG应通过验证: {result.get_summary()}"

    def test_multi_root_causes(self):
        """测试多根因场景"""
        config = {
            'nodes': [
                {'id': 'root1', 'type': 'root_cause'},
                {'id': 'root2', 'type': 'root_cause'},
                {'id': 'inter1', 'type': 'intermediate'},
                {'id': 'obs1', 'type': 'observable'}
            ],
            'edges': [
                {'from': 'root1', 'to': 'inter1'},
                {'from': 'root2', 'to': 'inter1'},
                {'from': 'inter1', 'to': 'obs1'}
            ]
        }
        validator = DAGValidator(config=config)
        result = validator.validate()

        assert result.is_valid
        # 验证多根因是有效的因果结构
        assert len([n for n in result.info if n.code == "POTENTIAL_ROOT_NODE"]) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])