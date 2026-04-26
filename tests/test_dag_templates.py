#!/usr/bin/env python3
"""
DAG模板模块单元测试
测试预置DAG模板的加载和验证
"""

import sys
import os
from pathlib import Path

# 添加src目录到路径
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

# 确保从src目录导入本地模块
from src.dag_templates import (
    list_templates,
    get_template,
    get_template_info,
    _TEMPLATES
)


def test_list_templates():
    """测试模板列表功能"""
    templates = list_templates()

    # 验证至少有5个模板
    assert len(templates) >= 5, f"Expected at least 5 templates, got {len(templates)}"

    # 验证必要的模板存在
    required_templates = ["infection", "surgery", "transfusion", "drug_reaction"]
    for req in required_templates:
        assert req in templates, f"Required template '{req}' not found in {templates}"

    print(f"✓ 模板列表测试通过: {templates}")


def test_get_template_infection():
    """测试院感模板加载"""
    dag = get_template("infection")

    # 验证节点数量
    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"

    # 验证根因节点
    root_nodes = dag.get_root_cause_nodes()
    assert len(root_nodes) == 5, f"Expected 5 root cause nodes, got {len(root_nodes)}"

    # 验证中间变量
    intermediate_nodes = dag.get_intermediate_nodes()
    assert len(intermediate_nodes) == 2, f"Expected 2 intermediate nodes, got {len(intermediate_nodes)}"

    # 验证观测指标
    observable_nodes = dag.get_observable_nodes()
    assert len(observable_nodes) == 1, f"Expected 1 observable node, got {len(observable_nodes)}"

    # 验证边数量
    assert len(dag.graph.edges()) == 7, f"Expected 7 edges, got {len(dag.graph.edges())}"

    # 验证关键节点存在
    assert "infection_rate" in dag.graph.nodes(), "infection_rate node not found"
    assert "hand_hygiene_compliance" in dag.graph.nodes(), "hand_hygiene_compliance node not found"

    print("✓ 院感模板测试通过")


def test_get_template_surgery():
    """测试手术并发症模板加载"""
    dag = get_template("surgery")

    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"
    assert len(dag.graph.edges()) == 7, f"Expected 7 edges, got {len(dag.graph.edges())}"

    root_nodes = dag.get_root_cause_nodes()
    assert "surgeon_experience" in root_nodes, "surgeon_experience not in root nodes"
    assert "complication_rate" in dag.get_observable_nodes(), "complication_rate not observable"

    print("✓ 手术并发症模板测试通过")


def test_get_template_transfusion():
    """测试输血反应模板加载"""
    dag = get_template("transfusion")

    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"
    assert len(dag.graph.edges()) == 8, f"Expected 8 edges, got {len(dag.graph.edges())}"

    root_nodes = dag.get_root_cause_nodes()
    assert "blood_type_match_accuracy" in root_nodes, "blood_type_match_accuracy not in root nodes"

    print("✓ 输血反应模板测试通过")


def test_get_template_drug_reaction():
    """测试药品不良反应模板加载"""
    dag = get_template("drug_reaction")

    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"
    assert len(dag.graph.edges()) == 7, f"Expected 7 edges, got {len(dag.graph.edges())}"

    observable = dag.get_observable_nodes()
    assert "adr_incidence_rate" in observable, "adr_incidence_rate not observable"

    print("✓ 药品不良反应模板测试通过")


def test_get_template_medical_device():
    """测试医疗器械模板加载"""
    dag = get_template("medical_device")

    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"
    assert len(dag.graph.edges()) == 8, f"Expected 8 edges, got {len(dag.graph.edges())}"

    print("✓ 医疗器械模板测试通过")


def test_get_template_medical_record():
    """测试病历质量模板加载"""
    dag = get_template("medical_record")

    assert len(dag.graph.nodes()) == 8, f"Expected 8 nodes, got {len(dag.graph.nodes())}"
    assert len(dag.graph.edges()) == 7, f"Expected 7 edges, got {len(dag.graph.edges())}"

    print("✓ 病历质量模板测试通过")


def test_invalid_template():
    """测试无效模板名称"""
    try:
        get_template("nonexistent_template")
        assert False, "Expected ValueError for invalid template"
    except ValueError as e:
        assert "未知模板" in str(e), f"Unexpected error message: {e}"
        assert "nonexistent_template" in str(e), f"Template name not in error: {e}"

    print("✓ 无效模板测试通过")


def test_template_info():
    """测试模板信息获取"""
    info = get_template_info("infection")

    assert "name" in info, "name not in template info"
    assert "description" in info, "description not in template info"
    assert "root_causes" in info, "root_causes not in template info"
    assert "total_nodes" in info, "total_nodes not in template info"
    assert "total_edges" in info, "total_edges not in template info"

    assert len(info["root_causes"]) == 5, f"Expected 5 root causes, got {len(info['root_causes'])}"
    assert info["total_nodes"] == 8, f"Expected 8 total nodes, got {info['total_nodes']}"

    print("✓ 模板信息测试通过")


def test_template_dag_validation():
    """测试模板DAG验证（无环路）"""
    import networkx as nx

    for template_name in list_templates():
        dag = get_template(template_name)

        # 验证是有向无环图
        assert nx.is_directed_acyclic_graph(dag.graph), f"Template {template_name} contains cycles"

        # 验证所有节点都有元数据
        for node in dag.graph.nodes():
            assert node in dag.node_metadata, f"Node {node} missing metadata in {template_name}"

        # 验证所有边都有端点存在
        for from_node, to_node in dag.graph.edges():
            assert from_node in dag.graph.nodes(), f"Edge source {from_node} not a node"
            assert to_node in dag.graph.nodes(), f"Edge target {to_node} not a node"

    print("✓ 所有模板DAG验证通过（无环路、节点完整）")


def test_template_consistency():
    """测试模板内部一致性"""
    for template_name, template_def in _TEMPLATES.items():
        nodes = template_def.get("nodes", [])
        edges = template_def.get("edges", [])

        # 获取所有节点ID
        node_ids = set(n["id"] for n in nodes)

        # 验证每条边的端点都存在
        for edge in edges:
            assert edge["from"] in node_ids, f"Template {template_name}: edge source {edge['from']} not found"
            assert edge["to"] in node_ids, f"Template {template_name}: edge target {edge['to']} not found"

    print("✓ 模板内部一致性测试通过")


def run_all_tests():
    """运行所有测试"""
    print("=" * 60)
    print("DAG模板模块测试")
    print("=" * 60)
    print()

    test_list_templates()
    test_get_template_infection()
    test_get_template_surgery()
    test_get_template_transfusion()
    test_get_template_drug_reaction()
    test_get_template_medical_device()
    test_get_template_medical_record()
    test_invalid_template()
    test_template_info()
    test_template_dag_validation()
    test_template_consistency()

    print()
    print("=" * 60)
    print("所有测试通过！")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()