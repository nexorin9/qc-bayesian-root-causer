#!/usr/bin/env python3
"""
CPD构建器单元测试
测试条件概率表构建功能
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
import sys
import os

# 添加src目录到路径
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType
from cpd_builder import (
    CPDBuilder, DiscreteCPD, LinearGaussianCPD,
    CPDBuilderError
)


@pytest.fixture
def simple_dag():
    """创建一个简单的测试DAG"""
    dag = QCIndicatorDAG()

    # 添加节点
    dag.add_node("hand_hygiene", NodeType.ROOT_CAUSE, "手卫生依从性", ["HIGH", "MEDIUM", "LOW"])
    dag.add_node("equipment_sterile", NodeType.ROOT_CAUSE, "器械消毒", ["HIGH", "MEDIUM", "LOW"])
    dag.add_node("cross_infection", NodeType.INTERMEDIATE, "交叉感染率", ["HIGH", "MEDIUM", "LOW"])
    dag.add_node("infection_rate", NodeType.OBSERVABLE, "院感发生率", ["HIGH", "MEDIUM", "LOW"])

    # 添加边
    dag.add_edge("hand_hygiene", "cross_infection", weight=0.8, description="手卫生→交叉感染")
    dag.add_edge("equipment_sterile", "cross_infection", weight=0.7, description="器械消毒→交叉感染")
    dag.add_edge("cross_infection", "infection_rate", weight=0.9, description="交叉感染→院感发生率")

    return dag


@pytest.fixture
def synthetic_data():
    """生成合成测试数据"""
    np.random.seed(42)

    # 创建100条数据
    n = 100

    data = {
        "hand_hygiene": np.random.choice(["HIGH", "MEDIUM", "LOW"], n, p=[0.3, 0.4, 0.3]),
        "equipment_sterile": np.random.choice(["HIGH", "MEDIUM", "LOW"], n, p=[0.35, 0.35, 0.3]),
    }

    # 生成交叉感染率（依赖手卫生和器械消毒）
    cross_infection_probs = {
        ("HIGH", "HIGH"): [0.1, 0.3, 0.6],   # 低交叉感染
        ("HIGH", "MEDIUM"): [0.15, 0.35, 0.5],
        ("HIGH", "LOW"): [0.2, 0.3, 0.5],
        ("MEDIUM", "HIGH"): [0.15, 0.35, 0.5],
        ("MEDIUM", "MEDIUM"): [0.25, 0.4, 0.35],
        ("MEDIUM", "LOW"): [0.35, 0.35, 0.3],
        ("LOW", "HIGH"): [0.2, 0.3, 0.5],
        ("LOW", "MEDIUM"): [0.35, 0.35, 0.3],
        ("LOW", "LOW"): [0.5, 0.3, 0.2],  # 高交叉感染
    }

    data["cross_infection"] = [
        np.random.choice(["HIGH", "MEDIUM", "LOW"], p=cross_infection_probs[(h, e)])
        for h, e in zip(data["hand_hygiene"], data["equipment_sterile"])
    ]

    # 生成院感发生率（依赖交叉感染率）
    infection_probs = {
        "HIGH": [0.7, 0.25, 0.05],  # 高院感
        "MEDIUM": [0.3, 0.5, 0.2],
        "LOW": [0.1, 0.3, 0.6],  # 低院感
    }

    data["infection_rate"] = [
        np.random.choice(["HIGH", "MEDIUM", "LOW"], p=infection_probs[c])
        for c in data["cross_infection"]
    ]

    return pd.DataFrame(data)


class TestDiscreteCPD:
    """离散CPD测试"""

    def test_discrete_cpd_initialization(self):
        """测试离散CPD初始化"""
        states = ["HIGH", "MEDIUM", "LOW"]
        parent_states = {"parent1": ["HIGH", "LOW"]}

        # 3 states x 2 parent combinations = 6 values
        cpd_values = np.array([
            [0.8, 0.3],
            [0.15, 0.4],
            [0.05, 0.3]
        ])

        cpd = DiscreteCPD(
            node_id="test_node",
            node_type=NodeType.OBSERVABLE,
            states=states,
            parent_states=parent_states,
            cpd_values=cpd_values
        )

        assert cpd.node_id == "test_node"
        assert cpd.states == states
        assert cpd.parent_order == ["parent1"]

    def test_discrete_cpd_probability(self, simple_dag):
        """测试CPD概率查询"""
        states = ["HIGH", "MEDIUM", "LOW"]
        parent_states = {"hand_hygiene": ["HIGH", "MEDIUM", "LOW"]}

        # P(X=HIGH|hand_hygiene=HIGH)=0.3, P(X=MEDIUM|...)=0.4, P(X=LOW|...)=0.3
        cpd_values = np.array([
            [0.3, 0.5, 0.7],  # HIGH
            [0.4, 0.3, 0.2],  # MEDIUM
            [0.3, 0.2, 0.1]   # LOW
        ])

        cpd = DiscreteCPD(
            node_id="test",
            node_type=NodeType.INTERMEDIATE,
            states=states,
            parent_states=parent_states,
            cpd_values=cpd_values
        )

        # 测试无证据
        probs = cpd.probability()
        assert len(probs) == 3

        # 测试有证据
        probs_given = cpd.probability({"hand_hygiene": "HIGH"})
        assert abs(probs_given[0] - 0.3) < 0.01

        probs_given_low = cpd.probability({"hand_hygiene": "LOW"})
        assert abs(probs_given_low[0] - 0.7) < 0.01

    def test_discrete_cpd_conditional_prob(self):
        """测试条件概率查询"""
        states = ["HIGH", "MEDIUM", "LOW"]
        parent_states = {"p1": ["HIGH", "LOW"]}

        cpd_values = np.array([
            [0.6, 0.2],
            [0.3, 0.3],
            [0.1, 0.5]
        ])

        cpd = DiscreteCPD(
            node_id="test",
            node_type=NodeType.OBSERVABLE,
            states=states,
            parent_states=parent_states,
            cpd_values=cpd_values
        )

        # P(X=HIGH | p1=HIGH) = 0.6
        assert abs(cpd.conditional_prob("HIGH", {"p1": "HIGH"}) - 0.6) < 0.01
        # P(X=HIGH | p1=LOW) = 0.2
        assert abs(cpd.conditional_prob("HIGH", {"p1": "LOW"}) - 0.2) < 0.01

    def test_discrete_cpd_to_dict(self):
        """测试CPD导出为字典"""
        cpd_values = np.array([[0.8], [0.15], [0.05]])
        cpd = DiscreteCPD(
            node_id="root",
            node_type=NodeType.ROOT_CAUSE,
            states=["HIGH", "MEDIUM", "LOW"],
            parent_states={},
            cpd_values=cpd_values
        )

        d = cpd.to_dict()
        assert d['type'] == 'discrete'
        assert d['node_id'] == 'root'
        assert d['states'] == ["HIGH", "MEDIUM", "LOW"]


class TestLinearGaussianCPD:
    """线性高斯CPD测试"""

    def test_linear_gaussian_initialization(self):
        """测试线性高斯CPD初始化"""
        cpd = LinearGaussianCPD(
            node_id="continuous_node",
            node_type=NodeType.OBSERVABLE,
            beta_0=10.0,
            beta_coeffs={"parent1": 0.5, "parent2": -0.3},
            sigma=2.0
        )

        assert cpd.beta_0 == 10.0
        assert cpd.beta_coeffs == {"parent1": 0.5, "parent2": -0.3}
        assert cpd.sigma == 2.0

    def test_linear_gaussian_mean(self):
        """测试线性高斯均值计算"""
        cpd = LinearGaussianCPD(
            node_id="node",
            node_type=NodeType.OBSERVABLE,
            beta_0=10.0,
            beta_coeffs={"parent1": 0.5, "parent2": -0.3},
            sigma=2.0
        )

        # mean = 10 + 0.5*20 + (-0.3)*15 = 10 + 10 - 4.5 = 15.5
        mean = cpd.mean({"parent1": 20, "parent2": 15})
        assert abs(mean - 15.5) < 0.01

        # 无证据时返回截距
        mean_no_evidence = cpd.mean()
        assert mean_no_evidence == 10.0

    def test_linear_gaussian_to_dict(self):
        """测试线性高斯CPD导出"""
        cpd = LinearGaussianCPD(
            node_id="node",
            node_type=NodeType.OBSERVABLE,
            beta_0=5.0,
            beta_coeffs={"p1": 0.8},
            sigma=1.5
        )

        d = cpd.to_dict()
        assert d['type'] == 'linear_gaussian'
        assert d['beta_0'] == 5.0
        assert d['sigma'] == 1.5


class TestCPDBuilder:
    """CPD构建器测试"""

    def test_cpd_builder_initialization(self, simple_dag):
        """测试CPDBuilder初始化"""
        builder = CPDBuilder(simple_dag)

        assert builder.dag is simple_dag
        assert len(builder.cpds) == 0

    def test_build_root_node_cpd(self, simple_dag, synthetic_data):
        """测试根节点CPD构建"""
        builder = CPDBuilder(simple_dag)

        cpd = builder.build_cpd_from_data("hand_hygiene", synthetic_data)

        assert isinstance(cpd, DiscreteCPD)
        assert cpd.node_id == "hand_hygiene"
        assert len(cpd.parents) == 0  # 根节点无父节点

        # 验证概率和为1
        prob = cpd.probability()
        assert abs(sum(prob) - 1.0) < 0.01

    def test_build_intermediate_node_cpd(self, simple_dag, synthetic_data):
        """测试中间节点CPD构建"""
        builder = CPDBuilder(simple_dag)

        cpd = builder.build_cpd_from_data("cross_infection", synthetic_data)

        assert isinstance(cpd, DiscreteCPD)
        assert len(cpd.parents) == 2  # 有两个父节点
        assert "hand_hygiene" in cpd.parents
        assert "equipment_sterile" in cpd.parents

        # 验证每个条件下的概率和为1
        probs_given_high = cpd.probability({
            "hand_hygiene": "HIGH",
            "equipment_sterile": "HIGH"
        })
        assert abs(sum(probs_given_high) - 1.0) < 0.01

    def test_build_all_cpds(self, simple_dag, synthetic_data):
        """测试批量构建所有CPD"""
        builder = CPDBuilder(simple_dag)

        cpds = builder.build_all_cpds(synthetic_data)

        # 验证所有节点都有CPD
        assert len(cpds) == 4
        assert all(node_id in cpds for node_id in ["hand_hygiene", "equipment_sterile", "cross_infection", "infection_rate"])

        # 验证类型
        for cpd in cpds.values():
            assert isinstance(cpd, (DiscreteCPD, LinearGaussianCPD))

    def test_build_cpd_invalid_node(self, simple_dag, synthetic_data):
        """测试为不存在的节点构建CPD"""
        builder = CPDBuilder(simple_dag)

        with pytest.raises(CPDBuilderError):
            builder.build_cpd_from_data("nonexistent_node", synthetic_data)

    def test_set_and_get_cpd(self, simple_dag):
        """测试手动设置和获取CPD"""
        builder = CPDBuilder(simple_dag)

        # 创建一个手动CPD
        cpd_values = np.array([[0.6], [0.3], [0.1]])
        cpd = DiscreteCPD(
            node_id="hand_hygiene",
            node_type=NodeType.ROOT_CAUSE,
            states=["HIGH", "MEDIUM", "LOW"],
            parent_states={},
            cpd_values=cpd_values
        )

        builder.set_cpd("hand_hygiene", cpd)

        # 验证可以获取
        retrieved = builder.get_cpd("hand_hygiene")
        assert retrieved is cpd

    def test_export_cpds_to_dict(self, simple_dag, synthetic_data):
        """测试导出CPD为字典"""
        builder = CPDBuilder(simple_dag)
        builder.build_all_cpds(synthetic_data)

        cpd_dict = builder.export_cpds_to_dict()

        assert len(cpd_dict) == 4
        for node_id, cpd_config in cpd_dict.items():
            assert 'type' in cpd_config
            assert 'node_id' in cpd_config

    def test_cpd_builder_summary(self, simple_dag, synthetic_data):
        """测试CPD构建摘要"""
        builder = CPDBuilder(simple_dag)
        builder.build_all_cpds(synthetic_data)

        summary = builder.summary()
        assert "CPD构建摘要" in summary
        assert "hand_hygiene" in summary


class TestCPDDiscretization:
    """CPD离散化测试"""

    def test_discretize_value(self):
        """测试值离散化"""
        builder = CPDBuilder.__new__(CPDBuilder)

        bins = [0, 50, 80, 100]
        labels = ["LOW", "MEDIUM", "HIGH"]

        assert builder._discretize_value(25, bins, labels) == "LOW"
        assert builder._discretize_value(60, bins, labels) == "MEDIUM"
        assert builder._discretize_value(90, bins, labels) == "HIGH"
        assert builder._discretize_value(100, bins, labels) == "HIGH"


class TestCPDIntegration:
    """CPD集成测试"""

    def test_cpd_consistency_check(self, simple_dag, synthetic_data):
        """测试CPD一致性"""
        builder = CPDBuilder(simple_dag)
        cpds = builder.build_all_cpds(synthetic_data)

        # 检查每个CPD的概率是否有效
        for node_id, cpd in cpds.items():
            if isinstance(cpd, DiscreteCPD):
                # 获取所有可能的父节点组合
                if cpd.parents:
                    # 简化测试：只检查无证据时的概率和
                    prob = cpd.probability()
                    assert abs(sum(prob) - 1.0) < 0.01
                else:
                    prob = cpd.probability()
                    assert abs(sum(prob) - 1.0) < 0.01


if __name__ == "__main__":
    pytest.main([__file__, "-v"])