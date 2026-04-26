#!/usr/bin/env python3
"""
条件概率表(CPD)构建模块
基于历史数据或合成数据构建贝叶斯网络条件概率表
支持离散化CPD和线性高斯CPD
"""

import numpy as np
import pandas as pd
import networkx as nx
from typing import Dict, List, Optional, Any, Tuple, Union
from pathlib import Path
import yaml

from src.dag_model import QCIndicatorDAG, NodeType


class CPDBuilderError(Exception):
    """CPD构建异常"""
    pass


class CPD:
    """
    条件概率表基类
    """

    def __init__(self, node_id: str, node_type: NodeType):
        self.node_id = node_id
        self.node_type = node_type
        self.parents: List[str] = []
        self.states: List[str] = []

    def to_dict(self) -> Dict[str, Any]:
        raise NotImplementedError

    def probability(self, evidence: Optional[Dict[str, str]] = None) -> np.ndarray:
        """计算给定证据时的概率分布"""
        raise NotImplementedError


class DiscreteCPD(CPD):
    """
    离散条件概率表
    表示 P(X | Parents(X))
    """

    def __init__(self,
                 node_id: str,
                 node_type: NodeType,
                 states: List[str],
                 parent_states: Dict[str, List[str]],
                 cpd_values: np.ndarray):
        """
        初始化离散CPD

        Args:
            node_id: 节点ID
            node_type: 节点类型
            states: 节点状态列表
            parent_states: 父节点状态字典 {父节点ID: [状态列表]}
            cpd_values: CPD值，形状为 (len(states), prod(len(parent_states[i])))
        """
        super().__init__(node_id, node_type)
        self.states = states
        self.parent_states = parent_states
        self.cpd_values = cpd_values
        self.parents: List[str] = list(parent_states.keys())

        # 父节点顺序（用于索引）
        self.parent_order: List[str] = list(parent_states.keys())

    def get_state_index(self, state: str) -> int:
        """获取状态索引"""
        return self.states.index(state)

    def get_parent_indices(self, evidence: Dict[str, str]) -> int:
        """
        根据证据计算父节点组合的扁平化索引

        Args:
            evidence: 证据字典 {父节点ID: 状态}

        Returns:
            扁平化的一维索引
        """
        if not evidence:
            return 0

        idx = 0
        multiplier = 1
        for parent_id in self.parent_order:
            if parent_id in evidence:
                parent_idx = self.parent_states[parent_id].index(evidence[parent_id])
                idx += parent_idx * multiplier
            multiplier *= len(self.parent_states[parent_id])
        return idx

    def probability(self, evidence: Optional[Dict[str, str]] = None) -> np.ndarray:
        """
        获取给定父节点状态时的条件概率分布

        Args:
            evidence: 父节点状态证据

        Returns:
            节点各状态的概率分布
        """
        if self.parents:
            idx = self.get_parent_indices(evidence or {})
            return self.cpd_values[:, idx]
        else:
            # 无父节点，返回边缘概率
            return self.cpd_values.flatten()

    def conditional_prob(self, state: str, evidence: Optional[Dict[str, str]] = None) -> float:
        """
        获取特定状态的条件概率

        Args:
            state: 节点状态
            evidence: 父节点证据

        Returns:
            P(X=state | evidence)
        """
        state_idx = self.get_state_index(state)
        probs = self.probability(evidence)
        return float(probs[state_idx])

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            'type': 'discrete',
            'node_id': self.node_id,
            'node_type': self.node_type.value,
            'states': self.states,
            'parents': self.parents,
            'parent_states': self.parent_states,
            'parent_order': self.parent_order,
            'cpd_values': self.cpd_values.tolist()
        }

    def __repr__(self) -> str:
        return (f"DiscreteCPD(node={self.node_id}, states={len(self.states)}, "
                f"parents={len(self.parents)}, shape={self.cpd_values.shape})")


class LinearGaussianCPD(CPD):
    """
    线性高斯CPD（用于连续变量）
    表示 P(X | Parents(X)) = N(beta_0 + sum(beta_i * P_i), sigma^2)
    """

    def __init__(self,
                 node_id: str,
                 node_type: NodeType,
                 beta_0: float,
                 beta_coeffs: Dict[str, float],
                 sigma: float):
        """
        初始化线性高斯CPD

        Args:
            node_id: 节点ID
            node_type: 节点类型
            beta_0: 截距
            beta_coeffs: 父节点系数 {父节点ID: 系数}
            sigma: 标准差
        """
        super().__init__(node_id, node_type)
        self.beta_0 = beta_0
        self.beta_coeffs = beta_coeffs
        self.sigma = sigma

    def mean(self, evidence: Optional[Dict[str, float]] = None) -> float:
        """计算给定证据时的均值"""
        mean_val = self.beta_0
        if evidence:
            for parent_id, coeff in self.beta_coeffs.items():
                if parent_id in evidence:
                    mean_val += coeff * evidence[parent_id]
        return mean_val

    def probability(self, evidence: Optional[Dict[str, float]] = None) -> Tuple[float, float]:
        """返回 (均值, 标准差)"""
        return (self.mean(evidence), self.sigma)

    def to_dict(self) -> Dict[str, Any]:
        return {
            'type': 'linear_gaussian',
            'node_id': self.node_id,
            'node_type': self.node_type.value,
            'beta_0': self.beta_0,
            'beta_coeffs': self.beta_coeffs,
            'sigma': self.sigma
        }


class CPDBuilder:
    """
    CPD构建器
    从历史数据或合成数据学习贝叶斯网络的CPD参数
    """

    def __init__(self, dag: QCIndicatorDAG):
        """
        初始化CPD构建器

        Args:
            dag: 因果DAG模型
        """
        self.dag = dag
        self.cpds: Dict[str, Union[DiscreteCPD, LinearGaussianCPD]] = {}

    def _discretize_value(self,
                          value: float,
                          bins: List[float],
                          labels: List[str]) -> str:
        """
        将连续值离散化为类别

        Args:
            value: 连续值
            bins: 分箱边界
            labels: 分箱标签

        Returns:
            离散化后的标签
        """
        for i, (lower, upper) in enumerate(zip(bins[:-1], bins[1:])):
            if lower <= value < upper:
                return labels[i]
        return labels[-1]

    def _compute_discrete_cpd_from_data(
        self,
        node_id: str,
        data: pd.DataFrame,
        node_states: List[str],
        parent_ids: List[str],
        parent_states: Dict[str, List[str]],
        default_smooth: float = 1.0
    ) -> DiscreteCPD:
        """
        从数据计算离散CPD（频率估计 + Laplace平滑）

        Args:
            node_id: 节点ID
            data: 数据DataFrame
            node_states: 节点状态列表
            parent_ids: 父节点ID列表
            parent_states: 父节点状态字典
            default_smooth: Laplace平滑参数

        Returns:
            离散CPD
        """
        # 计算父节点状态组合数
        num_parent_combinations = 1
        for parent_id in parent_ids:
            num_parent_combinations *= len(parent_states[parent_id])

        num_node_states = len(node_states)

        # 初始化CPD矩阵 [node_states, parent_combinations]
        cpd_values = np.ones((num_node_states, num_parent_combinations)) * default_smooth

        # 填充CPD值（计数）
        for idx in range(len(data)):
            # 获取当前行的父节点状态
            parent_combo_idx = 0
            multiplier = 1
            valid = True

            for parent_id in parent_ids:
                if parent_id not in data.columns:
                    valid = False
                    break
                parent_val = data.at[idx, parent_id]
                if parent_val not in parent_states[parent_id]:
                    valid = False
                    break
                parent_idx = parent_states[parent_id].index(parent_val)
                parent_combo_idx += parent_idx * multiplier
                multiplier *= len(parent_states[parent_id])

            if not valid:
                continue

            # 获取节点状态
            if node_id not in data.columns:
                continue
            node_val = data.at[idx, node_id]
            if node_val not in node_states:
                continue
            node_idx = node_states.index(node_val)

            cpd_values[node_idx, parent_combo_idx] += 1

        # 归一化（转为概率）
        column_sums = cpd_values.sum(axis=0, keepdims=True)
        cpd_values = cpd_values / column_sums

        return DiscreteCPD(
            node_id=node_id,
            node_type=self.dag.get_node_type(node_id),
            states=node_states,
            parent_states=parent_states,
            cpd_values=cpd_values
        )

    def _compute_cpd_from_statistical_model(
        self,
        node_id: str,
        data: pd.DataFrame,
        node_states: List[str],
        parent_ids: List[str]
    ) -> DiscreteCPD:
        """
        从统计模型学习CPD（用于连续父节点变量）
        使用分箱方法将连续父节点离散化

        Args:
            node_id: 节点ID
            data: 数据DataFrame
            node_states: 节点状态列表
            parent_ids: 父节点ID列表

        Returns:
            离散CPD
        """
        # 对每个父节点进行分箱
        parent_states = {}
        parent_bins = {}

        for parent_id in parent_ids:
            if parent_id in data.columns:
                col_data = data[parent_id]
                if pd.api.types.is_numeric_dtype(col_data):
                    # 使用分位数分箱
                    quantiles = col_data.quantile([0.25, 0.5, 0.75]).values
                    bins = [-np.inf] + list(quantiles) + [np.inf]
                    labels = ['LOW', 'MEDIUM', 'HIGH']
                    parent_states[parent_id] = labels
                    parent_bins[parent_id] = (bins, labels)
                else:
                    # 已经是离散变量
                    unique_vals = sorted(data[parent_id].dropna().unique())
                    parent_states[parent_id] = [str(v) for v in unique_vals]

        return self._compute_discrete_cpd_from_data(
            node_id, data, node_states, parent_ids, parent_states
        )

    def build_cpd_from_data(
        self,
        node_id: str,
        data: pd.DataFrame,
        method: str = 'discrete'
    ) -> Union[DiscreteCPD, LinearGaussianCPD]:
        """
        从数据构建指定节点的CPD

        Args:
            node_id: 节点ID
            data: 历史/合成数据DataFrame
            method: 'discrete' 或 'linear_gaussian'

        Returns:
            CPD对象

        Raises:
            CPDBuilderError: 构建失败
        """
        if node_id not in self.dag.graph.nodes():
            raise CPDBuilderError(f"节点不存在于DAG中: {node_id}")

        node_info = self.dag.get_node_info(node_id)
        node_states = node_info['states']
        parent_ids = node_info['parents']

        if not parent_ids:
            # 根节点：无条件概率 P(X)
            if method == 'discrete':
                # 统计频率
                state_counts = data[node_id].value_counts()
                total = len(data)
                cpd_values = np.array([
                    state_counts.get(s, 0) / total for s in node_states
                ]).reshape(-1, 1)

                cpd = DiscreteCPD(
                    node_id=node_id,
                    node_type=self.dag.get_node_type(node_id),
                    states=node_states,
                    parent_states={},
                    cpd_values=cpd_values
                )
                cpd.parents = []
                return cpd
            else:
                raise CPDBuilderError("根节点不支持线性高斯CPD")

        if method == 'discrete':
            # 获取父节点状态
            parent_states: Dict[str, List[str]] = {}
            for parent_id in parent_ids:
                if parent_id in data.columns:
                    parent_info = self.dag.get_node_info(parent_id)
                    parent_states[parent_id] = parent_info['states']

            # 构建CPD
            cpd = self._compute_discrete_cpd_from_data(
                node_id, data, node_states, parent_ids, parent_states
            )
            cpd.parents = parent_ids
            return cpd
        else:
            raise CPDBuilderError(f"不支持的CPD方法: {method}")

    def build_all_cpds(
        self,
        data: pd.DataFrame,
        method: str = 'discrete'
    ) -> Dict[str, Union[DiscreteCPD, LinearGaussianCPD]]:
        """
        为DAG中所有节点构建CPD

        Args:
            data: 历史/合成数据DataFrame
            method: 'discrete' 或 'linear_gaussian'

        Returns:
            {节点ID: CPD} 字典
        """
        cpds = {}

        # 按拓扑顺序处理（确保父节点CPD已构建）
        topo_order = list(nx.topological_sort(self.dag.graph))

        for node_id in topo_order:
            print(f"[CPD构建] 正在构建节点: {node_id}")
            try:
                cpd = self.build_cpd_from_data(node_id, data, method)
                cpds[node_id] = cpd
                print(f"[CPD构建]   完成: {node_id} (类型: {cpd.__class__.__name__})")
            except Exception as e:
                print(f"[CPD构建]   警告: {node_id} 构建失败 - {str(e)}")

        self.cpds = cpds
        return cpds

    def build_cpd_from_yaml(self, yaml_path: str) -> Dict[str, Any]:
        """
        从YAML配置加载预定义的CPD参数

        Args:
            yaml_path: CPD配置文件路径

        Returns:
            CPD参数字典
        """
        path = Path(yaml_path)
        if not path.exists():
            raise CPDBuilderError(f"CPD配置文件不存在: {yaml_path}")

        with open(yaml_path, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)

        return config

    def set_cpd(self, node_id: str, cpd: Union[DiscreteCPD, LinearGaussianCPD]) -> None:
        """
        手动设置节点的CPD

        Args:
            node_id: 节点ID
            cpd: CPD对象
        """
        if node_id not in self.dag.graph.nodes():
            raise CPDBuilderError(f"节点不存在于DAG中: {node_id}")
        self.cpds[node_id] = cpd

    def get_cpd(self, node_id: str) -> Optional[Union[DiscreteCPD, LinearGaussianCPD]]:
        """获取节点的CPD"""
        return self.cpds.get(node_id)

    def get_all_cpds(self) -> Dict[str, Union[DiscreteCPD, LinearGaussianCPD]]:
        """获取所有已构建的CPD"""
        return self.cpds

    def export_cpds_to_dict(self) -> Dict[str, Any]:
        """导出所有CPD为字典格式"""
        return {
            node_id: cpd.to_dict()
            for node_id, cpd in self.cpds.items()
        }

    def save_cpds(self, output_path: str) -> None:
        """
        保存CPD到YAML文件

        Args:
            output_path: 输出文件路径
        """
        cpd_dict = self.export_cpds_to_dict()

        with open(output_path, 'w', encoding='utf-8') as f:
            yaml.dump(cpd_dict, f, allow_unicode=True, default_flow_style=False)

        print(f"[CPD构建] CPD已保存到: {output_path}")

    def summary(self) -> str:
        """生成CPD构建摘要"""
        lines = [f"CPD构建摘要 (共 {len(self.cpds)} 个节点):"]
        for node_id, cpd in self.cpds.items():
            if isinstance(cpd, DiscreteCPD):
                lines.append(f"  - {node_id}: 离散CPD, 状态数={len(cpd.states)}, 父节点数={len(cpd.parents)}")
            elif isinstance(cpd, LinearGaussianCPD):
                lines.append(f"  - {node_id}: 线性高斯CPD, beta_0={cpd.beta_0:.3f}, sigma={cpd.sigma:.3f}")
        return "\n".join(lines)


def build_cpds_from_data(
    dag: QCIndicatorDAG,
    data: pd.DataFrame,
    method: str = 'discrete'
) -> Dict[str, Union[DiscreteCPD, LinearGaussianCPD]]:
    """
    便捷函数：从数据构建所有CPD

    Args:
        dag: 因果DAG
        data: 数据DataFrame
        method: 'discrete' 或 'linear_gaussian'

    Returns:
        {节点ID: CPD} 字典
    """
    builder = CPDBuilder(dag)
    return builder.build_all_cpds(data, method)


# 别名
CPDBuilder_discrete = DiscreteCPD
CPDBuilder_gaussian = LinearGaussianCPD