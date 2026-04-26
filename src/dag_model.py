#!/usr/bin/env python3
"""
因果DAG建模模块
定义质控指标因果DAG结构（根因节点→中间变量→观测指标）
支持从YAML配置加载DAG拓扑，提供节点信息查询接口
"""

import yaml
import networkx as nx
from pathlib import Path
from typing import Optional, List, Dict, Any, Set, Tuple
from enum import Enum


class NodeType(Enum):
    """节点类型枚举"""
    ROOT_CAUSE = "root_cause"      # 根因节点（最上游）
    INTERMEDIATE = "intermediate"  # 中间变量
    OBSERVABLE = "observable"       # 观测指标（最下游）


class DAGValidationError(Exception):
    """DAG验证异常"""
    pass


class DAGLoadError(Exception):
    """DAG加载异常"""
    pass


class QCIndicatorDAG:
    """
    质控指标因果DAG类

    支持:
    - 从YAML配置加载DAG结构
    - 查询节点信息（类型、父子节点、边权重）
    - 验证DAG有效性（无环路连通性）
    - 获取根因节点和观测指标节点
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self.node_metadata: Dict[str, Dict[str, Any]] = {}
        self.edge_metadata: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def add_node(self,
                 node_id: str,
                 node_type: NodeType,
                 description: str = "",
                 states: Optional[List[str]] = None,
                 **kwargs) -> None:
        """
        添加节点到DAG

        Args:
            node_id: 节点唯一标识
            node_type: 节点类型
            description: 节点描述
            states: 节点可能状态列表（如 HIGH, MEDIUM, LOW）
            **kwargs: 其他元数据
        """
        if node_id in self.graph:
            raise DAGValidationError(f"节点已存在: {node_id}")

        self.graph.add_node(node_id, node_type=node_type.value)
        self.node_metadata[node_id] = {
            'type': node_type.value,
            'description': description,
            'states': states or ['HIGH', 'MEDIUM', 'LOW'],
            'metadata': kwargs
        }

    def add_edge(self,
                 from_node: str,
                 to_node: str,
                 weight: float = 1.0,
                 description: str = "",
                 **kwargs) -> None:
        """
        添加有向边（从上游节点到下游节点）

        Args:
            from_node: 上游节点ID
            to_node: 下游节点ID
            weight: 边权重（因果强度）
            description: 边描述
            **kwargs: 其他元数据
        """
        if from_node not in self.graph:
            raise DAGValidationError(f"源节点不存在: {from_node}")
        if to_node not in self.graph:
            raise DAGValidationError(f"目标节点不存在: {to_node}")

        self.graph.add_edge(from_node, to_node, weight=weight)
        self.edge_metadata[(from_node, to_node)] = {
            'weight': weight,
            'description': description,
            'metadata': kwargs
        }

    def get_node_type(self, node_id: str) -> NodeType:
        """获取节点类型"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")
        return NodeType(self.node_metadata[node_id]['type'])

    def get_parents(self, node_id: str) -> List[str]:
        """获取节点的父节点列表（上游节点）"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")
        return list(self.graph.predecessors(node_id))

    def get_children(self, node_id: str) -> List[str]:
        """获取节点的子节点列表（下游节点）"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")
        return list(self.graph.successors(node_id))

    def get_ancestors(self, node_id: str, include_self: bool = False) -> Set[str]:
        """获取节点的所有祖先节点（递归向上）"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")
        ancestors = nx.ancestors(self.graph, node_id)
        if include_self:
            ancestors.add(node_id)
        return ancestors

    def get_descendants(self, node_id: str, include_self: bool = False) -> Set[str]:
        """获取节点的所有后代节点（递归向下）"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")
        descendants = nx.descendants(self.graph, node_id)
        if include_self:
            descendants.add(node_id)
        return descendants

    def get_root_nodes(self) -> List[str]:
        """获取所有根因节点（无父节点的节点）"""
        return [n for n in self.graph.nodes() if self.graph.in_degree(n) == 0]

    def get_leaf_nodes(self) -> List[str]:
        """获取所有叶子节点（无子节点的观测节点）"""
        return [n for n in self.graph.nodes() if self.graph.out_degree(n) == 0]

    def get_observable_nodes(self) -> List[str]:
        """获取所有观测指标节点"""
        return [n for n in self.graph.nodes()
                if self.node_metadata[n]['type'] == NodeType.OBSERVABLE.value]

    def get_intermediate_nodes(self) -> List[str]:
        """获取所有中间变量节点"""
        return [n for n in self.graph.nodes()
                if self.node_metadata[n]['type'] == NodeType.INTERMEDIATE.value]

    def get_root_cause_nodes(self) -> List[str]:
        """获取所有根因节点"""
        return [n for n in self.graph.nodes()
                if self.node_metadata[n]['type'] == NodeType.ROOT_CAUSE.value]

    def get_node_info(self, node_id: str) -> Dict[str, Any]:
        """获取节点完整信息"""
        if node_id not in self.graph:
            raise DAGValidationError(f"节点不存在: {node_id}")

        return {
            'id': node_id,
            'type': self.node_metadata[node_id]['type'],
            'description': self.node_metadata[node_id]['description'],
            'states': self.node_metadata[node_id]['states'],
            'parents': self.get_parents(node_id),
            'children': self.get_children(node_id),
            'ancestors': list(self.get_ancestors(node_id)),
            'descendants': list(self.get_descendants(node_id)),
            'metadata': self.node_metadata[node_id]['metadata']
        }

    def get_causal_path(self, from_node: str, to_node: str) -> List[str]:
        """
        获取两个节点之间的因果路径

        Args:
            from_node: 起始节点（上游）
            to_node: 目标节点（下游）

        Returns:
            从from_node到to_node的路径节点列表
        """
        try:
            path = nx.shortest_path(self.graph, from_node, to_node)
            return path
        except nx.NetworkXNoPath:
            return []

    def validate(self) -> Tuple[bool, List[str]]:
        """
        验证DAG有效性

        Returns:
            (是否有效, 错误信息列表)
        """
        errors = []

        # 检查是否有节点
        if len(self.graph.nodes) == 0:
            errors.append("DAG为空，没有节点")
            return False, errors

        # 检查是否有边
        if len(self.graph.edges) == 0:
            errors.append("DAG没有边定义")

        # 检查是否为DAG（有向无环图）
        if not nx.is_directed_acyclic_graph(self.graph):
            cycles = list(nx.simple_cycles(self.graph))
            errors.append(f"检测到环路: {cycles}")
            return False, errors

        # 检查孤立节点
        isolated = list(nx.isolates(self.graph))
        if isolated:
            errors.append(f"存在孤立节点（无连接）: {isolated}")

        # 检查所有节点是否都有元数据
        for node in self.graph.nodes():
            if node not in self.node_metadata:
                errors.append(f"节点缺少元数据: {node}")

        return len(errors) == 0, errors

    def to_dict(self) -> Dict[str, Any]:
        """将DAG导出为字典格式"""
        return {
            'nodes': [
                {
                    'id': node_id,
                    **self.node_metadata[node_id]
                }
                for node_id in self.graph.nodes()
            ],
            'edges': [
                {
                    'from': from_node,
                    'to': to_node,
                    **self.edge_metadata.get((from_node, to_node), {})
                }
                for from_node, to_node in self.graph.edges()
            ]
        }

    @staticmethod
    def from_yaml(yaml_path: str) -> 'QCIndicatorDAG':
        """
        从YAML配置文件加载DAG

        YAML格式:
            nodes:
              - id: node_id
                type: root_cause | intermediate | observable
                description: 节点描述
                states: [HIGH, MEDIUM, LOW]
            edges:
              - from: parent_node
                to: child_node
                weight: 1.0
                description: 因果关系描述
        """
        path = Path(yaml_path)
        if not path.exists():
            raise DAGLoadError(f"DAG配置文件不存在: {yaml_path}")

        try:
            with open(path, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise DAGLoadError(f"YAML解析失败: {e}")

        if not config:
            raise DAGLoadError("DAG配置文件为空")

        dag = QCIndicatorDAG()

        # 加载节点
        nodes = config.get('nodes', [])
        if not nodes:
            raise DAGLoadError("DAG配置中未找到节点定义")

        for node_def in nodes:
            node_id = node_def.get('id')
            if not node_id:
                raise DAGLoadError(f"节点缺少ID: {node_def}")

            node_type_str = node_def.get('type', 'intermediate')
            try:
                node_type = NodeType(node_type_str)
            except ValueError:
                raise DAGLoadError(f"无效的节点类型: {node_type_str}，有效值: {[t.value for t in NodeType]}")

            dag.add_node(
                node_id=node_id,
                node_type=node_type,
                description=node_def.get('description', ''),
                states=node_def.get('states'),
                **(node_def.get('metadata') or {})
            )

        # 加载边
        edges = config.get('edges', [])
        for edge_def in edges:
            from_node = edge_def.get('from')
            to_node = edge_def.get('to')

            if not from_node or not to_node:
                raise DAGLoadError(f"边缺少from或to定义: {edge_def}")

            dag.add_edge(
                from_node=from_node,
                to_node=to_node,
                weight=edge_def.get('weight', 1.0),
                description=edge_def.get('description', ''),
                **(edge_def.get('metadata') or {})
            )

        # 验证DAG
        is_valid, errors = dag.validate()
        if not is_valid:
            raise DAGValidationError(f"DAG验证失败: {errors}")

        return dag

    def __repr__(self) -> str:
        return (f"QCIndicatorDAG(nodes={len(self.graph.nodes())}, "
                f"edges={len(self.graph.edges())}, "
                f"root_causes={len(self.get_root_cause_nodes())}, "
                f"observables={len(self.get_observable_nodes())})")