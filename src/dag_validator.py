#!/usr/bin/env python3
"""
DAG拓扑验证模块
验证DAG YAML配置的有效性（无环路、所有节点有定义、所有边有效）
在加载时自动校验并给出友好错误提示
"""

import yaml
import networkx as nx
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional, Set
from dataclasses import dataclass, field


@dataclass
class ValidationError:
    """验证错误信息"""
    error_type: str  # error, warning, info
    code: str  # 错误代码，如 "CYCLE_DETECTED", "ORPHAN_NODE"
    message: str  # 友好错误信息
    location: Optional[str] = None  # 错误位置
    suggestion: Optional[str] = None  # 修复建议


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool
    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationError] = field(default_factory=list)
    info: List[ValidationError] = field(default_factory=list)

    def add_error(self, code: str, message: str, location: str = None, suggestion: str = None):
        self.errors.append(ValidationError("error", code, message, location, suggestion))
        self.is_valid = False

    def add_warning(self, code: str, message: str, location: str = None, suggestion: str = None):
        self.warnings.append(ValidationError("warning", code, message, location, suggestion))

    def add_info(self, code: str, message: str, location: str = None, suggestion: str = None):
        self.info.append(ValidationError("info", code, message, location, suggestion))

    def get_summary(self) -> str:
        """获取验证结果摘要"""
        lines = []
        if self.errors:
            lines.append(f"❌ 验证失败，发现 {len(self.errors)} 个错误:")
            for err in self.errors:
                loc = f" [{err.location}]" if err.location else ""
                lines.append(f"   • {err.code}: {err.message}{loc}")
                if err.suggestion:
                    lines.append(f"     💡 建议: {err.suggestion}")
        if self.warnings:
            lines.append(f"⚠️  发现 {len(self.warnings)} 个警告:")
            for warn in self.warnings:
                loc = f" [{warn.location}]" if warn.location else ""
                lines.append(f"   • {warn.code}: {warn.message}{loc}")
        if self.is_valid and not self.warnings:
            lines.append("✅ DAG配置验证通过")
        return "\n".join(lines)


class DAGValidator:
    """
    DAG拓扑验证器

    验证内容:
    - YAML格式有效性
    - 节点定义完整性（ID唯一性、类型有效性、状态列表）
    - 边定义完整性（from/to节点存在性）
    - 拓扑结构有效性（无环路、无孤立节点）
    - 因果链完整性（根因→中间→观测的路径完整性）
    """

    VALID_NODE_TYPES = {"root_cause", "intermediate", "observable"}
    VALID_STATES = {"HIGH", "NORMAL", "LOW", "MEDIUM"}

    def __init__(self, yaml_path: str = None, config: Dict[str, Any] = None):
        """
        初始化验证器

        Args:
            yaml_path: YAML配置文件路径
            config: 已加载的YAML配置字典（与yaml_path二选一）
        """
        self.yaml_path = yaml_path
        self.config = config
        self.graph = None

    def _load_config(self) -> Tuple[bool, str]:
        """加载并解析YAML配置"""
        if self.config is not None:
            return True, ""

        if not self.yaml_path:
            return False, "未提供YAML文件路径或配置字典"

        path = Path(self.yaml_path)
        if not path.exists():
            return False, f"文件不存在: {self.yaml_path}"

        try:
            with open(path, 'r', encoding='utf-8') as f:
                self.config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            return False, f"YAML解析失败: {e}"
        except Exception as e:
            return False, f"文件读取失败: {e}"

        return True, ""

    def _build_graph(self) -> Tuple[bool, str]:
        """构建NetworkX图用于拓扑分析"""
        success, msg = self._load_config()
        if not success:
            return False, msg

        self.graph = nx.DiGraph()

        # 添加节点
        nodes = self.config.get('nodes', [])
        for node in nodes:
            node_id = node.get('id')
            if node_id:
                self.graph.add_node(node_id)

        # 添加边
        edges = self.config.get('edges', [])
        for edge in edges:
            from_node = edge.get('from')
            to_node = edge.get('to')
            if from_node and to_node:
                self.graph.add_edge(from_node, to_node)

        return True, ""

    def validate(self) -> ValidationResult:
        """
        执行完整验证

        Returns:
            ValidationResult: 验证结果
        """
        result = ValidationResult(is_valid=True)

        # 步骤1: YAML格式验证
        success, msg = self._load_config()
        if not success:
            result.add_error("YAML_PARSE_ERROR", msg, suggestion="请检查YAML格式是否正确")
            return result

        if not self.config:
            result.add_error("EMPTY_CONFIG", "DAG配置文件为空", suggestion="确保nodes和edges已正确定义")
            return result

        # 步骤2: 节点定义验证
        self._validate_nodes(result)

        # 步骤3: 边定义验证
        self._validate_edges(result)

        # 步骤4: 构建图用于拓扑分析
        success, msg = self._build_graph()
        if not success:
            result.add_error("GRAPH_BUILD_FAILED", f"图构建失败: {msg}")
            return result

        # 步骤5: 拓扑结构验证（仅当图构建成功时）
        if self.graph and len(self.graph.nodes) > 0:
            self._validate_topology(result)
            self._validate_causal_structure(result)

        return result

    def _validate_nodes(self, result: ValidationResult):
        """验证节点定义"""
        nodes = self.config.get('nodes', [])

        if not nodes:
            result.add_error("NO_NODES", "DAG配置中未找到节点定义",
                           suggestion="在nodes下添加至少一个节点定义")
            return

        node_ids: Set[str] = set()
        node_ids_seen: Dict[str, str] = {}

        for i, node in enumerate(nodes):
            node_id = node.get('id')
            location = f"nodes[{i}]"

            # 检查ID存在性
            if not node_id:
                result.add_error("MISSING_NODE_ID", "节点定义缺少ID字段",
                               location=location,
                               suggestion="为节点添加唯一的id字段")
                continue

            # 检查ID唯一性
            if node_id in node_ids:
                prev_loc = node_ids_seen.get(node_id, "未知")
                result.add_error("DUPLICATE_NODE_ID", f"节点ID重复: '{node_id}'",
                               location=f"{location} (首次出现在 {prev_loc})",
                               suggestion="修改节点ID为唯一值，或删除重复的节点定义")
            else:
                node_ids.add(node_id)
                node_ids_seen[node_id] = location

            # 检查节点类型
            node_type = node.get('type')
            if not node_type:
                result.add_warning("MISSING_NODE_TYPE", f"节点'{node_id}'未指定类型，默认为intermediate",
                                 location=location,
                                 suggestion="建议显式指定type: root_cause | intermediate | observable")
            elif node_type not in self.VALID_NODE_TYPES:
                result.add_error("INVALID_NODE_TYPE", f"节点'{node_id}'类型无效: '{node_type}'",
                               location=location,
                               suggestion=f"有效类型: {', '.join(self.VALID_NODE_TYPES)}")

            # 检查状态列表
            states = node.get('states')
            if states:
                if not isinstance(states, list):
                    result.add_warning("INVALID_STATES_TYPE", f"节点'{node_id}'的states应为列表",
                                     location=f"{location}.states",
                                     suggestion="states格式: [HIGH, NORMAL, LOW]")
                elif len(states) < 2:
                    result.add_warning("TOO_FEW_STATES", f"节点'{node_id}'的状态数量少于2个，可能导致CPD构建问题",
                                     location=f"{location}.states",
                                     suggestion="建议至少定义2个状态，如 [HIGH, NORMAL] 或 [HIGH, NORMAL, LOW]")

    def _validate_edges(self, result: ValidationResult):
        """验证边定义"""
        nodes = self.config.get('nodes', [])
        node_ids = {n.get('id') for n in nodes if n.get('id')}

        edges = self.config.get('edges', [])

        if not edges:
            result.add_warning("NO_EDGES", "DAG配置中没有边定义，图将是孤立的节点",
                             suggestion="添加edges定义节点之间的因果关系")
            return

        edge_keys: Set[Tuple[str, str]] = set()
        edge_keys_seen: Dict[Tuple[str, str], str] = {}

        for i, edge in enumerate(edges):
            from_node = edge.get('from')
            to_node = edge.get('to')
            location = f"edges[{i}]"

            # 检查from/to存在性
            if not from_node:
                result.add_error("MISSING_EDGE_FROM", "边定义缺少from字段",
                               location=location,
                               suggestion="指定边的起始节点ID")
                continue

            if not to_node:
                result.add_error("MISSING_EDGE_TO", "边定义缺少to字段",
                               location=location,
                               suggestion="指定边的目标节点ID")
                continue

            # 检查节点是否存在
            if from_node not in node_ids:
                result.add_error("EDGE_FROM_NOT_FOUND", f"边的from节点不存在: '{from_node}'",
                               location=location,
                               suggestion=f"检查节点ID是否正确，已定义的节点: {', '.join(sorted(node_ids))}")

            if to_node not in node_ids:
                result.add_error("EDGE_TO_NOT_FOUND", f"边的to节点不存在: '{to_node}'",
                               location=location,
                               suggestion=f"检查节点ID是否正确，已定义的节点: {', '.join(sorted(node_ids))}")

            # 检查边唯一性
            edge_key = (from_node, to_node)
            if edge_key in edge_keys:
                prev_loc = edge_keys_seen.get(edge_key, "未知")
                result.add_warning("DUPLICATE_EDGE", f"边重复定义: {from_node} → {to_node}",
                                 location=f"{location} (首次出现在 {prev_loc})",
                                 suggestion="删除重复的边定义")
            else:
                edge_keys.add(edge_key)
                edge_keys_seen[edge_key] = location

            # 检查边权重
            weight = edge.get('weight')
            if weight is not None:
                if not isinstance(weight, (int, float)):
                    result.add_warning("INVALID_WEIGHT_TYPE", f"边{from_node}→{to_node}的weight应为数字",
                                     location=f"{location}.weight",
                                     suggestion="weight格式: 0.0 ~ 1.0 之间的浮点数")
                elif weight < 0 or weight > 1:
                    result.add_warning("WEIGHT_OUT_OF_RANGE", f"边{from_node}→{to_node}的weight超出范围[0,1]",
                                     location=f"{location}.weight",
                                     suggestion="建议weight在0.0~1.0之间，表示因果强度")

    def _validate_topology(self, result: ValidationResult):
        """验证拓扑结构"""
        # 检查环路
        if not nx.is_directed_acyclic_graph(self.graph):
            cycles = list(nx.simple_cycles(self.graph))
            for cycle in cycles:
                cycle_str = " → ".join(cycle + [cycle[0]])
                result.add_error("CYCLE_DETECTED", f"检测到环路: {cycle_str}",
                               location="拓扑结构",
                               suggestion="移除环路中的一条边，或重新设计因果方向")

        # 检查孤立节点
        isolated = list(nx.isolates(self.graph))
        if isolated:
            result.add_warning("ORPHAN_NODES", f"发现 {len(isolated)} 个孤立节点（无连接）: {', '.join(isolated)}",
                             location="拓扑结构",
                             suggestion="为孤立节点添加边连接，或确认是否为冗余节点")

        # 检查悬挂节点（只有出边或只有入边）
        for node in self.graph.nodes():
            in_degree = self.graph.in_degree(node)
            out_degree = self.graph.out_degree(node)
            if in_degree == 0 and out_degree > 0:
                # 可能是根因节点，检查是否标记为root_cause
                result.add_info("POTENTIAL_ROOT_NODE", f"节点'{node}'只有出边，可能是根因节点",
                              location=f"node:{node}")
            elif out_degree == 0 and in_degree > 0:
                # 可能是观测节点，检查是否标记为observable
                result.add_info("POTENTIAL_LEAF_NODE", f"节点'{node}'只有入边，可能是叶子节点",
                              location=f"node:{node}")

    def _validate_causal_structure(self, result: ValidationResult):
        """验证因果结构完整性"""
        nodes = self.config.get('nodes', [])

        root_causes = [n.get('id') for n in nodes if n.get('type') == 'root_cause']
        observables = [n.get('id') for n in nodes if n.get('type') == 'observable']

        # 检查是否有根因节点
        if not root_causes:
            result.add_warning("NO_ROOT_CAUSE_NODES", "DAG中没有根因节点(root_cause)",
                             suggestion="添加type为root_cause的节点作为可干预的根因")

        # 检查是否有观测节点
        if not observables:
            result.add_warning("NO_OBSERVABLE_NODES", "DAG中没有观测节点(observable)",
                             suggestion="添加type为observable的节点作为最终观测指标")

        # 检查根因到观测的路径完整性
        for root in root_causes:
            for obs in observables:
                if not nx.has_path(self.graph, root, obs):
                    result.add_info("NO_PATH_ROOT_TO_OBS", f"根因'{root}'到观测'{obs}'之间无路径",
                                  location=f"causal_path:{root}→{obs}",
                                  suggestion="确保根因能够通过因果链影响到观测指标")

    def validate_file(self, yaml_path: str) -> ValidationResult:
        """
        验证指定YAML文件

        Args:
            yaml_path: YAML配置文件路径

        Returns:
            ValidationResult: 验证结果
        """
        self.yaml_path = yaml_path
        self.config = None
        self.graph = None
        return self.validate()


def validate_dag_config(yaml_path: str) -> Tuple[bool, str]:
    """
    便捷函数：验证DAG配置文件

    Args:
        yaml_path: YAML配置文件路径

    Returns:
        (是否有效, 错误信息)
    """
    validator = DAGValidator(yaml_path=yaml_path)
    result = validator.validate()

    if result.is_valid:
        return True, "验证通过"
    else:
        errors = [f"{e.code}: {e.message}" for e in result.errors]
        return False, "; ".join(errors)


# CLI入口
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="DAG拓扑验证工具")
    parser.add_argument("yaml_file", help="DAG YAML配置文件路径")
    parser.add_argument("--format", choices=["text", "json"], default="text",
                       help="输出格式")

    args = parser.parse_args()

    validator = DAGValidator(yaml_path=args.yaml_file)
    result = validator.validate()

    if args.format == "json":
        import json
        output = {
            "is_valid": result.is_valid,
            "errors": [{"code": e.code, "message": e.message, "location": e.location}
                      for e in result.errors],
            "warnings": [{"code": w.code, "message": w.message, "location": w.location}
                        for w in result.warnings],
            "info": [{"code": i.code, "message": i.message, "location": i.location}
                    for i in result.info]
        }
        print(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        print(f"验证文件: {args.yaml_file}")
        print("-" * 50)
        print(result.get_summary())
        exit(0 if result.is_valid else 1)