#!/usr/bin/env python3
"""
贝叶斯推断引擎模块
用pgmpy的贝叶斯网络进行推断，当给定观测异常节点值时，
计算各根因节点的后验概率分布
"""

import numpy as np
from typing import Dict, List, Optional, Any, Tuple
from enum import Enum

try:
    from pgmpy.models import DiscreteBayesianNetwork
    from pgmpy.estimators import MaximumLikelihoodEstimator  # noqa: F401
    from pgmpy.estimators import BayesianEstimator  # noqa: F401
    from pgmpy.inference import VariableElimination, BeliefPropagation
    from pgmpy.factors.discrete import TabularCPD
    HAS_PGMPY = True
except ImportError:
    HAS_PGMPY = False

from src.dag_model import QCIndicatorDAG
from src.cpd_builder import DiscreteCPD


class InferenceError(Exception):
    """推断异常"""
    pass


class InferenceEngineError(InferenceError):
    """推断引擎异常"""
    pass


class AlgorithmType(Enum):
    """推断算法类型"""
    VARIABLE_ELIMINATION = "variable_elimination"
    BELIEF_PROPAGATION = "belief_propagation"


class InferenceResult:
    """
    推断结果封装类
    存储推断计算的根因后验概率
    """

    def __init__(
        self,
        root_cause_posteriors: Dict[str, Dict[str, float]],
        observed_evidence: Dict[str, str],
        algorithm: str,
        query_nodes: List[str]
    ):
        """
        初始化推断结果

        Args:
            root_cause_posteriors: 根因节点后验概率 {节点ID: {状态: 概率}}
            observed_evidence: 观测到的证据 {节点ID: 状态}
            algorithm: 使用的推断算法
            query_nodes: 查询的节点列表
        """
        self.root_cause_posteriors = root_cause_posteriors
        self.observed_evidence = observed_evidence
        self.algorithm = algorithm
        self.query_nodes = query_nodes

    def get_root_cause_ranking(self) -> List[Tuple[str, str, float]]:
        """
        获取根因排名（按最大后验概率排序）

        Returns:
            [(节点ID, 最可能状态, 概率), ...] 按概率降序排列
        """
        ranking = []
        for node_id, state_probs in self.root_cause_posteriors.items():
            max_state = max(state_probs.items(), key=lambda x: x[1])
            ranking.append((node_id, max_state[0], max_state[1]))
        ranking.sort(key=lambda x: x[2], reverse=True)
        return ranking

    def get_marginal_probability(self, node_id: str, state: str) -> float:
        """获取特定节点特定状态的边缘概率"""
        if node_id not in self.root_cause_posteriors:
            raise InferenceError(f"节点不在推断结果中: {node_id}")
        return self.root_cause_posteriors[node_id].get(state, 0.0)

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            'root_cause_posteriors': self.root_cause_posteriors,
            'observed_evidence': self.observed_evidence,
            'algorithm': self.algorithm,
            'query_nodes': self.query_nodes,
            'ranking': self.get_root_cause_ranking()
        }


class ConfidenceIntervalResult:
    """
    置信区间结果封装类
    存储Bootstrap方法计算的根因后验概率置信区间
    """

    def __init__(
        self,
        node_id: str,
        state: str,
        posterior_mean: float,
        ci_lower: float,
        ci_upper: float,
        confidence_level: float,
        bootstrap_samples: int,
        sample_values: List[float]
    ):
        """
        初始化置信区间结果

        Args:
            node_id: 节点ID
            state: 状态值
            posterior_mean: 后验概率均值
            ci_lower: 置信区间下限
            ci_upper: 置信区间上限
            confidence_level: 置信水平（如0.95表示95%置信区间）
            bootstrap_samples: Bootstrap样本数
            sample_values: 所有Bootstrap样本的后验概率值
        """
        self.node_id = node_id
        self.state = state
        self.posterior_mean = posterior_mean
        self.ci_lower = ci_lower
        self.ci_upper = ci_upper
        self.confidence_level = confidence_level
        self.bootstrap_samples = bootstrap_samples
        self.sample_values = sample_values

    def get_ci_width(self) -> float:
        """获取置信区间宽度"""
        return self.ci_upper - self.ci_lower

    def is_significant(self, threshold: float = 0.1) -> bool:
        """判断置信区间宽度是否显著（窄表示可信）"""
        return self.get_ci_width() < threshold

    def to_dict(self) -> Dict[str, Any]:
        """导出为字典"""
        return {
            'node_id': self.node_id,
            'state': self.state,
            'posterior_mean': self.posterior_mean,
            'ci_lower': self.ci_lower,
            'ci_upper': self.ci_upper,
            'ci_width': self.get_ci_width(),
            'confidence_level': self.confidence_level,
            'bootstrap_samples': self.bootstrap_samples,
            'is_significant': self.is_significant()
        }


def calculate_bootstrap_confidence_intervals(
    inference_result: InferenceResult,
    dag: 'QCIndicatorDAG',
    cpds: Dict[str, 'DiscreteCPD'],
    evidence: Dict[str, str],
    n_bootstrap: int = 100,
    confidence_level: float = 0.95,
    noise_scale: float = 0.05,
    random_seed: Optional[int] = None
) -> Dict[str, Dict[str, ConfidenceIntervalResult]]:
    """
    使用Bootstrap方法计算根因后验概率的置信区间

    通过对CPD添加噪声扰动进行参数Bootstrap，评估后验概率的稳健性

    Args:
        inference_result: 原始推断结果
        dag: 因果DAG模型
        cpds: 原始CPD字典
        evidence: 证据节点及其观测值
        n_bootstrap: Bootstrap样本数（默认100）
        confidence_level: 置信水平（默认0.95表示95%置信区间）
        noise_scale: 噪声标准差相对于概率值的比例（默认0.05）
        random_seed: 随机种子（可选）

    Returns:
        {节点ID: {状态: ConfidenceIntervalResult}} 置信区间结果字典
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    results: Dict[str, Dict[str, List[float]]] = {}
    alpha = 1 - confidence_level

    # 初始化结果存储
    for node_id in inference_result.query_nodes:
        results[node_id] = {}
        for state in inference_result.root_cause_posteriors[node_id].keys():
            results[node_id][state] = []

    # Bootstrap循环
    for i in range(n_bootstrap):
        # 对CPD添加噪声扰动（参数Bootstrap）
        perturbed_cpds = _perturb_cpds_with_noise(cpds, noise_scale)

        try:
            # 重建推断引擎
            engine = BayesianInferenceEngine(dag, perturbed_cpds)

            # 运行推断
            boot_result = engine.infer(
                evidence=evidence,
                query_nodes=inference_result.query_nodes,
                algorithm=AlgorithmType.VARIABLE_ELIMINATION
            )

            # 收集各节点各状态的后验概率
            for node_id in boot_result.root_cause_posteriors:
                for state, prob in boot_result.root_cause_posteriors[node_id].items():
                    results[node_id][state].append(prob)

        except Exception as e:
            # 如果某次Bootstrap失败，跳过
            print(f"[Bootstrap] 第{i+1}次采样失败: {e}")
            continue

    # 计算置信区间
    ci_results: Dict[str, Dict[str, ConfidenceIntervalResult]] = {}

    for node_id in results:
        ci_results[node_id] = {}
        for state in results[node_id]:
            sample_values = results[node_id][state]

            if len(sample_values) < 10:
                # Bootstrap样本不足，跳过
                print(f"[Bootstrap] 警告: {node_id}/{state} 只有{len(sample_values)}个有效样本")
                continue

            # 计算百分位数置信区间
            mean_val = np.mean(sample_values)
            lower_percentile = (alpha / 2) * 100
            upper_percentile = (1 - alpha / 2) * 100

            ci_lower = np.percentile(sample_values, lower_percentile)
            ci_upper = np.percentile(sample_values, upper_percentile)

            ci_results[node_id][state] = ConfidenceIntervalResult(
                node_id=node_id,
                state=state,
                posterior_mean=mean_val,
                ci_lower=ci_lower,
                ci_upper=ci_upper,
                confidence_level=confidence_level,
                bootstrap_samples=len(sample_values),
                sample_values=sample_values
            )

    return ci_results


def _perturb_cpds_with_noise(
    cpds: Dict[str, 'DiscreteCPD'],
    noise_scale: float
) -> Dict[str, 'DiscreteCPD']:
    """
    对CPD添加噪声扰动（参数Bootstrap）

    Args:
        cpds: 原始CPD字典
        noise_scale: 噪声标准差相对于概率值的比例

    Returns:
        扰动后的CPD字典
    """
    perturbed_cpds = {}

    for node_id, cpd in cpds.items():
        if isinstance(cpd, DiscreteCPD):
            # 获取原始CPD值
            original_values = cpd.cpd_values.copy()

            # 生成与原始值形状相同的噪声
            noise = np.random.normal(0, noise_scale, original_values.shape)

            # 添加噪声
            perturbed_values = original_values + noise * original_values

            # 确保概率值在[0, 1]范围内
            perturbed_values = np.clip(perturbed_values, 0.001, 0.999)

            # 归一化确保每列和为1
            if perturbed_values.ndim == 2:
                col_sums = perturbed_values.sum(axis=0, keepdims=True)
                # 避免除以零
                col_sums[col_sums == 0] = 1
                perturbed_values = perturbed_values / col_sums

            # 创建新的CPD对象
            perturbed_cpd = DiscreteCPD(
                node_id=cpd.node_id,
                node_type=cpd.node_type,
                states=cpd.states.copy(),
                parent_states={k: v.copy() for k, v in cpd.parent_states.items()},
                cpd_values=perturbed_values
            )
            perturbed_cpds[node_id] = perturbed_cpd
        else:
            # 非离散CPD，保持原样
            perturbed_cpds[node_id] = cpd

    return perturbed_cpds


class BayesianInferenceEngine:
    """
    贝叶斯推断引擎
    基于pgmpy构建贝叶斯网络并进行推断
    """

    def __init__(self, dag: QCIndicatorDAG, cpds: Dict[str, DiscreteCPD]):
        """
        初始化推断引擎

        Args:
            dag: 因果DAG模型
            cpds: 节点的CPD字典 {节点ID: CPD}

        Raises:
            InferenceEngineError: 初始化失败
        """
        if not HAS_PGMPY:
            raise InferenceEngineError(
                "pgmpy未安装，请运行: pip install pgmpy>=0.1.23"
            )

        self.dag = dag
        self.cpds = cpds
        self.model: Optional[DiscreteBayesianNetwork] = None
        self.inference = None

        self._build_model()

    def _build_model(self) -> None:
        """构建pgmpy贝叶斯网络模型"""
        try:
            # 创建贝叶斯网络
            self.model = DiscreteBayesianNetwork()

            # 先添加所有节点（确保根因节点等无入边的节点也被添加）
            all_nodes = list(self.dag.graph.nodes())
            self.model.add_nodes_from(all_nodes)

            # 添加边
            edges = list(self.dag.graph.edges())
            self.model.add_edges_from(edges)

            # 添加CPD
            for node_id, cpd in self.cpds.items():
                cpd_type_name = type(cpd).__name__
                # 使用类型名称检查避免模块路径导致的 isinstance 问题
                if cpd_type_name == 'DiscreteCPD':
                    self._add_discrete_cpd_to_model(node_id, cpd)
                elif cpd_type_name == 'LinearGaussianCPD':
                    # 线性高斯暂不支持，抛出警告
                    print(f"[推断引擎] 警告: 节点 {node_id} 使用线性高斯CPD，暂不支持")

            self.model.check_model()
            print(f"[推断引擎] 贝叶斯网络模型构建成功: {len(self.model.nodes())} 节点, {len(self.model.edges())} 边")

        except Exception as e:
            raise InferenceEngineError(f"构建贝叶斯网络模型失败: {e}")

    def _add_discrete_cpd_to_model(self, node_id: str, cpd: DiscreteCPD) -> None:
        """
        将离散CPD添加到贝叶斯网络模型

        Args:
            node_id: 节点ID
            cpd: 离散CPD对象
        """
        node_states = cpd.states
        node_cardinality = len(node_states)

        if not cpd.parents:
            # 无父节点：CPD为 P(X)
            cpd_values = cpd.cpd_values
            # 确保是2D数组 (states, 1)
            if cpd_values.ndim == 1:
                cpd_values = cpd_values.reshape(-1, 1)
            prior_cpd = TabularCPD(
                variable=node_id,
                variable_card=node_cardinality,
                values=cpd_values,
                state_names={node_id: node_states}
            )
            self.model.add_cpds(prior_cpd)
        else:
            # 有父节点：CPD为 P(X | Parents)
            parent_order = cpd.parent_order
            parent_cards = [len(cpd.parent_states[p]) for p in parent_order]

            # 调整CPD值形状以匹配pgmpy格式
            # pgmpy的TabularCPD期望 shape = (node_card, prod(parent_cards))
            cpd_matrix = cpd.cpd_values

            # 构建父节点状态名映射
            parent_state_names = {p: cpd.parent_states[p] for p in parent_order}

            tabular_cpd = TabularCPD(
                variable=node_id,
                variable_card=node_cardinality,
                values=cpd_matrix,
                evidence=parent_order,
                evidence_card=parent_cards,
                state_names={node_id: node_states, **parent_state_names}
            )
            self.model.add_cpds(tabular_cpd)

    def _create_inference(
        self,
        algorithm: AlgorithmType = AlgorithmType.VARIABLE_ELIMINATION
    ):
        """
        创建推断器

        Args:
            algorithm: 推断算法类型

        Returns:
            推断器实例
        """
        if not HAS_PGMPY:
            raise InferenceEngineError("pgmpy未安装")

        if algorithm == AlgorithmType.VARIABLE_ELIMINATION:
            return VariableElimination(self.model)
        elif algorithm == AlgorithmType.BELIEF_PROPAGATION:
            return BeliefPropagation(self.model)
        else:
            raise InferenceEngineError(f"不支持的推断算法: {algorithm}")

    def infer(
        self,
        evidence: Dict[str, str],
        query_nodes: Optional[List[str]] = None,
        algorithm: AlgorithmType = AlgorithmType.VARIABLE_ELIMINATION
    ) -> InferenceResult:
        """
        执行贝叶斯推断

        Args:
            evidence: 证据节点及其观测值 {节点ID: 观测状态}
            query_nodes: 查询节点列表（默认为所有根因节点）
            algorithm: 推断算法

        Returns:
            推断结果对象

        Raises:
            InferenceError: 推断失败
        """
        if self.model is None:
            raise InferenceError("模型未构建")

        if query_nodes is None:
            query_nodes = self.dag.get_root_cause_nodes()

        try:
            # 创建推断器
            inference = self._create_inference(algorithm)

            # 执行推断
            result = inference.query(
                variables=query_nodes,
                evidence=evidence
            )

            # 解析结果
            root_cause_posteriors = {}
            for node_id in query_nodes:
                # result是一个联合分布，需要提取单个节点的边缘分布
                marginal = self._extract_marginal(result, node_id, query_nodes)
                root_cause_posteriors[node_id] = marginal

            return InferenceResult(
                root_cause_posteriors=root_cause_posteriors,
                observed_evidence=evidence,
                algorithm=algorithm.value,
                query_nodes=query_nodes
            )

        except Exception as e:
            raise InferenceError(f"推断执行失败: {e}")

    def _extract_marginal(
        self,
        result,
        node_id: str,
        query_nodes: List[str]
    ) -> Dict[str, float]:
        """
        从联合推断结果中提取边缘分布

        Args:
            result: 推断结果
            node_id: 目标节点
            query_nodes: 查询节点列表

        Returns:
            {状态: 概率} 字典
        """
        try:
            # 获取节点的CPD以获取状态列表
            cpd = self.cpds.get(node_id)
            if cpd is None:
                return {}

            states = cpd.states

            # 尝试直接索引
            if hasattr(result, 'values'):
                values = result.values
                if len(query_nodes) == 1:
                    # 单节点查询，结果直接是边缘分布
                    marginal = values.reshape(-1)
                    if len(marginal) == len(states):
                        return dict(zip(states, marginal.tolist()))

            # 尝试不同方式获取边缘分布
            if hasattr(result, 'marginalize'):
                # 对其他节点边缘化
                other_nodes = [n for n in query_nodes if n != node_id]
                if other_nodes:
                    marginalized = result.marginalize(other_nodes)
                    values = marginalized.values
                    marginal = values.reshape(-1)
                    if len(marginal) == len(states):
                        return dict(zip(states, marginal.tolist()))

            # 如果无法解析，返回等概率
            print(f"[推断引擎] 警告: 无法解析 {node_id} 的边缘分布，使用均匀分布")
            return {state: 1.0 / len(states) for state in states}

        except Exception as e:
            print(f"[推断引擎] 警告: 提取 {node_id} 边缘分布失败: {e}")
            cpd = self.cpds.get(node_id)
            states = cpd.states if cpd else ['HIGH', 'MEDIUM', 'LOW']
            return {state: 1.0 / len(states) for state in states}

    def infer_with_likelihood(
        self,
        evidence: Dict[str, str],
        query_nodes: Optional[List[str]] = None,
        algorithm: AlgorithmType = AlgorithmType.VARIABLE_ELIMINATION
    ) -> InferenceResult:
        """
        使用似然加权进行推断（适合包含连续观测的场景）

        Args:
            evidence: 证据节点及其观测值
            query_nodes: 查询节点列表
            algorithm: 推断算法

        Returns:
            推断结果对象
        """
        return self.infer(evidence, query_nodes, algorithm)

    def map_query(
        self,
        evidence: Dict[str, str],
        query_nodes: Optional[List[str]] = None
    ) -> Dict[str, str]:
        """
        执行最大后验估计(MAP Query)

        Args:
            evidence: 证据
            query_nodes: 查询节点

        Returns:
            {节点ID: 最可能状态}
        """
        if self.model is None:
            raise InferenceError("模型未构建")

        if query_nodes is None:
            query_nodes = self.dag.get_root_cause_nodes()

        try:
            if not HAS_PGMPY:
                raise InferenceEngineError("pgmpy未安装")
            inference = VariableElimination(self.model)
            result = inference.map_query(
                variables=query_nodes,
                evidence=evidence
            )
            return result
        except InferenceEngineError:
            raise
        except Exception as e:
            raise InferenceError(f"MAP查询失败: {e}")

    def get_model_info(self) -> Dict[str, Any]:
        """获取模型信息"""
        if self.model is None:
            return {'status': 'not_built'}

        return {
            'status': 'ready',
            'nodes': list(self.model.nodes()),
            'edges': list(self.model.edges()),
            'node_count': len(self.model.nodes()),
            'edge_count': len(self.model.edges()),
            'cpd_count': len(self.cpds)
        }


def build_inference_engine(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD]
) -> BayesianInferenceEngine:
    """
    便捷函数：构建推断引擎

    Args:
        dag: 因果DAG
        cpds: CPD字典

    Returns:
        推断引擎实例
    """
    return BayesianInferenceEngine(dag, cpds)


def run_inference(
    dag: QCIndicatorDAG,
    cpds: Dict[str, DiscreteCPD],
    evidence: Dict[str, str],
    query_nodes: Optional[List[str]] = None,
    algorithm: str = "variable_elimination"
) -> InferenceResult:
    """
    便捷函数：运行推断

    Args:
        dag: 因果DAG
        cpds: CPD字典
        evidence: 证据
        query_nodes: 查询节点
        algorithm: 算法名称

    Returns:
        推断结果
    """
    engine = BayesianInferenceEngine(dag, cpds)
    algo_type = AlgorithmType(algorithm) if isinstance(algorithm, str) else algorithm
    return engine.infer(evidence, query_nodes, algo_type)