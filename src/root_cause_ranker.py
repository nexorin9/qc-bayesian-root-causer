#!/usr/bin/env python3
"""
根因排名与解释生成器模块
根据推断结果输出根因后验概率排名，生成结构化解释文本
"""

from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass

from src.inference_engine import InferenceResult


@dataclass
class RootCauseItem:
    """根因项"""
    node_id: str
    most_likely_state: str
    probability: float
    all_states: Dict[str, float]
    description: str = ""
    causal_path: List[str] = None

    def __post_init__(self):
        if self.causal_path is None:
            self.causal_path = []


class RootCauseRankerError(Exception):
    """根因排名器异常"""
    pass


class RootCauseRanker:
    """
    根因排名器

    根据贝叶斯推断结果对根因进行排名，
    生成结构化解释文本
    """

    # 状态中文映射
    STATE_LABELS = {
        'HIGH': '高',
        'MEDIUM': '中',
        'LOW': '低',
        'HIGH_RISK': '高风险',
        'LOW_RISK': '低风险',
        'NORMAL': '正常',
        'ABNORMAL': '异常',
        'YES': '是',
        'NO': '否',
        'TRUE': '真',
        'FALSE': '假',
    }

    # 状态严重性排序（用于判断是否为异常状态）
    SEVERITY_ORDER = ['LOW', 'MEDIUM', 'HIGH', 'HIGH_RISK', 'ABNORMAL', 'YES']
    NORMAL_STATES = ['LOW', 'MEDIUM', 'NORMAL', 'LOW_RISK', 'NO', 'FALSE']

    def __init__(
        self,
        dag=None,
        node_descriptions: Optional[Dict[str, str]] = None,
        use_mock_llm: bool = False
    ):
        """
        初始化根因排名器

        Args:
            dag: 因果DAG对象（用于获取节点信息和因果路径）
            node_descriptions: 节点描述字典 {节点ID: 描述}
            use_mock_llm: 是否使用mock LLM生成解释（默认使用模板填充）
        """
        self.dag = dag
        self.node_descriptions = node_descriptions or {}
        self.use_mock_llm = use_mock_llm

    def rank(self, inference_result: InferenceResult) -> List[RootCauseItem]:
        """
        对根因进行排名

        Args:
            inference_result: 贝叶斯推断结果

        Returns:
            根因列表，按后验概率降序排列
        """
        ranking = inference_result.get_root_cause_ranking()

        items = []
        for node_id, most_likely_state, probability in ranking:
            all_states = inference_result.root_cause_posteriors.get(node_id, {})
            description = self.node_descriptions.get(node_id, '')

            # 获取因果路径（如果DAG可用）
            causal_path = []
            if self.dag is not None:
                try:
                    observable_nodes = self.dag.get_observable_nodes()
                    for obs_node in observable_nodes:
                        path = self.dag.get_causal_path(node_id, obs_node)
                        if path:
                            causal_path = path
                            break
                except Exception:
                    pass

            item = RootCauseItem(
                node_id=node_id,
                most_likely_state=most_likely_state,
                probability=probability,
                all_states=all_states,
                description=description,
                causal_path=causal_path
            )
            items.append(item)

        return items

    def generate_explanation(
        self,
        root_cause: RootCauseItem,
        observed_evidence: Dict[str, str],
        include_path: bool = True
    ) -> str:
        """
        为单个根因生成解释文本

        Args:
            root_cause: 根因项
            observed_evidence: 观测到的证据
            include_path: 是否包含因果路径

        Returns:
            解释文本
        """
        node_id = root_cause.node_id
        state = root_cause.most_likely_state
        prob = root_cause.probability
        prob_pct = prob * 100

        state_label = self.STATE_LABELS.get(state, state)
        description = root_cause.description or node_id

        # 判断是否为异常状态
        is_abnormal = state not in self.NORMAL_STATES and state in self.SEVERITY_ORDER

        if is_abnormal:
            template = "【{prob_pct:.1f}%】{desc}({node})呈现{state_label}状态，是导致当前质控异常的重要根因"
        else:
            template = "【{prob_pct:.1f}%】{desc}({node})最可能处于{state_label}状态，对当前质控异常有一定影响"

        explanation = template.format(
            prob_pct=prob_pct,
            desc=description,
            node=node_id,
            state_label=state_label
        )

        # 添加因果路径信息
        if include_path and root_cause.causal_path:
            path_str = ' → '.join(root_cause.causal_path)
            explanation += f"\n  因果路径: {path_str}"

        # 添加证据关联
        if observed_evidence:
            evidence_str = ', '.join([f"{k}={v}" for k, v in observed_evidence.items()])
            explanation += f"\n  观测证据: {evidence_str}"

        return explanation

    def generate_summary(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str],
        top_n: int = 5
    ) -> str:
        """
        生成根因总结报告

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据
            top_n: 包含的根因数量

        Returns:
            总结报告文本
        """
        if not root_causes:
            return "未发现显著根因"

        top_causes = root_causes[:top_n]

        # 统计异常根因数量
        abnormal_count = sum(
            1 for rc in top_causes
            if rc.most_likely_state not in self.NORMAL_STATES
        )

        lines = []
        lines.append("=" * 50)
        lines.append("质控异常根因分析报告")
        lines.append("=" * 50)

        # 观测证据
        if observed_evidence:
            evidence_str = ', '.join([f"{k}={self._translate_state(v)}" for k, v in observed_evidence.items()])
            lines.append(f"\n【观测异常】{evidence_str}")

        # 根因排名
        lines.append(f"\n【根因排名】(共 {len(root_causes)} 个候选)")
        lines.append("-" * 50)

        for i, rc in enumerate(top_causes, 1):
            state_label = self._translate_state(rc.most_likely_state)
            prob_pct = rc.probability * 100

            is_abnormal = rc.most_likely_state not in self.NORMAL_STATES
            marker = "⚠️" if is_abnormal else "  "

            lines.append(
                f"{marker} {i}. {rc.description or rc.node_id} ({rc.node_id})"
            )
            lines.append(f"    状态: {state_label} | 后验概率: {prob_pct:.1f}%")

            # 显示其他状态概率
            other_states = [
                f"{self._translate_state(s)}:{p*100:.1f}%"
                for s, p in rc.all_states.items()
                if s != rc.most_likely_state
            ]
            if other_states:
                lines.append(f"    其他状态: {', '.join(other_states)}")

            if rc.causal_path and len(rc.causal_path) > 1:
                lines.append(f"    因果链: {' → '.join(rc.causal_path)}")

        lines.append("-" * 50)

        # 结论
        lines.append("\n【分析结论】")
        if abnormal_count > 0:
            lines.append(f"检测到 {abnormal_count} 个根因呈现异常状态，需重点关注。")
        else:
            lines.append("各根因状态基本正常，但组合效应可能导致质控异常。")

        # 建议
        lines.append("\n【建议措施】")
        for rc in top_causes[:3]:
            if rc.most_likely_state not in self.NORMAL_STATES:
                suggestion = self._generate_suggestion(rc)
                lines.append(f"- {rc.description or rc.node_id}: {suggestion}")

        lines.append("=" * 50)

        return '\n'.join(lines)

    def generate_structured_output(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str]
    ) -> Dict[str, Any]:
        """
        生成结构化输出（适合程序处理）

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据

        Returns:
            结构化字典
        """
        return {
            'summary': {
                'total_candidates': len(root_causes),
                'observed_evidence': observed_evidence,
                'top_anomaly_count': sum(
                    1 for rc in root_causes[:5]
                    if rc.most_likely_state not in self.NORMAL_STATES
                )
            },
            'root_causes': [
                {
                    'rank': i + 1,
                    'node_id': rc.node_id,
                    'description': rc.description or rc.node_id,
                    'most_likely_state': rc.most_likely_state,
                    'state_label': self._translate_state(rc.most_likely_state),
                    'probability': rc.probability,
                    'probability_pct': f"{rc.probability * 100:.1f}%",
                    'all_states': {
                        s: f"{p * 100:.1f}%" for s, p in rc.all_states.items()
                    },
                    'is_anomaly': rc.most_likely_state not in self.NORMAL_STATES,
                    'causal_path': rc.causal_path,
                    'explanation': self.generate_explanation(rc, observed_evidence)
                }
                for i, rc in enumerate(root_causes)
            ]
        }

    def _translate_state(self, state: str) -> str:
        """翻译状态为中文标签"""
        return self.STATE_LABELS.get(state, state)

    def _generate_suggestion(self, root_cause: RootCauseItem) -> str:
        """根据根因状态生成建议"""
        node_id = root_cause.node_id.lower()
        state = root_cause.most_likely_state

        # 基于节点ID的建议模板
        suggestions = {
            'hand_hygiene': {
                'HIGH': '手卫生依从性高，当前不太可能是主因',
                'MEDIUM': '建议加强手卫生培训与监督',
                'LOW': '立即开展手卫生依从性整改行动'
            },
            'cross_infection': {
                'HIGH': '交叉感染风险高，需排查传播途径',
                'MEDIUM': '加强环境消毒和接触隔离措施',
                'LOW': '交叉感染控制良好'
            },
            'device_use': {
                'HIGH': '设备使用率高，需检查设备清洁消毒',
                'MEDIUM': '关注设备使用规范执行情况',
                'LOW': '设备使用规范'
            },
            'catheter': {
                'HIGH': '导管使用率异常升高，加强导管护理',
                'MEDIUM': '评估导管留置必要性',
                'LOW': '导管使用控制良好'
            },
            'antibiotic': {
                'HIGH': '抗菌药物使用强度高，需审查用药合理性',
                'MEDIUM': '关注抗菌药物使用时机和品种',
                'LOW': '抗菌药物使用基本合理'
            }
        }

        # 通用建议
        general_suggestions = {
            'HIGH': '该指标处于高位，需密切关注',
            'MEDIUM': '该指标处于中等水平，建议持续监测',
            'LOW': '该指标处于正常范围',
            'HIGH_RISK': '该指标显示高风险状态，需立即干预',
            'ABNORMAL': '该指标异常，需排查原因'
        }

        # 尝试基于节点ID的建议
        for key, state_suggestions in suggestions.items():
            if key in node_id:
                return state_suggestions.get(state, general_suggestions.get(state, '建议进一步评估'))

        # 使用通用建议
        return general_suggestions.get(state, '建议进一步评估该根因')


def rank_and_explain(
    inference_result: InferenceResult,
    dag=None,
    node_descriptions: Optional[Dict[str, str]] = None
) -> Tuple[List[RootCauseItem], str]:
    """
    便捷函数：排名并生成解释

    Args:
        inference_result: 推断结果
        dag: 因果DAG
        node_descriptions: 节点描述

    Returns:
        (根因列表, 总结报告)
    """
    ranker = RootCauseRanker(dag=dag, node_descriptions=node_descriptions)
    root_causes = ranker.rank(inference_result)
    summary = ranker.generate_summary(root_causes, inference_result.observed_evidence)
    return root_causes, summary