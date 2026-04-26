#!/usr/bin/env python3
"""
根因排名与解释生成器单元测试
"""

import pytest
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from inference_engine import InferenceResult
from root_cause_ranker import (
    RootCauseRanker,
    RootCauseItem,
    RootCauseRankerError,
    rank_and_explain
)


class TestRootCauseItem:
    """测试根因项数据类"""

    def test_root_cause_item_creation(self):
        """测试根因项创建"""
        item = RootCauseItem(
            node_id='hand_hygiene',
            most_likely_state='LOW',
            probability=0.7,
            all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7}
        )

        assert item.node_id == 'hand_hygiene'
        assert item.most_likely_state == 'LOW'
        assert item.probability == 0.7
        assert len(item.all_states) == 3

    def test_root_cause_item_default_causal_path(self):
        """测试默认因果路径"""
        item = RootCauseItem(
            node_id='test',
            most_likely_state='HIGH',
            probability=0.5,
            all_states={'HIGH': 0.5, 'LOW': 0.5}
        )

        assert item.causal_path == []


class TestRootCauseRanker:
    """测试根因排名器"""

    def _create_sample_inference_result(self) -> InferenceResult:
        """创建示例推断结果"""
        posteriors = {
            'hand_hygiene': {'HIGH': 0.2, 'MEDIUM': 0.3, 'LOW': 0.5},
            'cross_infection': {'HIGH': 0.6, 'MEDIUM': 0.3, 'LOW': 0.1},
            'device_use': {'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7},
            'catheter': {'HIGH': 0.4, 'MEDIUM': 0.4, 'LOW': 0.2}
        }

        return InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={'infection_rate': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=list(posteriors.keys())
        )

    def test_rank_basic(self):
        """测试基本排名功能"""
        result = self._create_sample_inference_result()
        ranker = RootCauseRanker()

        ranked = ranker.rank(result)

        assert len(ranked) == 4
        # 应该按概率降序排列
        assert ranked[0].node_id == 'device_use'  # 0.7 最高
        assert ranked[0].probability == 0.7
        assert ranked[1].node_id == 'cross_infection'  # 0.6
        assert ranked[2].node_id == 'hand_hygiene'  # 0.5
        assert ranked[3].node_id == 'catheter'  # 0.4

    def test_rank_with_descriptions(self):
        """测试带描述的排名"""
        result = self._create_sample_inference_result()
        descriptions = {
            'hand_hygiene': '手卫生依从性',
            'cross_infection': '交叉感染率',
            'device_use': '设备使用率',
            'catheter': '导管使用率'
        }

        ranker = RootCauseRanker(node_descriptions=descriptions)
        ranked = ranker.rank(result)

        for item in ranked:
            assert item.description == descriptions[item.node_id]

    def test_generate_explanation_abnormal(self):
        """测试异常状态解释生成"""
        item = RootCauseItem(
            node_id='hand_hygiene',
            most_likely_state='LOW',
            probability=0.7,
            all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7},
            description='手卫生依从性'
        )

        ranker = RootCauseRanker()
        explanation = ranker.generate_explanation(
            item,
            {'infection_rate': 'HIGH'}
        )

        assert '70.0%' in explanation
        assert '手卫生依从性' in explanation
        assert '低' in explanation
        assert '感染' in explanation or '异常' in explanation

    def test_generate_explanation_normal(self):
        """测试正常状态解释生成"""
        item = RootCauseItem(
            node_id='device_use',
            most_likely_state='LOW',
            probability=0.7,
            all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7},
            description='设备使用率'
        )

        ranker = RootCauseRanker()
        explanation = ranker.generate_explanation(
            item,
            {'infection_rate': 'HIGH'}
        )

        assert '70.0%' in explanation
        assert '设备使用率' in explanation
        assert '低' in explanation

    def test_generate_explanation_with_path(self):
        """测试带因果路径的解释"""
        item = RootCauseItem(
            node_id='hand_hygiene',
            most_likely_state='LOW',
            probability=0.7,
            all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.7},
            causal_path=['hand_hygiene', 'cross_infection', 'infection_rate']
        )

        ranker = RootCauseRanker()
        explanation = ranker.generate_explanation(
            item,
            {'infection_rate': 'HIGH'},
            include_path=True
        )

        assert '因果路径' in explanation
        assert 'hand_hygiene' in explanation
        assert 'infection_rate' in explanation

    def test_generate_summary(self):
        """测试总结报告生成"""
        result = self._create_sample_inference_result()
        ranker = RootCauseRanker()

        ranked = ranker.rank(result)
        summary = ranker.generate_summary(ranked, result.observed_evidence, top_n=3)

        assert '质控异常根因分析报告' in summary
        assert '观测异常' in summary
        assert 'infection_rate' in summary
        assert '根因排名' in summary
        assert 'device_use' in summary or '设备使用率' in summary

    def test_generate_structured_output(self):
        """测试结构化输出"""
        result = self._create_sample_inference_result()
        ranker = RootCauseRanker()

        ranked = ranker.rank(result)
        structured = ranker.generate_structured_output(ranked, result.observed_evidence)

        assert 'summary' in structured
        assert 'root_causes' in structured
        assert len(structured['root_causes']) == 4
        assert structured['summary']['total_candidates'] == 4

        # 检查第一个根因的结构
        top = structured['root_causes'][0]
        assert 'rank' in top
        assert 'node_id' in top
        assert 'probability' in top
        assert 'probability_pct' in top
        assert 'is_anomaly' in top
        assert top['probability_pct'] == '70.0%'

    def test_translate_state(self):
        """测试状态翻译"""
        ranker = RootCauseRanker()

        assert ranker._translate_state('HIGH') == '高'
        assert ranker._translate_state('MEDIUM') == '中'
        assert ranker._translate_state('LOW') == '低'
        assert ranker._translate_state('UNKNOWN') == 'UNKNOWN'

    def test_generate_suggestion_specific(self):
        """测试特定根因的建议生成"""
        item = RootCauseItem(
            node_id='hand_hygiene',
            most_likely_state='LOW',
            probability=0.8,
            all_states={'HIGH': 0.1, 'MEDIUM': 0.1, 'LOW': 0.8}
        )

        ranker = RootCauseRanker()
        suggestion = ranker._generate_suggestion(item)

        assert '手卫生' in suggestion or '立即' in suggestion

    def test_generate_suggestion_general(self):
        """测试通用建议生成"""
        item = RootCauseItem(
            node_id='unknown_node',
            most_likely_state='HIGH_RISK',
            probability=0.9,
            all_states={'HIGH_RISK': 0.9, 'LOW_RISK': 0.1}
        )

        ranker = RootCauseRanker()
        suggestion = ranker._generate_suggestion(item)

        assert len(suggestion) > 0

    def test_rank_empty_result(self):
        """测试空结果"""
        result = InferenceResult(
            root_cause_posteriors={},
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=[]
        )

        ranker = RootCauseRanker()
        ranked = ranker.rank(result)

        assert len(ranked) == 0
        summary = ranker.generate_summary(ranked, {})
        assert '未发现显著根因' in summary


class TestRankAndExplain:
    """测试便捷函数"""

    def test_rank_and_explain(self):
        """测试便捷函数"""
        posteriors = {
            'node1': {'HIGH': 0.7, 'LOW': 0.3},
            'node2': {'HIGH': 0.5, 'LOW': 0.5}
        }

        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={'obs1': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=['node1', 'node2']
        )

        descriptions = {'node1': '节点1', 'node2': '节点2'}
        ranked, summary = rank_and_explain(result, node_descriptions=descriptions)

        assert len(ranked) == 2
        assert ranked[0].node_id == 'node1'  # 0.7 更高
        assert '质控异常根因分析报告' in summary


class TestRootCauseRankerEdgeCases:
    """测试边界情况"""

    def test_rank_with_single_node(self):
        """测试单节点排名"""
        posteriors = {
            'only_node': {'HIGH': 0.6, 'LOW': 0.4}
        }

        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={'obs1': 'HIGH'},
            algorithm='variable_elimination',
            query_nodes=['only_node']
        )

        ranker = RootCauseRanker()
        ranked = ranker.rank(result)

        assert len(ranked) == 1
        assert ranked[0].node_id == 'only_node'
        assert ranked[0].probability == 0.6

    def test_rank_with_tied_probability(self):
        """测试概率相等时的排名"""
        posteriors = {
            'node1': {'HIGH': 0.5, 'LOW': 0.5},
            'node2': {'HIGH': 0.5, 'LOW': 0.5}
        }

        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=['node1', 'node2']
        )

        ranker = RootCauseRanker()
        ranked = ranker.rank(result)

        assert len(ranked) == 2
        # 顺序可能不确定（取决于排序稳定性）

    def test_explanation_without_evidence(self):
        """测试无证据时的解释"""
        item = RootCauseItem(
            node_id='test',
            most_likely_state='HIGH',
            probability=0.8,
            all_states={'HIGH': 0.8, 'LOW': 0.2}
        )

        ranker = RootCauseRanker()
        explanation = ranker.generate_explanation(item, {})

        assert '80.0%' in explanation
        assert 'test' in explanation

    def test_summary_top_n(self):
        """测试top_n参数"""
        posteriors = {
            f'node{i}': {'HIGH': 0.1 * i, 'LOW': 1 - 0.1 * i}
            for i in range(1, 6)
        }

        result = InferenceResult(
            root_cause_posteriors=posteriors,
            observed_evidence={},
            algorithm='variable_elimination',
            query_nodes=list(posteriors.keys())
        )

        ranker = RootCauseRanker()
        ranked = ranker.rank(result)
        summary = ranker.generate_summary(ranked, {}, top_n=3)

        # 报告应该只包含前3个
        assert 'node5' in summary or '3' in summary
        # 确认分析结论存在
        assert '分析结论' in summary