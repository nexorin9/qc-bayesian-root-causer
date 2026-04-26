#!/usr/bin/env python3
"""
报告生成器单元测试
"""

import os
import sys
import csv
import tempfile
import shutil
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from report_generator import ReportGenerator, ReportGenerationError
from root_cause_ranker import RootCauseItem


class MockInferenceResult:
    """推断结果模拟"""
    def __init__(self):
        self.observed_evidence = {'infection_rate': 'HIGH'}
        self.root_cause_posteriors = {}


class TestReportGenerator:
    """报告生成器测试"""

    @pytest.fixture
    def temp_output_dir(self):
        """创建临时输出目录"""
        temp_dir = tempfile.mkdtemp()
        yield temp_dir
        shutil.rmtree(temp_dir, ignore_errors=True)

    @pytest.fixture
    def sample_root_causes(self):
        """创建示例根因列表"""
        return [
            RootCauseItem(
                node_id='hand_hygiene',
                most_likely_state='LOW',
                probability=0.45,
                all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.45, 'NORMAL': 0.25},
                description='手卫生依从性',
                causal_path=['hand_hygiene', 'cross_infection', 'infection_rate']
            ),
            RootCauseItem(
                node_id='device_disinfection',
                most_likely_state='MEDIUM',
                probability=0.30,
                all_states={'HIGH': 0.2, 'MEDIUM': 0.30, 'LOW': 0.3, 'NORMAL': 0.2},
                description='设备消毒合格率',
                causal_path=['device_disinfection', 'cross_infection', 'infection_rate']
            ),
            RootCauseItem(
                node_id='antibiotic_use',
                most_likely_state='HIGH',
                probability=0.25,
                all_states={'HIGH': 0.25, 'MEDIUM': 0.35, 'LOW': 0.25, 'NORMAL': 0.15},
                description='抗菌药物使用强度',
                causal_path=['antibiotic_use', 'infection_rate']
            ),
        ]

    def test_csv_report_generation(self, temp_output_dir, sample_root_causes):
        """测试CSV报告生成"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {'infection_rate': 'HIGH'}

        csv_path = generator.generate_csv_report(
            sample_root_causes, observed_evidence
        )

        assert os.path.exists(csv_path)
        assert csv_path.endswith('.csv')

        # 验证CSV内容（用csv模块正确解析多行字段）
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            assert len(rows) == 3  # 3 root causes
            assert rows[0]['node_id'] == 'hand_hygiene'
            assert '45.00%' in rows[0]['probability_pct']

    def test_summary_csv_generation(self, temp_output_dir, sample_root_causes):
        """测试汇总CSV生成"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {'infection_rate': 'HIGH'}

        summary_path = generator.generate_summary_csv(
            sample_root_causes, observed_evidence
        )

        assert os.path.exists(summary_path)
        assert summary_path.endswith('.csv')

        # 验证汇总内容
        with open(summary_path, 'r', encoding='utf-8-sig') as f:
            content = f.read()
            assert '质控异常贝叶斯根因分析' in content
            assert '手卫生依从性' in content

    def test_html_report_generation(self, temp_output_dir, sample_root_causes):
        """测试HTML报告生成"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {'infection_rate': 'HIGH'}
        inference_result = MockInferenceResult()

        html_path = generator.generate_html_report(
            sample_root_causes, observed_evidence, inference_result
        )

        assert os.path.exists(html_path)
        assert html_path.endswith('.html')

        # 验证HTML内容
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert '<html' in content
            assert '质控异常根因分析仪表盘' in content
            assert 'hand_hygiene' in content
            assert '45.0%' in content or '45.1%' in content

    def test_full_report_generation(self, temp_output_dir, sample_root_causes):
        """测试完整报告包生成"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {'infection_rate': 'HIGH'}

        reports = generator.generate_full_report(
            sample_root_causes, observed_evidence, prefix="test"
        )

        assert 'csv_detail' in reports
        assert 'csv_summary' in reports
        assert 'html_report' in reports

        assert os.path.exists(reports['csv_detail'])
        assert os.path.exists(reports['csv_summary'])
        assert os.path.exists(reports['html_report'])

    def test_empty_root_causes(self, temp_output_dir):
        """测试空根因列表"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {}

        html_path = generator.generate_html_report(
            [], observed_evidence
        )

        assert os.path.exists(html_path)
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert '0' in content  # 0 candidates

    def test_custom_filename(self, temp_output_dir, sample_root_causes):
        """测试自定义文件名"""
        generator = ReportGenerator(output_dir=temp_output_dir)
        observed_evidence = {'infection_rate': 'HIGH'}

        csv_path = generator.generate_csv_report(
            sample_root_causes, observed_evidence,
            filename="custom_name.csv"
        )

        assert 'custom_name.csv' in csv_path

    def test_output_dir_creation(self, temp_output_dir):
        """测试输出目录自动创建"""
        new_output_dir = os.path.join(temp_output_dir, 'nested', 'output')
        generator = ReportGenerator(output_dir=new_output_dir)

        assert os.path.exists(new_output_dir)


class TestSparklineEdgeCases:
    """迷你趋势图边界情况测试"""

    def test_sparkline_empty_history(self):
        """测试空历史数据"""
        temp_dir = tempfile.mkdtemp()
        generator = ReportGenerator(output_dir=temp_dir)
        result = generator._generate_sparkline([])
        assert result == ""
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_sparkline_single_point(self):
        """测试单点历史数据"""
        temp_dir = tempfile.mkdtemp()
        generator = ReportGenerator(output_dir=temp_dir)
        result = generator._generate_sparkline([{'date': '2026-01', 'value': 0.5}])
        assert result == ""
        shutil.rmtree(temp_dir, ignore_errors=True)

    def test_sparkline_identical_values(self):
        """测试所有值相同的情况"""
        temp_dir = tempfile.mkdtemp()
        generator = ReportGenerator(output_dir=temp_dir)
        history = [
            {'date': '2026-01', 'value': 0.5},
            {'date': '2026-02', 'value': 0.5},
            {'date': '2026-03', 'value': 0.5},
        ]
        result = generator._generate_sparkline(history)
        # 所有值相同时，val_range=0.1，不应报错
        assert isinstance(result, str)
        shutil.rmtree(temp_dir, ignore_errors=True)


class TestFullReportWithHistory:
    """带历史数据的完整报告测试"""

    def test_full_report_with_historical_data(self):
        """测试带历史数据的完整报告"""
        temp_dir = tempfile.mkdtemp()
        try:
            generator = ReportGenerator(output_dir=temp_dir)
            observed_evidence = {'infection_rate': 'HIGH'}
            root_causes = [
                RootCauseItem(
                    node_id='hand_hygiene',
                    most_likely_state='LOW',
                    probability=0.45,
                    all_states={'HIGH': 0.1, 'MEDIUM': 0.2, 'LOW': 0.45, 'NORMAL': 0.25},
                    description='手卫生依从性',
                    causal_path=['hand_hygiene', 'cross_infection', 'infection_rate']
                ),
            ]
            historical_data = [
                {'node_id': 'hand_hygiene', 'date': '2026-01', 'value': 0.6},
                {'node_id': 'hand_hygiene', 'date': '2026-02', 'value': 0.5},
                {'node_id': 'hand_hygiene', 'date': '2026-03', 'value': 0.4},
            ]
            reports = generator.generate_full_report(
                root_causes, observed_evidence,
                historical_data=historical_data
            )
            assert 'html_report' in reports
            assert os.path.exists(reports['html_report'])
        finally:
            shutil.rmtree(temp_dir, ignore_errors=True)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])