#!/usr/bin/env python3
"""
趋势分析模块单元测试
"""

import json
import os
import tempfile
import shutil
from datetime import datetime, timedelta
from pathlib import Path

import pytest

# 确保src在路径中
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from trend_analysis import (
    TrendAnalyzer,
    TrendAnalysisError,
    extract_root_cause_sequence,
    compute_trend_metrics,
    analyze_department_trends,
    generate_trend_html,
    parse_timestamp,
)
from history_tracker import HistoryTracker, InferenceRecord


class TestParseTimestamp:
    def test_parse_iso_format(self):
        ts = parse_timestamp("2026-04-17T10:30:00")
        assert isinstance(ts, datetime)
        assert ts.year == 2026
        assert ts.month == 4
        assert ts.day == 17

    def test_parse_datetime_object(self):
        dt = datetime(2026, 4, 17, 10, 30, 0)
        ts = parse_timestamp(dt)
        assert ts == dt


class TestExtractRootCauseSequence:
    def test_empty_records(self):
        result = extract_root_cause_sequence([])
        assert result == []

    def test_filter_by_department(self):
        records = [
            self._make_record("2026-04-17T10:00:00", dept="内科"),
            self._make_record("2026-04-17T11:00:00", dept="外科"),
            self._make_record("2026-04-17T12:00:00", dept="内科"),
        ]
        result = extract_root_cause_sequence(records, department="内科")
        assert len(result) == 2
        for r in result:
            assert r['department'] == "内科"

    def test_filter_by_anomaly_type(self):
        records = [
            self._make_record("2026-04-17T10:00:00", anomalies={"infection_rate": "HIGH"}),
            self._make_record("2026-04-17T11:00:00", anomalies={"surgery_complication": "HIGH"}),
        ]
        result = extract_root_cause_sequence(records, anomaly_type="infection_rate")
        assert len(result) == 1

    def _make_record(self, timestamp, dept=None, anomalies=None):
        record = InferenceRecord(
            record_id="test_001",
            timestamp=timestamp,
            data_file="test.csv",
            dag_config=None,
            dag_template="infection",
            department=dept,
            anomalies=anomalies or {},
            algorithm="variable_elimination",
            root_causes=[
                {"node_id": "hand_hygiene", "probability": 0.8, "most_likely_state": "LOW"}
            ],
            summary="test",
            output_dir="output"
        )
        return record


class TestComputeTrendMetrics:
    def test_insufficient_data(self):
        result = compute_trend_metrics([], "hand_hygiene")
        assert result['data_points'] == 0
        assert result['trend'] == 'insufficient_data'

    def test_single_data_point(self):
        sequence = [
            {
                'timestamp': '2026-04-17T10:00:00',
                'record_id': 'test_001',
                'department': '内科',
                'anomalies': {'infection_rate': 'HIGH'},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.7, 'most_likely_state': 'LOW'}
                ]
            }
        ]
        result = compute_trend_metrics(sequence, "hand_hygiene")
        assert result['data_points'] == 1
        assert result['first_value'] == 0.7
        assert result['last_value'] == 0.7
        assert result['trend'] == 'insufficient_data'

    def test_increasing_trend(self):
        sequence = [
            {
                'timestamp': f'2026-04-17T{10 + i}:00:00',
                'record_id': f'test_{i:03d}',
                'department': '内科',
                'anomalies': {},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.3 + i * 0.1, 'most_likely_state': 'LOW'}
                ]
            }
            for i in range(5)
        ]
        result = compute_trend_metrics(sequence, "hand_hygiene")
        assert result['data_points'] == 5
        assert result['trend'] == 'increasing'
        assert result['first_value'] == pytest.approx(0.3, rel=0.01)
        assert result['last_value'] == pytest.approx(0.7, rel=0.01)

    def test_decreasing_trend(self):
        sequence = [
            {
                'timestamp': f'2026-04-17T{10 + i}:00:00',
                'record_id': f'test_{i:03d}',
                'department': '内科',
                'anomalies': {},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.7 - i * 0.1, 'most_likely_state': 'LOW'}
                ]
            }
            for i in range(5)
        ]
        result = compute_trend_metrics(sequence, "hand_hygiene")
        assert result['data_points'] == 5
        assert result['trend'] == 'decreasing'

    def test_stable_trend(self):
        sequence = [
            {
                'timestamp': f'2026-04-17T{10 + i}:00:00',
                'record_id': f'test_{i:03d}',
                'department': '内科',
                'anomalies': {},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.5, 'most_likely_state': 'LOW'}
                ]
            }
            for i in range(5)
        ]
        result = compute_trend_metrics(sequence, "hand_hygiene")
        assert result['data_points'] == 5
        assert result['trend'] == 'stable'
        assert result['avg_probability'] == pytest.approx(0.5, rel=0.01)


class TestAnalyzeDepartmentTrends:
    def test_analyze_multiple_nodes(self):
        sequence = [
            {
                'timestamp': f'2026-04-17T{10 + i}:00:00',
                'record_id': f'test_{i:03d}',
                'department': '内科',
                'anomalies': {},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.3 + i * 0.1, 'most_likely_state': 'LOW'},
                    {'node_id': 'catheter_use', 'probability': 0.6 - i * 0.05, 'most_likely_state': 'HIGH'},
                ]
            }
            for i in range(5)
        ]
        result = analyze_department_trends(sequence)
        assert 'hand_hygiene' in result
        assert 'catheter_use' in result
        assert result['hand_hygiene']['trend'] == 'increasing'
        assert result['catheter_use']['trend'] == 'decreasing'


class TestGenerateTrendHtml:
    def test_generate_html_with_data(self):
        sequence = [
            {
                'timestamp': '2026-04-17T10:00:00',
                'record_id': 'test_001',
                'department': '内科',
                'anomalies': {'infection_rate': 'HIGH'},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.7, 'most_likely_state': 'LOW'}
                ]
            },
            {
                'timestamp': '2026-04-17T11:00:00',
                'record_id': 'test_002',
                'department': '内科',
                'anomalies': {'infection_rate': 'HIGH'},
                'root_causes': [
                    {'node_id': 'hand_hygiene', 'probability': 0.8, 'most_likely_state': 'LOW'}
                ]
            }
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            html = generate_trend_html(sequence, department="内科", anomaly_type="infection_rate", output_path=output_path)

            assert os.path.exists(output_path)
            assert '<html' in html
            assert '根因追溯趋势分析报告' in html
            assert 'hand_hygiene' in html
            assert '统计摘要' in html

    def test_generate_html_no_data(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            html = generate_trend_html([], output_path=output_path)

            assert os.path.exists(output_path)
            assert '暂无历史数据可供分析' in html


class TestTrendAnalyzer:
    def setup_method(self):
        self.temp_dir = tempfile.mkdtemp()
        self.tracker = HistoryTracker(os.path.join(self.temp_dir, 'history'))

        # 创建一些测试历史记录
        for i in range(5):
            self.tracker.save(
                data_file=f"data_{i}.csv",
                anomalies={"infection_rate": "HIGH"} if i % 2 == 0 else {"surgery_complication": "HIGH"},
                root_causes=[
                    {"node_id": "hand_hygiene", "probability": 0.3 + i * 0.1, "most_likely_state": "LOW"},
                    {"node_id": "catheter_use", "probability": 0.6 - i * 0.05, "most_likely_state": "HIGH"},
                ],
                summary=f"test summary {i}",
                output_dir=f"output_{i}",
                dag_template="infection",
                department="内科" if i % 2 == 0 else "外科",
                algorithm="variable_elimination"
            )

    def teardown_method(self):
        shutil.rmtree(self.temp_dir)

    def test_analyze_with_data(self):
        analyzer = TrendAnalyzer(os.path.join(self.temp_dir, 'history'))

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            result = analyzer.analyze(output_path=output_path)

            assert result['success'] is True
            assert result['record_count'] == 5
            assert len(result['node_trends']) > 0
            assert os.path.exists(output_path)

    def test_analyze_with_department_filter(self):
        analyzer = TrendAnalyzer(os.path.join(self.temp_dir, 'history'))

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            result = analyzer.analyze(department="内科", output_path=output_path)

            assert result['success'] is True
            assert result['record_count'] == 3  # 3条内科记录
            assert result['department'] == "内科"

    def test_analyze_with_anomaly_type_filter(self):
        analyzer = TrendAnalyzer(os.path.join(self.temp_dir, 'history'))

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            result = analyzer.analyze(anomaly_type="infection_rate", output_path=output_path)

            assert result['success'] is True
            assert result['record_count'] == 3  # 3条infection_rate记录

    def test_analyze_no_matching_records(self):
        analyzer = TrendAnalyzer(os.path.join(self.temp_dir, 'history'))

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'trend_report.html')
            result = analyzer.analyze(department="不存在的科室", output_path=output_path)

            assert result['success'] is False
            assert 'No records match' in result['error']

    def test_analyze_no_records(self):
        empty_dir = tempfile.mkdtemp()
        try:
            analyzer = TrendAnalyzer(os.path.join(empty_dir, 'history'))
            result = analyzer.analyze()

            assert result['success'] is False
            assert 'No history records' in result['error']
        finally:
            shutil.rmtree(empty_dir)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])