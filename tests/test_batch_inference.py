#!/usr/bin/env python3
"""
批量推断模块测试
"""

import sys
import os
import pytest
from pathlib import Path

# 添加src目录到路径
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))

from src.batch_inference import (
    BatchInferenceEngine,
    DepartmentResult,
    BatchInferenceError
)
from src.dag_model import QCIndicatorDAG
from src.cpd_builder import CPDBuilder
from src.data_loader import load_data


class TestBatchInference:
    """批量推断引擎测试类"""

    @pytest.fixture
    def data_path(self):
        """测试数据路径"""
        return str(src_path / "data" / "infection_synthetic.csv")

    @pytest.fixture
    def dag_config_path(self):
        """DAG配置文件路径"""
        return str(src_path / "data" / "example_dag_infection.yaml")

    @pytest.fixture
    def batch_engine(self, dag_config_path, data_path):
        """批量推断引擎实例"""
        dag = QCIndicatorDAG.from_yaml(dag_config_path)
        data = load_data(data_path)
        builder = CPDBuilder(dag)
        cpds = builder.build_all_cpds(data, method='discrete')

        engine = BatchInferenceEngine(
            dag=dag,
            cpds=cpds,
            department_column='department'
        )
        return engine

    def test_engine_initialization(self, batch_engine):
        """测试引擎初始化"""
        assert batch_engine is not None
        assert batch_engine.department_column == 'department'
        assert len(batch_engine.root_cause_nodes) > 0

    def test_run_batch(self, batch_engine, data_path):
        """测试批量推断运行"""
        data = load_data(data_path)
        results = batch_engine.run_batch(data)

        assert len(results) > 0
        assert '内科' in results or '外科' in results

        # 检查结果结构
        for dept, result in results.items():
            assert isinstance(result, DepartmentResult)
            assert result.department == dept
            assert len(result.root_causes) > 0
            assert len(result.top3_root_causes) <= 3
            assert len(result.top3_root_causes) > 0

    def test_anomaly_detection(self, batch_engine, data_path):
        """测试异常检测功能"""
        data = load_data(data_path)
        dept_data = data[data['department'] == data['department'].iloc[0]]

        anomalies = batch_engine._detect_anomaly_for_department(dept_data)

        # 应该检测到一些异常
        assert isinstance(anomalies, dict)

    def test_single_department_inference(self, batch_engine, data_path):
        """测试单个科室推断"""
        data = load_data(data_path)
        departments = data['department'].unique()
        dept = departments[0]
        dept_data = data[data['department'] == dept]

        result = batch_engine._run_single_department_inference(dept, dept_data)

        assert result.department == dept
        assert len(result.root_causes) > 0
        assert len(result.top3_root_causes) > 0

    def test_department_result_to_dict(self, batch_engine, data_path):
        """测试DepartmentResult序列化"""
        data = load_data(data_path)
        departments = data['department'].unique()
        dept = departments[0]
        dept_data = data[data['department'] == dept]

        result = batch_engine._run_single_department_inference(dept, dept_data)
        result_dict = result.to_dict()

        assert result_dict['department'] == dept
        assert 'top3_root_causes' in result_dict
        assert 'all_root_causes' in result_dict
        assert len(result_dict['top3_root_causes']) <= 3

    def test_generate_csv_summary(self, batch_engine, data_path, tmp_path):
        """测试CSV总表生成"""
        data = load_data(data_path)
        batch_engine.run_batch(data)

        csv_path = batch_engine.generate_csv_summary(
            output_dir=str(tmp_path),
            filename="test_summary.csv"
        )

        assert Path(csv_path).exists()

        # 验证CSV内容
        import csv
        with open(csv_path, 'r', encoding='utf-8-sig') as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            assert len(rows) > 0

            # 检查列
            assert 'department' in reader.fieldnames
            assert 'rank' in reader.fieldnames
            assert 'node_id' in reader.fieldnames
            assert 'probability' in reader.fieldnames

    def test_generate_department_csv(self, batch_engine, data_path, tmp_path):
        """测试单科室CSV生成"""
        data = load_data(data_path)
        batch_engine.run_batch(data)

        departments = list(batch_engine.department_results.keys())
        dept = departments[0]

        csv_path = batch_engine.generate_department_csv(
            department=dept,
            output_dir=str(tmp_path)
        )

        assert Path(csv_path).exists()

    def test_generate_html_dashboard(self, batch_engine, data_path, tmp_path):
        """测试HTML大屏生成"""
        data = load_data(data_path)
        batch_engine.run_batch(data)

        html_path = batch_engine.generate_html_dashboard(
            output_dir=str(tmp_path),
            filename="test_dashboard.html"
        )

        assert Path(html_path).exists()

        # 验证HTML内容包含关键元素
        with open(html_path, 'r', encoding='utf-8') as f:
            content = f.read()
            assert '质控异常批量分析大屏' in content
            assert 'TOP3根因' in content
            assert len(batch_engine.department_results) > 0

            # 检查科室卡片
            for dept in batch_engine.department_results.keys():
                assert dept in content

    def test_generate_all_reports(self, batch_engine, data_path, tmp_path):
        """测试生成所有报告"""
        data = load_data(data_path)
        batch_engine.run_batch(data)

        reports = batch_engine.generate_all_reports(output_dir=str(tmp_path))

        assert 'csv_summary' in reports
        assert 'html_dashboard' in reports

        # 检查文件存在
        assert Path(reports['csv_summary']).exists()
        assert Path(reports['html_dashboard']).exists()

        # 检查各科室CSV
        for dept in batch_engine.department_results.keys():
            key = f'dept_{dept}'
            assert key in reports
            assert Path(reports[key]).exists()

    def test_missing_department_column(self, dag_config_path, data_path):
        """测试缺少科室列时的错误处理"""
        dag = QCIndicatorDAG.from_yaml(dag_config_path)
        data = load_data(data_path)
        builder = CPDBuilder(dag)
        cpds = builder.build_all_cpds(data, method='discrete')

        engine = BatchInferenceEngine(
            dag=dag,
            cpds=cpds,
            department_column='non_existent_column'
        )

        with pytest.raises(BatchInferenceError):
            engine.run_batch(data)

    def test_custom_evidence_map(self, batch_engine, data_path):
        """测试自定义证据映射"""
        data = load_data(data_path)

        # 为每个科室指定证据
        evidence_map = {}
        for dept in data['department'].unique()[:2]:
            evidence_map[dept] = {'infection_rate': 'HIGH'}

        results = batch_engine.run_batch(data, evidence_map=evidence_map)

        assert len(results) > 0

    def test_empty_department_result(self, batch_engine):
        """测试空科室数据处理"""
        import pandas as pd

        # 创建空DataFrame
        empty_df = pd.DataFrame(columns=['department', 'infection_rate'])

        results = batch_engine.run_batch(empty_df)
        # 空数据应返回0个科室结果
        assert len(results) == 0

    def test_parallel_department_processing(self, batch_engine, data_path):
        """测试科室并行处理"""
        data = load_data(data_path)

        # 使用多线程
        batch_engine.max_workers = 2
        results = batch_engine.run_batch(data)

        assert len(results) > 0

    def test_department_result_consistency(self, batch_engine, data_path):
        """测试结果一致性（同一科室多次推断结果应一致）"""
        data = load_data(data_path)
        departments = data['department'].unique()
        dept = departments[0]
        dept_data = data[data['department'] == dept]

        result1 = batch_engine._run_single_department_inference(dept, dept_data)
        result2 = batch_engine._run_single_department_inference(dept, dept_data)

        # 结果应该一致
        assert result1.department == result2.department
        assert len(result1.root_causes) == len(result2.root_causes)

        # TOP1根因应该相同
        assert result1.top3_root_causes[0][0] == result2.top3_root_causes[0][0]


if __name__ == '__main__':
    pytest.main([__file__, '-v'])