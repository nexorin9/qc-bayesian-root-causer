#!/usr/bin/env python3
"""
历史记录追踪器单元测试
"""

import pytest
import json
import os
import tempfile
import shutil
from pathlib import Path

from src.history_tracker import (
    HistoryTracker,
    InferenceRecord,
    save_inference_history,
    query_inference_history
)


class TestInferenceRecord:
    """InferenceRecord 数据类测试"""

    def test_to_dict(self):
        record = InferenceRecord(
            record_id="inf_20260417_120000",
            timestamp="2026-04-17T12:00:00",
            data_file="data/test.csv",
            dag_config=None,
            dag_template="infection",
            department="neike",
            anomalies={"infection_rate": "HIGH"},
            algorithm="variable_elimination",
            root_causes=[{"node_id": "hand_hygiene", "probability": 0.8}],
            summary="测试摘要",
            output_dir="output"
        )

        d = record.to_dict()
        assert d["record_id"] == "inf_20260417_120000"
        assert d["department"] == "neike"
        assert d["anomalies"] == {"infection_rate": "HIGH"}

    def test_from_dict(self):
        data = {
            "record_id": "inf_20260417_120000",
            "timestamp": "2026-04-17T12:00:00",
            "data_file": "data/test.csv",
            "dag_config": None,
            "dag_template": "infection",
            "department": "neike",
            "anomalies": {"infection_rate": "HIGH"},
            "algorithm": "variable_elimination",
            "root_causes": [],
            "summary": "测试",
            "output_dir": "output"
        }

        record = InferenceRecord.from_dict(data)
        assert record.record_id == "inf_20260417_120000"
        assert record.department == "neike"


class TestHistoryTracker:
    """HistoryTracker 测试"""

    @pytest.fixture
    def temp_history_dir(self):
        """创建临时历史目录"""
        tmpdir = tempfile.mkdtemp()
        yield tmpdir
        shutil.rmtree(tmpdir, ignore_errors=True)

    @pytest.fixture
    def tracker(self, temp_history_dir):
        return HistoryTracker(history_dir=temp_history_dir)

    def test_init_creates_directory(self, temp_history_dir):
        """初始化时创建历史目录"""
        tracker = HistoryTracker(history_dir=temp_history_dir)
        assert Path(temp_history_dir).exists()

    def test_save_record(self, tracker):
        """保存推断记录"""
        root_causes = [
            {"node_id": "hand_hygiene", "probability": 0.8, "most_likely_state": "HIGH"},
            {"node_id": "cross_infection", "probability": 0.5, "most_likely_state": "MEDIUM"}
        ]

        record_id = tracker.save(
            data_file="data/infection_synthetic.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试摘要",
            output_dir="output_test",
            dag_template="infection",
            department="neike",
            algorithm="variable_elimination"
        )

        assert record_id.startswith("inf_")
        assert Path(tracker.history_dir / f"{record_id}.json").exists()

    def test_load_record(self, tracker):
        """加载指定记录"""
        root_causes = [{"node_id": "hand_hygiene", "probability": 0.8}]

        record_id = tracker.save(
            data_file="data/test.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )

        record = tracker.load(record_id)
        assert record is not None
        assert record.record_id == record_id
        assert record.department is None

    def test_load_nonexistent_record(self, tracker):
        """加载不存在的记录"""
        record = tracker.load("nonexistent_id")
        assert record is None

    def test_list_all(self, tracker):
        """列出所有记录"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        # 保存多条记录
        for i in range(3):
            tracker.save(
                data_file=f"data/test{i}.csv",
                anomalies={"anomaly": f"value{i}"},
                root_causes=root_causes,
                summary=f"测试{i}",
                output_dir="output"
            )

        records = tracker.list_all()
        assert len(records) == 3

    def test_query_by_department(self, tracker):
        """按科室查询"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        tracker.save(
            data_file="data/test1.csv",
            anomalies={"a": "1"},
            root_causes=root_causes,
            summary="测试1",
            output_dir="output",
            department="neike"
        )
        tracker.save(
            data_file="data/test2.csv",
            anomalies={"a": "2"},
            root_causes=root_causes,
            summary="测试2",
            output_dir="output",
            department="waike"
        )

        dept1_records = tracker.query(department="neike")
        assert len(dept1_records) == 1
        assert dept1_records[0].department == "neike"

    def test_query_by_anomaly_type(self, tracker):
        """按异常类型查询"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        tracker.save(
            data_file="data/test1.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )
        tracker.save(
            data_file="data/test2.csv",
            anomalies={"catheter_infection": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )

        infection_records = tracker.query(anomaly_type="infection_rate")
        assert len(infection_records) == 1

    def test_query_by_date_range(self, tracker):
        """按日期范围查询"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        tracker.save(
            data_file="data/test.csv",
            anomalies={"a": "1"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )

        # 今天的记录应该能查到
        today = "2026-04-17T00:00:00"
        tomorrow = "2026-04-18T00:00:00"

        records = tracker.query(start_date=today, end_date=tomorrow)
        assert len(records) == 1

        # 昨天的记录查不到
        yesterday = "2026-04-16T00:00:00"
        records = tracker.query(start_date=yesterday, end_date=today)
        assert len(records) == 0

    def test_get_statistics(self, tracker):
        """获取统计信息"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        tracker.save(
            data_file="data/test.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output",
            department="neike"
        )

        stats = tracker.get_statistics()
        assert stats['total_records'] == 1
        assert "neike" in stats['departments']
        assert "infection_rate" in stats['anomaly_types']

    def test_get_statistics_empty(self, tracker):
        """空统计"""
        stats = tracker.get_statistics()
        assert stats['total_records'] == 0
        assert stats['departments'] == []

    def test_delete_old_records(self, tracker):
        """删除旧记录"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        tracker.save(
            data_file="data/test.csv",
            anomalies={"a": "1"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )

        # 删除30天前的记录（应该删不掉今天的）
        deleted = tracker.delete_old_records(days=30)
        assert deleted == 0

    def test_export_summary_csv(self, tracker):
        """导出CSV摘要"""
        root_causes = [{"node_id": "hand_hygiene", "probability": 0.8, "most_likely_state": "HIGH"}]

        tracker.save(
            data_file="data/test.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output"
        )

        csv_path = Path(tracker.history_dir) / "summary.csv"
        tracker.export_summary_csv(str(csv_path))

        assert csv_path.exists()
        content = csv_path.read_text()
        assert "record_id,timestamp" in content
        assert "hand_hygiene" in content


class TestConvenienceFunctions:
    """便捷函数测试"""

    @pytest.fixture
    def temp_history_dir(self):
        tmpdir = tempfile.mkdtemp()
        yield tmpdir
        shutil.rmtree(tmpdir, ignore_errors=True)

    def test_save_inference_history(self, temp_history_dir):
        """save_inference_history 函数"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        record_id = save_inference_history(
            data_file="data/test.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output",
            history_dir=temp_history_dir
        )

        assert record_id.startswith("inf_")

    def test_query_inference_history(self, temp_history_dir):
        """query_inference_history 函数"""
        root_causes = [{"node_id": "test", "probability": 0.5}]

        save_inference_history(
            data_file="data/test.csv",
            anomalies={"infection_rate": "HIGH"},
            root_causes=root_causes,
            summary="测试",
            output_dir="output",
            department="neike",
            history_dir=temp_history_dir
        )

        records = query_inference_history(
            department="neike",
            history_dir=temp_history_dir
        )

        assert len(records) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])