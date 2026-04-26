#!/usr/bin/env python3
"""
根因追踪历史记录模块
保存每次推断的输入配置+结果到 JSON 历史文件（data/history/），
支持按日期/科室/异常类型查询历史推断记录
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import glob


@dataclass
class InferenceRecord:
    """推断记录数据结构"""
    record_id: str
    timestamp: str
    data_file: str
    dag_config: Optional[str]
    dag_template: Optional[str]
    department: Optional[str]
    anomalies: Dict[str, str]
    algorithm: str
    root_causes: List[Dict[str, Any]]
    summary: str
    output_dir: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'InferenceRecord':
        return cls(**data)


class HistoryTrackerError(Exception):
    """历史记录追踪器异常"""
    pass


class HistoryTracker:
    """
    根因追踪历史记录器

    保存每次推断的配置和结果到JSON文件，
    支持按日期/科室/异常类型查询
    """

    def __init__(self, history_dir: str = "data/history"):
        """
        初始化历史记录追踪器

        Args:
            history_dir: 历史记录存储目录
        """
        self.history_dir = Path(history_dir)
        self._ensure_history_dir()
        self._save_counter = 0
        self._last_save_time = None

    def _ensure_history_dir(self) -> None:
        """确保历史目录存在"""
        self.history_dir.mkdir(parents=True, exist_ok=True)

    def _generate_record_id(self, timestamp: Optional[datetime] = None) -> str:
        """生成记录ID"""
        if timestamp is None:
            timestamp = datetime.now()
        if isinstance(timestamp, str):
            timestamp = datetime.fromisoformat(timestamp)

        # Use counter to ensure uniqueness within same microsecond
        self._save_counter += 1
        counter_str = f"_{self._save_counter:04d}" if self._save_counter > 1 else ""
        return f"inf_{timestamp.strftime('%Y%m%d_%H%M%S_%f')}{counter_str}"

    def save(
        self,
        data_file: str,
        anomalies: Dict[str, str],
        root_causes: List[Any],
        summary: str,
        output_dir: str,
        dag_config: Optional[str] = None,
        dag_template: Optional[str] = None,
        department: Optional[str] = None,
        algorithm: str = "variable_elimination"
    ) -> str:
        """
        保存推断记录

        Args:
            data_file: 数据文件路径
            anomalies: 异常配置
            root_causes: 根因列表（RootCauseItem列表或字典列表）
            summary: 总结报告
            output_dir: 输出目录
            dag_config: DAG配置文件路径
            dag_template: DAG模板名称
            department: 科室
            algorithm: 推断算法

        Returns:
            record_id: 记录ID
        """
        timestamp_dt = datetime.now()
        timestamp = timestamp_dt.isoformat()
        record_id = self._generate_record_id(timestamp_dt)

        # 转换根因为字典
        root_causes_data = []
        for rc in root_causes:
            if hasattr(rc, 'to_dict'):
                root_causes_data.append(rc.to_dict())
            elif isinstance(rc, dict):
                root_causes_data.append(rc)
            else:
                root_causes_data.append({
                    'node_id': str(getattr(rc, 'node_id', rc)),
                    'probability': float(getattr(rc, 'probability', 0)),
                    'most_likely_state': str(getattr(rc, 'most_likely_state', ''))
                })

        record = InferenceRecord(
            record_id=record_id,
            timestamp=timestamp,
            data_file=data_file,
            dag_config=dag_config,
            dag_template=dag_template,
            department=department,
            anomalies=anomalies,
            algorithm=algorithm,
            root_causes=root_causes_data,
            summary=summary,
            output_dir=output_dir
        )

        # 保存到JSON文件
        record_path = self.history_dir / f"{record_id}.json"
        with open(record_path, 'w', encoding='utf-8') as f:
            json.dump(record.to_dict(), f, ensure_ascii=False, indent=2)

        return record_id

    def load(self, record_id: str) -> Optional[InferenceRecord]:
        """
        加载指定记录

        Args:
            record_id: 记录ID

        Returns:
            InferenceRecord 或 None
        """
        record_path = self.history_dir / f"{record_id}.json"
        if not record_path.exists():
            return None

        with open(record_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return InferenceRecord.from_dict(data)

    def query(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        department: Optional[str] = None,
        anomaly_type: Optional[str] = None
    ) -> List[InferenceRecord]:
        """
        查询历史记录

        Args:
            start_date: 开始日期 (ISO格式)
            end_date: 结束日期 (ISO格式)
            department: 科室名称
            anomaly_type: 异常类型（如 infection_rate）

        Returns:
            匹配的记录列表
        """
        all_records = self.list_all()

        filtered = []
        for record in all_records:
            # 日期过滤
            if start_date and record.timestamp < start_date:
                continue
            if end_date and record.timestamp > end_date:
                continue

            # 科室过滤
            if department and record.department != department:
                continue

            # 异常类型过滤
            if anomaly_type and anomaly_type not in record.anomalies:
                continue

            filtered.append(record)

        return filtered

    def list_all(self) -> List[InferenceRecord]:
        """
        列出所有历史记录

        Returns:
            按时间降序排列的记录列表
        """
        records = []
        pattern = str(self.history_dir / "inf_*.json")

        for path in sorted(glob.glob(pattern), reverse=True):
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                records.append(InferenceRecord.from_dict(data))
            except Exception:
                continue

        return records

    def get_statistics(self) -> Dict[str, Any]:
        """
        获取历史记录统计信息

        Returns:
            统计信息字典
        """
        all_records = self.list_all()

        if not all_records:
            return {
                'total_records': 0,
                'departments': [],
                'anomaly_types': [],
                'date_range': None
            }

        departments = set()
        anomaly_types = set()
        timestamps = []

        for record in all_records:
            if record.department:
                departments.add(record.department)
            timestamps.append(record.timestamp)
            anomaly_types.update(record.anomalies.keys())

        return {
            'total_records': len(all_records),
            'departments': sorted(list(departments)),
            'anomaly_types': sorted(list(anomaly_types)),
            'date_range': {
                'earliest': min(timestamps) if timestamps else None,
                'latest': max(timestamps) if timestamps else None
            }
        }

    def delete_old_records(self, days: int = 30) -> int:
        """
        删除指定天数之前的旧记录

        Args:
            days: 保留天数

        Returns:
            删除的记录数
        """
        cutoff = datetime.now()
        from datetime import timedelta
        cutoff = cutoff - timedelta(days=days)

        deleted = 0
        for record in self.list_all():
            record_time = datetime.fromisoformat(record.timestamp)
            if record_time < cutoff:
                record_path = self.history_dir / f"{record.record_id}.json"
                try:
                    record_path.unlink()
                    deleted += 1
                except Exception:
                    continue

        return deleted

    def export_summary_csv(self, output_path: str) -> None:
        """
        导出历史记录摘要为CSV

        Args:
            output_path: 输出CSV文件路径
        """
        records = self.list_all()

        lines = ["record_id,timestamp,department,anomalies,top_root_cause,algorithm"]

        for record in records:
            anomalies_str = ";".join([f"{k}={v}" for k, v in record.anomalies.items()])

            top_cause = ""
            if record.root_causes:
                top = record.root_causes[0]
                top_cause = f"{top.get('node_id', '')}({top.get('most_likely_state', '')}:{top.get('probability', 0):.2f})"

            line = f"{record.record_id},{record.timestamp},{record.department or ''},{anomalies_str},{top_cause},{record.algorithm}"
            lines.append(line)

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write("\n".join(lines))


def save_inference_history(
    data_file: str,
    anomalies: Dict[str, str],
    root_causes: List[Any],
    summary: str,
    output_dir: str,
    dag_config: Optional[str] = None,
    dag_template: Optional[str] = None,
    department: Optional[str] = None,
    algorithm: str = "variable_elimination",
    history_dir: str = "data/history"
) -> str:
    """
    便捷函数：保存推断历史记录

    Args:
        data_file: 数据文件路径
        anomalies: 异常配置
        root_causes: 根因列表
        summary: 总结报告
        output_dir: 输出目录
        dag_config: DAG配置文件
        dag_template: DAG模板
        department: 科室
        algorithm: 推断算法
        history_dir: 历史目录

    Returns:
        record_id
    """
    tracker = HistoryTracker(history_dir)
    return tracker.save(
        data_file=data_file,
        anomalies=anomalies,
        root_causes=root_causes,
        summary=summary,
        output_dir=output_dir,
        dag_config=dag_config,
        dag_template=dag_template,
        department=department,
        algorithm=algorithm
    )


def query_inference_history(
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
    department: Optional[str] = None,
    anomaly_type: Optional[str] = None,
    history_dir: str = "data/history"
) -> List[InferenceRecord]:
    """
    便捷函数：查询推断历史

    Args:
        start_date: 开始日期
        end_date: 结束日期
        department: 科室
        anomaly_type: 异常类型
        history_dir: 历史目录

    Returns:
        匹配的记录列表
    """
    tracker = HistoryTracker(history_dir)
    return tracker.query(
        start_date=start_date,
        end_date=end_date,
        department=department,
        anomaly_type=anomaly_type
    )