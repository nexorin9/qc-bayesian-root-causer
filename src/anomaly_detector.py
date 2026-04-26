#!/usr/bin/env python3
"""
异常类型自动识别模块
基于SPC漂移检测和IQR异常值检测，自动识别数据中的异常节点
生成 --anomaly 参数建议，减少用户手动配置成本
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass
from enum import Enum


class DetectionMethod(Enum):
    """检测方法枚举"""
    IQR = "iqr"           # IQR四分位距法
    SPC = "spc"           # 统计过程控制法
    ZSCORE = "zscore"     # Z-score法
    CHI2 = "chi2"         # 卡方检验法（类别型）


@dataclass
class AnomalyResult:
    """异常检测结果"""
    node_id: str           # 节点/列名
    method: DetectionMethod # 使用的检测方法
    is_anomaly: bool       # 是否为异常
    severity: str          # 异常严重程度 HIGH/MEDIUM/LOW/NORMAL
    value: Any             # 检测到的异常值
    expected_value: Any    # 期望值
    deviation: float       # 偏离程度 (0-1)
    confidence: float      # 置信度 (0-1)
    details: Dict[str, Any] # 详细信息

    def to_dict(self) -> Dict[str, Any]:
        return {
            'node_id': self.node_id,
            'method': self.method.value,
            'is_anomaly': self.is_anomaly,
            'severity': self.severity,
            'value': self.value,
            'expected_value': self.expected_value,
            'deviation': round(self.deviation, 4),
            'confidence': round(self.confidence, 4),
            'details': self.details
        }


class AnomalyDetector:
    """
    异常检测器
    支持多种检测方法：IQR、SPC、Z-score、Chi2
    """

    # 异常等级阈值
    SEVERITY_THRESHOLDS = {
        'HIGH': 0.8,    # 偏离程度 >= 0.8 为 HIGH
        'MEDIUM': 0.5,  # 偏离程度 >= 0.5 为 MEDIUM
        'LOW': 0.3,     # 偏离程度 >= 0.3 为 LOW
    }

    # SPC 控制限系数
    SPC_K = 3  # 3-sigma 控制限

    def __init__(self,
                 method: DetectionMethod = DetectionMethod.IQR,
                 iqr_factor: float = 1.5,
                 spc_window: int = 12,
                 confidence_level: float = 0.95):
        """
        初始化异常检测器

        Args:
            method: 默认检测方法
            iqr_factor: IQR倍数因子
            spc_window: SPC滑动窗口大小
            confidence_level: 置信水平
        """
        self.method = method
        self.iqr_factor = iqr_factor
        self.spc_window = spc_window
        self.confidence_level = confidence_level

    def detect_anomaly_iqr(self,
                          df: pd.DataFrame,
                          column: str,
                          direction: str = 'both') -> Optional[AnomalyResult]:
        """
        基于IQR方法检测异常值

        Args:
            df: DataFrame
            column: 列名
            direction: 'both', 'upper', 'lower'

        Returns:
            AnomalyResult 或 None
        """
        if column not in df.columns:
            return None

        col_data = df[column].dropna()
        if len(col_data) == 0:
            return None

        # 对于数值列
        if pd.api.types.is_numeric_dtype(df[column]):
            Q1 = col_data.quantile(0.25)
            Q3 = col_data.quantile(0.75)
            IQR = Q3 - Q1

            lower_bound = Q1 - self.iqr_factor * IQR
            upper_bound = Q3 + self.iqr_factor * IQR

            if direction == 'upper':
                anomalies = col_data > upper_bound
                if not anomalies.any():
                    return None
                worst_idx = col_data[anomalies].idxmax()
                worst_val = col_data[worst_idx]
                deviation = min((worst_val - upper_bound) / (IQR + 1e-10), 1.0)
                severity = self._get_severity(deviation)
                return AnomalyResult(
                    node_id=column,
                    method=DetectionMethod.IQR,
                    is_anomaly=True,
                    severity=severity,
                    value=worst_val,
                    expected_value=f"<={upper_bound:.2f}",
                    deviation=deviation,
                    confidence=self.confidence_level,
                    details={
                        'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                        'lower_bound': lower_bound, 'upper_bound': upper_bound,
                        'direction': 'upper'
                    }
                )
            elif direction == 'lower':
                anomalies = col_data < lower_bound
                if not anomalies.any():
                    return None
                worst_idx = col_data[anomalies].idxmin()
                worst_val = col_data[worst_idx]
                deviation = min((lower_bound - worst_val) / (IQR + 1e-10), 1.0)
                severity = self._get_severity(deviation)
                return AnomalyResult(
                    node_id=column,
                    method=DetectionMethod.IQR,
                    is_anomaly=True,
                    severity=severity,
                    value=worst_val,
                    expected_value=f">={lower_bound:.2f}",
                    deviation=deviation,
                    confidence=self.confidence_level,
                    details={
                        'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                        'lower_bound': lower_bound, 'upper_bound': upper_bound,
                        'direction': 'lower'
                    }
                )
            else:  # both
                upper_anomalies = col_data > upper_bound
                lower_anomalies = col_data < lower_bound

                if not (upper_anomalies.any() or lower_anomalies.any()):
                    return None

                if upper_anomalies.any() and lower_anomalies.any():
                    # 比较上下异常的严重程度
                    upper_worst = col_data[upper_anomalies].max()
                    lower_worst = col_data[lower_anomalies].min()
                    if upper_bound - col_data.mean() > col_data.mean() - lower_bound:
                        worst_val = upper_worst
                        deviation = min((worst_val - upper_bound) / (IQR + 1e-10), 1.0)
                        direction_detected = 'upper'
                    else:
                        worst_val = lower_worst
                        deviation = min((lower_bound - worst_val) / (IQR + 1e-10), 1.0)
                        direction_detected = 'lower'
                elif upper_anomalies.any():
                    worst_val = col_data[upper_anomalies].max()
                    deviation = min((worst_val - upper_bound) / (IQR + 1e-10), 1.0)
                    direction_detected = 'upper'
                else:
                    worst_val = col_data[lower_anomalies].min()
                    deviation = min((lower_bound - worst_val) / (IQR + 1e-10), 1.0)
                    direction_detected = 'lower'

                severity = self._get_severity(deviation)
                return AnomalyResult(
                    node_id=column,
                    method=DetectionMethod.IQR,
                    is_anomaly=True,
                    severity=severity,
                    value=worst_val,
                    expected_value=f"[{lower_bound:.2f}, {upper_bound:.2f}]",
                    deviation=deviation,
                    confidence=self.confidence_level,
                    details={
                        'Q1': Q1, 'Q3': Q3, 'IQR': IQR,
                        'lower_bound': lower_bound, 'upper_bound': upper_bound,
                        'direction': direction_detected
                    }
                )

        # 对于类别列，使用频率分析
        else:
            value_counts = col_data.value_counts(normalize=True)
            expected_mode = value_counts.idxmax()
            mode_freq = value_counts.max()

            # 检测异常频率的类别
            for value, freq in value_counts.items():
                # 使用二项分布检验
                expected_freq = mode_freq if value == expected_mode else (1 - mode_freq) / (len(value_counts) - 1) if len(value_counts) > 1 else 0

                if freq < expected_freq * 0.5:  # 频率显著低于预期
                    deviation = 1.0 - freq / (expected_freq + 1e-10)
                    severity = self._get_severity(deviation)
                    return AnomalyResult(
                        node_id=column,
                        method=DetectionMethod.IQR,
                        is_anomaly=True,
                        severity=severity,
                        value=value,
                        expected_value=expected_mode,
                        deviation=min(deviation, 1.0),
                        confidence=self.confidence_level,
                        details={
                            'value_counts': value_counts.to_dict(),
                            'expected_mode': expected_mode,
                            'actual_frequency': freq
                        }
                    )

            return None

    def detect_anomaly_spc(self,
                           df: pd.DataFrame,
                           column: str,
                           time_col: Optional[str] = None) -> Optional[AnomalyResult]:
        """
        基于SPC（统计过程控制）方法检测漂移

        Args:
            df: DataFrame
            column: 列名
            time_col: 时间列名（如果有）

        Returns:
            AnomalyResult 或 None
        """
        if column not in df.columns:
            return None

        col_data = df[column].dropna()
        if len(col_data) < self.spc_window:
            # 数据不足，使用简化方法
            return self._detect_spc_simple(col_data, column)

        # 数值列的SPC检测
        if pd.api.types.is_numeric_dtype(df[column]):
            # 计算移动均值和移动标准差
            rolling_mean = col_data.rolling(window=self.spc_window, min_periods=1).mean()
            rolling_std = col_data.rolling(window=self.spc_window, min_periods=1).std()

            # 计算控制限 (3-sigma)
            center_line = rolling_mean.mean()
            upper_control_limit = center_line + self.SPC_K * rolling_std.mean()
            lower_control_limit = center_line - self.SPC_K * rolling_std.mean()

            # 检测超出控制限的点
            upper_violations = col_data > upper_control_limit
            lower_violations = col_data < lower_control_limit

            if not (upper_violations.any() or lower_violations.any()):
                return None

            if upper_violations.any():
                worst_idx = col_data[upper_violations].idxmax()
                worst_val = col_data[worst_idx]
                deviation = min((worst_val - upper_control_limit) / (rolling_std.mean() * self.SPC_K + 1e-10), 1.0)
                direction = 'upper'
            else:
                worst_idx = col_data[lower_violations].idxmin()
                worst_val = col_data[lower_violations]
                deviation = min((lower_control_limit - worst_val) / (rolling_std.mean() * self.SPC_K + 1e-10), 1.0)
                direction = 'lower'

            severity = self._get_severity(deviation)
            return AnomalyResult(
                node_id=column,
                method=DetectionMethod.SPC,
                is_anomaly=True,
                severity=severity,
                value=worst_val,
                expected_value=f"[{lower_control_limit:.2f}, {upper_control_limit:.2f}]",
                deviation=deviation,
                confidence=self.confidence_level,
                details={
                    'center_line': center_line,
                    'upper_control_limit': upper_control_limit,
                    'lower_control_limit': lower_control_limit,
                    'direction': direction,
                    'window_size': self.spc_window
                }
            )

        # 类别列的SPC检测（使用p-chart监控不合格率）
        else:
            return self._detect_category_drift(col_data, column)

    def _detect_spc_simple(self, col_data: pd.Series, column: str) -> Optional[AnomalyResult]:
        """简化版SPC检测（数据不足时使用）"""
        if pd.api.types.is_numeric_dtype(col_data):
            mean_val = col_data.mean()
            std_val = col_data.std()

            upper_limit = mean_val + self.SPC_K * std_val
            lower_limit = mean_val - self.SPC_K * std_val

            upper_violations = col_data > upper_limit
            lower_violations = col_data < lower_limit

            if upper_violations.any():
                worst_val = col_data[upper_violations].max()
                deviation = min((worst_val - upper_limit) / (std_val * self.SPC_K + 1e-10), 1.0)
                direction = 'upper'
            elif lower_violations.any():
                worst_val = col_data[lower_violations].min()
                deviation = min((lower_limit - worst_val) / (std_val * self.SPC_K + 1e-10), 1.0)
                direction = 'lower'
            else:
                return None

            severity = self._get_severity(deviation)
            return AnomalyResult(
                node_id=column,
                method=DetectionMethod.SPC,
                is_anomaly=True,
                severity=severity,
                value=worst_val,
                expected_value=f"[{lower_limit:.2f}, {upper_limit:.2f}]",
                deviation=deviation,
                confidence=self.confidence_level * 0.8,  # 降低置信度因为数据不足
                details={
                    'mean': mean_val,
                    'std': std_val,
                    'upper_limit': upper_limit,
                    'lower_limit': lower_limit,
                    'direction': direction,
                    'note': 'simplified method due to insufficient data'
                }
            )
        return None

    def _detect_category_drift(self, col_data: pd.Series, column: str) -> Optional[AnomalyResult]:
        """检测类别变量的分布漂移"""
        value_counts = col_data.value_counts(normalize=True)
        mode_val = value_counts.idxmax()

        # 计算预期的模式频率（基于历史或均匀分布）
        n_categories = len(value_counts)
        expected_freq = 1.0 / n_categories  # 假设均匀分布

        # 检测是否有类别显著偏离预期
        for value, freq in value_counts.items():
            # 使用卡方检验思想：实际频率与预期频率的差异
            if freq < expected_freq * 0.5:  # 显著低于预期
                deviation = 1.0 - freq / (expected_freq + 1e-10)
                severity = self._get_severity(deviation)
                return AnomalyResult(
                    node_id=column,
                    method=DetectionMethod.SPC,
                    is_anomaly=True,
                    severity=severity,
                    value=value,
                    expected_value=f"expected frequency >= {expected_freq:.2%}",
                    deviation=min(deviation, 1.0),
                    confidence=self.confidence_level,
                    details={
                        'value_counts': value_counts.to_dict(),
                        'expected_freq': expected_freq,
                        'mode': mode_val
                    }
                )

        return None

    def detect_anomaly_zscore(self,
                              df: pd.DataFrame,
                              column: str,
                              threshold: float = 3.0) -> Optional[AnomalyResult]:
        """
        基于Z-score方法检测异常值

        Args:
            df: DataFrame
            column: 列名
            threshold: Z-score阈值

        Returns:
            AnomalyResult 或 None
        """
        if column not in df.columns:
            return None

        col_data = df[column].dropna()
        if len(col_data) == 0:
            return None

        if not pd.api.types.is_numeric_dtype(df[column]):
            return None

        mean_val = col_data.mean()
        std_val = col_data.std()

        if std_val == 0:
            return None

        z_scores = np.abs((col_data - mean_val) / std_val)
        max_z_idx = z_scores.idxmax()
        max_z = z_scores[max_z_idx]

        if max_z > threshold:
            deviation = min((max_z - threshold) / threshold, 1.0)
            severity = self._get_severity(deviation)
            return AnomalyResult(
                node_id=column,
                method=DetectionMethod.ZSCORE,
                is_anomaly=True,
                severity=severity,
                value=col_data[max_z_idx],
                expected_value=f"Z-score < {threshold}",
                deviation=deviation,
                confidence=self.confidence_level,
                details={
                    'mean': mean_val,
                    'std': std_val,
                    'z_score': max_z
                }
            )

        return None

    def scan_all_columns(self,
                        df: pd.DataFrame,
                        method: Optional[DetectionMethod] = None,
                        exclude_columns: Optional[List[str]] = None) -> List[AnomalyResult]:
        """
        扫描所有列，检测异常

        Args:
            df: DataFrame
            method: 检测方法（默认使用self.method）
            exclude_columns: 排除的列名

        Returns:
            异常检测结果列表
        """
        method = method or self.method
        exclude_columns = exclude_columns or []
        results = []

        for column in df.columns:
            if column in exclude_columns:
                continue

            if method == DetectionMethod.IQR:
                result = self.detect_anomaly_iqr(df, column)
            elif method == DetectionMethod.SPC:
                result = self.detect_anomaly_spc(df, column)
            elif method == DetectionMethod.ZSCORE:
                result = self.detect_anomaly_zscore(df, column)
            else:
                continue

            if result and result.is_anomaly:
                results.append(result)

        # 按severity和deviation排序
        severity_order = {'HIGH': 0, 'MEDIUM': 1, 'LOW': 2, 'NORMAL': 3}
        results.sort(key=lambda x: (severity_order.get(x.severity, 3), -x.deviation))

        return results

    def generate_anomaly_suggestions(self,
                                     results: List[AnomalyResult],
                                     dag_nodes: Optional[List[str]] = None) -> List[str]:
        """
        生成 --anomaly 参数建议

        Args:
            results: 异常检测结果
            dag_nodes: DAG中的节点列表（用于过滤）

        Returns:
            异常建议列表，格式: ["node:value", ...]
        """
        suggestions = []
        for result in results:
            # 如果指定了DAG节点，只考虑DAG中存在的节点
            if dag_nodes and result.node_id not in dag_nodes:
                continue

            # 将数值型异常值转换为分类
            if isinstance(result.value, (int, float)):
                if result.severity == 'HIGH':
                    value_str = 'HIGH'
                elif result.severity == 'MEDIUM':
                    value_str = 'MEDIUM'
                else:
                    value_str = 'LOW'
            else:
                value_str = str(result.value)

            suggestions.append(f"{result.node_id}:{value_str}")

        return suggestions

    def _get_severity(self, deviation: float) -> str:
        """根据偏离程度确定严重等级"""
        if deviation >= self.SEVERITY_THRESHOLDS['HIGH']:
            return 'HIGH'
        elif deviation >= self.SEVERITY_THRESHOLDS['MEDIUM']:
            return 'MEDIUM'
        elif deviation >= self.SEVERITY_THRESHOLDS['LOW']:
            return 'LOW'
        else:
            return 'NORMAL'


def detect_anomalies(df: pd.DataFrame,
                    method: str = 'iqr',
                    iqr_factor: float = 1.5,
                    spc_window: int = 12,
                    dag_nodes: Optional[List[str]] = None) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    便捷函数：自动检测异常并生成建议

    Args:
        df: 质控指标数据
        method: 检测方法 ('iqr', 'spc', 'zscore')
        iqr_factor: IQR倍数因子
        spc_window: SPC窗口大小
        dag_nodes: DAG节点列表（可选）

    Returns:
        (异常详情列表, --anomaly参数建议列表)
    """
    method_map = {
        'iqr': DetectionMethod.IQR,
        'spc': DetectionMethod.SPC,
        'zscore': DetectionMethod.ZSCORE
    }
    detection_method = method_map.get(method.lower(), DetectionMethod.IQR)

    detector = AnomalyDetector(
        method=detection_method,
        iqr_factor=iqr_factor,
        spc_window=spc_window
    )

    # 排除非数据列
    exclude_cols = ['department', 'month', 'id', 'date', 'record_id']
    results = detector.scan_all_columns(df, exclude_columns=exclude_cols)

    # 过滤只关注观测指标和中间变量（通常这些才是需要推断的）
    observable_and_intermediate = ['infection_rate', 'cross_infection_rate',
                                    'catheter_associated_infection', 'complication_rate']

    filtered_results = []
    for r in results:
        if r.node_id in observable_and_intermediate:
            filtered_results.append(r)
        elif dag_nodes and r.node_id in dag_nodes:
            filtered_results.append(r)

    anomaly_dicts = [r.to_dict() for r in filtered_results]
    suggestions = detector.generate_anomaly_suggestions(filtered_results, dag_nodes)

    return anomaly_dicts, suggestions


if __name__ == '__main__':
    # 测试代码
    import sys
    from pathlib import Path

    # 加载示例数据
    data_path = Path(__file__).parent.parent / 'data' / 'infection_synthetic.csv'
    if data_path.exists():
        df = pd.read_csv(data_path)
        print(f"加载数据: {len(df)} 行 × {len(df.columns)} 列")
        print(f"列名: {list(df.columns)}")

        # 检测异常
        anomalies, suggestions = detect_anomalies(df, method='iqr')
        print(f"\n检测到 {len(anomalies)} 个异常:")
        for a in anomalies:
            print(f"  - {a['node_id']}: {a['severity']} ({a['value']})")

        print(f"\n--anomaly 参数建议: {','.join(suggestions) if suggestions else 'N/A'}")
    else:
        print(f"示例数据不存在: {data_path}")
        sys.exit(1)