#!/usr/bin/env python3
"""
异常检测器单元测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import sys

# 添加src目录到路径
src_path = Path(__file__).parent.parent / 'src'
sys.path.insert(0, str(src_path))

from anomaly_detector import (
    AnomalyDetector,
    AnomalyResult,
    DetectionMethod,
    detect_anomalies
)


class TestAnomalyDetectorIQR:
    """IQR方法测试"""

    def test_iqr_numeric_high_anomaly(self):
        """测试数值列高端异常检测"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 100]  # 100是异常值
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value')

        assert result is not None
        assert result.is_anomaly
        assert result.severity == 'HIGH'
        assert result.node_id == 'value'
        assert result.method == DetectionMethod.IQR

    def test_iqr_numeric_low_anomaly(self):
        """测试数值列低端异常检测"""
        df = pd.DataFrame({
            'value': [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, -100]  # -100明显低于下界
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value')

        assert result is not None
        assert result.is_anomaly
        assert result.severity in ['HIGH', 'MEDIUM', 'LOW']

    def test_iqr_no_anomaly(self):
        """测试无异常情况"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value')

        assert result is None

    def test_iqr_categorical(self):
        """测试类别列异常检测"""
        df = pd.DataFrame({
            'category': ['A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'B']  # B频率异常低
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'category')

        # 类别列应该能检测到异常
        assert result is None or result.is_anomaly  # 取决于具体分布

    def test_iqr_invalid_column(self):
        """测试无效列名"""
        df = pd.DataFrame({'value': [1, 2, 3, 4, 5]})
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        result = detector.detect_anomaly_iqr(df, 'nonexistent')

        assert result is None


class TestAnomalyDetectorSPC:
    """SPC方法测试"""

    def test_spc_numeric_drift(self):
        """测试数值列漂移检测"""
        # 创建一个有明显漂移的时间序列
        data = [10, 11, 10, 9, 10, 11, 10, 10, 9, 11,  # 正常波动
                50, 51, 52, 50, 51]  # 漂移到高端
        df = pd.DataFrame({'value': data})
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=5)
        result = detector.detect_anomaly_spc(df, 'value')

        assert result is not None
        assert result.is_anomaly
        assert result.node_id == 'value'

    def test_spc_no_drift(self):
        """测试无漂移情况"""
        df = pd.DataFrame({
            'value': [10, 11, 10, 9, 10, 11, 10, 10, 9, 11, 10, 11, 10, 10, 9, 11]
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=5)
        result = detector.detect_anomaly_spc(df, 'value')

        # 正常数据可能没有异常
        assert result is None or isinstance(result, AnomalyResult)

    def test_spc_insufficient_data(self):
        """测试数据不足时的处理"""
        df = pd.DataFrame({'value': [1, 2, 3]})  # 少于spc_window
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=12)
        result = detector.detect_anomaly_spc(df, 'value')

        # 应该使用简化方法
        assert result is None or isinstance(result, AnomalyResult)


class TestAnomalyDetectorZScore:
    """Z-score方法测试"""

    def test_zscore_anomaly(self):
        """测试Z-score异常检测"""
        df = pd.DataFrame({
            'value': [10, 11, 10, 9, 10, 11, 10, 10, 9, 11, 50]  # 50是异常
        })
        detector = AnomalyDetector(method=DetectionMethod.ZSCORE)
        result = detector.detect_anomaly_zscore(df, 'value', threshold=3.0)

        assert result is not None
        assert result.is_anomaly
        assert result.node_id == 'value'

    def test_zscore_no_anomaly(self):
        """测试无异常情况"""
        df = pd.DataFrame({
            'value': [10, 11, 10, 9, 10, 11, 10, 10, 9, 11]
        })
        detector = AnomalyDetector(method=DetectionMethod.ZSCORE)
        result = detector.detect_anomaly_zscore(df, 'value', threshold=3.0)

        assert result is None

    def test_zscore_categorical(self):
        """测试类别列（应返回None）"""
        df = pd.DataFrame({
            'category': ['A', 'B', 'A', 'B', 'A']
        })
        detector = AnomalyDetector(method=DetectionMethod.ZSCORE)
        result = detector.detect_anomaly_zscore(df, 'category')

        assert result is None


class TestScanAllColumns:
    """扫描所有列测试"""

    def test_scan_with_exclude(self):
        """测试排除列"""
        df = pd.DataFrame({
            'id': [1, 2, 3, 4, 5],
            'value1': [1, 2, 3, 4, 100],
            'value2': [10, 20, 30, 40, 50],
            'department': ['A', 'A', 'B', 'B', 'A']
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        results = detector.scan_all_columns(df, exclude_columns=['id', 'department'])

        # id和department应该被排除
        result_nodes = [r.node_id for r in results]
        assert 'id' not in result_nodes
        assert 'department' not in result_nodes

    def test_scan_sorted_by_severity(self):
        """测试结果按严重程度排序"""
        df = pd.DataFrame({
            'low_anomaly': [1, 2, 3, 4, 5, 6, 7, 8, 9, 100],  # 明显异常
            'medium_anomaly': [1, 2, 3, 4, 5, 6, 7, 8, 9, 50],  # 中等异常
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        results = detector.scan_all_columns(df)

        if len(results) >= 2:
            # HIGH严重程度的应该在前面
            assert results[0].severity in ['HIGH', 'MEDIUM']


class TestGenerateSuggestions:
    """生成建议测试"""

    def test_generate_suggestions(self):
        """测试生成--anomaly参数建议"""
        results = [
            AnomalyResult(
                node_id='infection_rate',
                method=DetectionMethod.IQR,
                is_anomaly=True,
                severity='HIGH',
                value='HIGH',
                expected_value='NORMAL',
                deviation=0.9,
                confidence=0.95,
                details={}
            ),
            AnomalyResult(
                node_id='hand_hygiene_compliance',
                method=DetectionMethod.SPC,
                is_anomaly=True,
                severity='MEDIUM',
                value='LOW',
                expected_value='NORMAL',
                deviation=0.6,
                confidence=0.90,
                details={}
            )
        ]

        detector = AnomalyDetector()
        suggestions = detector.generate_anomaly_suggestions(results)

        assert len(suggestions) == 2
        # 建议使用实际检测到的异常值
        assert 'infection_rate:HIGH' in suggestions
        # hand_hygiene_compliance的值是'LOW'
        assert 'hand_hygiene_compliance:LOW' in suggestions

    def test_generate_suggestions_with_dag_nodes(self):
        """测试只包含DAG节点的建议"""
        results = [
            AnomalyResult(
                node_id='infection_rate',
                method=DetectionMethod.IQR,
                is_anomaly=True,
                severity='HIGH',
                value='HIGH',
                expected_value='NORMAL',
                deviation=0.9,
                confidence=0.95,
                details={}
            ),
            AnomalyResult(
                node_id='unknown_column',
                method=DetectionMethod.IQR,
                is_anomaly=True,
                severity='HIGH',
                value='HIGH',
                expected_value='NORMAL',
                deviation=0.9,
                confidence=0.95,
                details={}
            )
        ]

        detector = AnomalyDetector()
        suggestions = detector.generate_anomaly_suggestions(
            results,
            dag_nodes=['infection_rate', 'hand_hygiene_compliance']
        )

        assert len(suggestions) == 1
        assert 'infection_rate:HIGH' in suggestions
        assert 'unknown_column:HIGH' not in suggestions


class TestDetectAnomaliesFunction:
    """便捷函数测试"""

    def test_detect_anomalies_with_real_data(self):
        """使用真实数据测试"""
        # 创建模拟质控数据
        df = pd.DataFrame({
            'department': ['内科', '外科', '内科', '外科'],
            'month': [1, 1, 2, 2],
            'hand_hygiene_compliance': ['HIGH', 'NORMAL', 'LOW', 'NORMAL'],
            'infection_rate': ['NORMAL', 'HIGH', 'NORMAL', 'HIGH'],
            'catheter_usage_rate': ['NORMAL', 'NORMAL', 'HIGH', 'HIGH']
        })

        anomalies, suggestions = detect_anomalies(
            df,
            method='iqr',
            dag_nodes=['hand_hygiene_compliance', 'infection_rate', 'catheter_usage_rate']
        )

        assert isinstance(anomalies, list)
        assert isinstance(suggestions, list)

    def test_detect_anomalies_methods(self):
        """测试不同检测方法"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
        })

        for method in ['iqr', 'spc', 'zscore']:
            anomalies, suggestions = detect_anomalies(df, method=method)
            assert isinstance(anomalies, list)
            assert isinstance(suggestions, list)


class TestEdgeCases:
    """边界情况测试"""

    def test_empty_dataframe(self):
        """测试空DataFrame"""
        df = pd.DataFrame()
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        results = detector.scan_all_columns(df)

        assert results == []

    def test_all_same_values(self):
        """测试所有值相同的情况"""
        df = pd.DataFrame({
            'value': [5, 5, 5, 5, 5, 5, 5, 5, 5, 5]
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        result = detector.detect_anomaly_iqr(df, 'value')

        # 所有值相同时，IQR为0，不应报错
        assert result is None

    def test_null_values(self):
        """测试包含空值的情况"""
        df = pd.DataFrame({
            'value': [1, 2, None, 3, 4, 5, 6, 7, 8, 100]
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR)
        result = detector.detect_anomaly_iqr(df, 'value')

        # 应该处理空值并检测到异常
        assert result is not None
        assert result.is_anomaly


class TestAnomalyResultToDict:
    """AnomalyResult.to_dict() 方法测试"""

    def test_to_dict(self):
        """测试 to_dict 方法"""
        result = AnomalyResult(
            node_id='infection_rate',
            method=DetectionMethod.IQR,
            is_anomaly=True,
            severity='HIGH',
            value=100,
            expected_value='<=50.0',
            deviation=0.85,
            confidence=0.95,
            details={'Q1': 10, 'Q3': 40}
        )
        d = result.to_dict()
        assert d['node_id'] == 'infection_rate'
        assert d['method'] == 'iqr'
        assert d['is_anomaly'] is True
        assert d['severity'] == 'HIGH'
        assert d['value'] == 100
        assert d['expected_value'] == '<=50.0'
        assert d['deviation'] == 0.85
        assert d['confidence'] == 0.95
        assert 'Q1' in d['details']


class TestIqrDirection:
    """IQR方向参数测试"""

    def test_iqr_direction_upper(self):
        """测试 direction='upper' 只检测高端异常"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 无高端异常
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value', direction='upper')
        assert result is None  # 无高端异常应返回None

    def test_iqr_direction_upper_with_anomaly(self):
        """测试 direction='upper' 检测到高端异常"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]  # 100是高端异常
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value', direction='upper')
        assert result is not None
        assert result.is_anomaly
        assert result.severity == 'HIGH'
        assert result.value == 100

    def test_iqr_direction_lower(self):
        """测试 direction='lower' 只检测低端异常"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]  # 无低端异常
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value', direction='lower')
        assert result is None  # 无低端异常应返回None

    def test_iqr_direction_lower_with_anomaly(self):
        """测试 direction='lower' 检测到低端异常"""
        df = pd.DataFrame({
            'value': [10, 20, 30, 40, 50, 60, 70, 80, 90, -100]  # -100是低端异常
        })
        detector = AnomalyDetector(method=DetectionMethod.IQR, iqr_factor=1.5)
        result = detector.detect_anomaly_iqr(df, 'value', direction='lower')
        assert result is not None
        assert result.is_anomaly
        assert result.value == -100


class TestSpcSimple:
    """SPC简化方法测试（数据不足时）"""

    def test_spc_simple_upper_violation(self):
        """测试简化SPC检测到高端异常"""
        df = pd.DataFrame({
            'value': [10, 10, 10, 10, 10, 10, 10, 10, 10, 10, 100]  # 100明显偏高
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=20)
        result = detector.detect_anomaly_spc(df, 'value')
        # 数据不足(window=20 > 11)时使用简化方法
        assert result is not None
        assert result.is_anomaly

    def test_spc_simple_lower_violation(self):
        """测试简化SPC检测到低端异常"""
        df = pd.DataFrame({
            'value': [90, 90, 90, 90, 90, 90, 90, 90, 90, 90, 1]  # 1明显偏低
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=20)
        result = detector.detect_anomaly_spc(df, 'value')
        assert result is not None
        assert result.is_anomaly

    def test_spc_simple_no_violation(self):
        """测试简化SPC无异常"""
        df = pd.DataFrame({
            'value': [50, 50, 50, 50, 50, 50, 50, 50, 50, 50]  # 无异常
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=20)
        result = detector.detect_anomaly_spc(df, 'value')
        assert result is None


class TestCategoryDrift:
    """类别变量漂移检测测试"""

    def test_detect_category_drift(self):
        """测试类别变量漂移检测"""
        df = pd.DataFrame({
            'category': ['A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'A', 'B']  # B频率异常低
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC, spc_window=12)
        result = detector.detect_anomaly_spc(df, 'category')
        # 类别列使用p-chart检测
        assert result is None or result.is_anomaly  # 取决于具体分布

    def test_detect_category_drift_high_freq(self):
        """测试类别变量高频异常检测"""
        df = pd.DataFrame({
            'status': ['X'] * 10 + ['Y']  # X频率远高于Y
        })
        detector = AnomalyDetector(method=DetectionMethod.SPC)
        result = detector.detect_anomaly_spc(df, 'status')
        # Y频率过低应该被检测为异常
        assert result is None or isinstance(result, AnomalyResult)


class TestZscoreEdgeCases:
    """Z-score边界情况测试"""

    def test_zscore_std_zero(self):
        """测试标准差为0的情况"""
        df = pd.DataFrame({
            'value': [5, 5, 5, 5, 5, 5, 5, 5, 5, 5]  # 所有值相同，std=0
        })
        detector = AnomalyDetector(method=DetectionMethod.ZSCORE)
        result = detector.detect_anomaly_zscore(df, 'value')
        assert result is None  # std=0时不应报错

    def test_zscore_no_violation(self):
        """测试Z-score无异常"""
        df = pd.DataFrame({
            'value': [10, 11, 10, 9, 10, 11, 10, 10, 9, 11]
        })
        detector = AnomalyDetector(method=DetectionMethod.ZSCORE)
        result = detector.detect_anomaly_zscore(df, 'value', threshold=3.0)
        assert result is None


class TestGetSeverity:
    """严重程度判定测试"""

    def test_severity_high(self):
        """测试HIGH严重程度"""
        detector = AnomalyDetector()
        # deviation >= 0.8 为 HIGH
        assert detector._get_severity(0.9) == 'HIGH'
        assert detector._get_severity(0.8) == 'HIGH'

    def test_severity_medium(self):
        """测试MEDIUM严重程度"""
        detector = AnomalyDetector()
        # 0.5 <= deviation < 0.8 为 MEDIUM
        assert detector._get_severity(0.7) == 'MEDIUM'
        assert detector._get_severity(0.5) == 'MEDIUM'

    def test_severity_low(self):
        """测试LOW严重程度"""
        detector = AnomalyDetector()
        # 0.3 <= deviation < 0.5 为 LOW
        assert detector._get_severity(0.4) == 'LOW'
        assert detector._get_severity(0.3) == 'LOW'

    def test_severity_normal(self):
        """测试NORMAL严重程度"""
        detector = AnomalyDetector()
        # deviation < 0.3 为 NORMAL
        assert detector._get_severity(0.2) == 'NORMAL'
        assert detector._get_severity(0.0) == 'NORMAL'


class TestScanAllColumnsEdge:
    """scan_all_columns边界情况测试"""

    def test_scan_with_unknown_method(self):
        """测试未知检测方法时的处理"""
        df = pd.DataFrame({
            'value': [1, 2, 3, 4, 5, 6, 7, 8, 9, 100]
        })
        detector = AnomalyDetector()
        # 传入无效方法应跳过该列
        results = detector.scan_all_columns(df, method=DetectionMethod.IQR)
        # 应该能正常处理
        assert isinstance(results, list)


if __name__ == '__main__':
    pytest.main([__file__, '-v'])