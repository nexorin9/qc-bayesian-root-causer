#!/usr/bin/env python3
"""
数据加载器模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
import json
import tempfile
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from data_loader import (
    detect_file_format,
    load_csv,
    load_excel,
    load_json,
    load_data,
    validate_dataframe,
    clean_data,
    get_column_stats,
    detect_anomalies_iqr,
    load_and_validate,
    DataLoadError,
    DataValidationError
)


class TestDetectFileFormat:
    """测试文件格式检测"""

    def test_csv_format(self, tmp_path):
        csv_file = tmp_path / "test.csv"
        csv_file.write_text("a,b,c\n1,2,3")
        assert detect_file_format(str(csv_file)) == 'csv'

    def test_xlsx_format(self, tmp_path):
        xlsx_file = tmp_path / "test.xlsx"
        assert detect_file_format(str(xlsx_file)) == 'excel'

    def test_xls_format(self, tmp_path):
        xls_file = tmp_path / "test.xls"
        assert detect_file_format(str(xls_file)) == 'excel'

    def test_json_format(self, tmp_path):
        json_file = tmp_path / "test.json"
        json_file.write_text('{"a": 1}')
        assert detect_file_format(str(json_file)) == 'json'

    def test_unsupported_format(self, tmp_path):
        txt_file = tmp_path / "test.txt"
        txt_file.write_text("hello")
        with pytest.raises(DataLoadError):
            detect_file_format(str(txt_file))


class TestLoadCSV:
    """测试CSV加载"""

    def test_load_simple_csv(self, tmp_path):
        csv_file = tmp_path / "simple.csv"
        csv_file.write_text("name,value,score\nA,10,85.5\nB,20,90.0\nC,15,88.0")

        df = load_csv(str(csv_file))
        assert len(df) == 3
        assert list(df.columns) == ['name', 'value', 'score']
        assert df['name'].tolist() == ['A', 'B', 'C']

    def test_load_csv_with_missing_values(self, tmp_path):
        csv_file = tmp_path / "missing.csv"
        csv_file.write_text("a,b,c\n1,2,3\n4,,5\n,7,8")

        df = load_csv(str(csv_file))
        assert len(df) == 3
        assert pd.isnull(df.loc[1, 'b'])
        assert pd.isnull(df.loc[2, 'a'])


class TestLoadExcel:
    """测试Excel加载"""

    def test_load_excel_simple(self, tmp_path):
        excel_file = tmp_path / "simple.xlsx"
        df_orig = pd.DataFrame({
            'id': [1, 2, 3],
            'name': ['科室A', '科室B', '科室C'],
            'rate': [0.85, 0.92, 0.78]
        })
        df_orig.to_excel(excel_file, index=False)

        df = load_excel(str(excel_file))
        assert len(df) == 3
        assert 'id' in df.columns
        assert 'name' in df.columns


class TestLoadJSON:
    """测试JSON加载"""

    def test_load_json_records(self, tmp_path):
        json_file = tmp_path / "records.json"
        data = [
            {"department": "A", "infection_rate": 0.05},
            {"department": "B", "infection_rate": 0.03}
        ]
        json_file.write_text(json.dumps(data), encoding='utf-8')

        df = load_json(str(json_file))
        assert len(df) == 2
        assert 'department' in df.columns
        assert 'infection_rate' in df.columns

    def test_load_json_columns(self, tmp_path):
        json_file = tmp_path / "columns.json"
        data = {
            "department": ["内科", "外科", "儿科"],
            "rate": [0.05, 0.03, 0.02]
        }
        json_file.write_text(json.dumps(data))

        df = load_json(str(json_file))
        assert len(df) == 3


class TestLoadData:
    """测试通用加载函数"""

    def test_load_auto_detect_csv(self, tmp_path):
        csv_file = tmp_path / "auto.csv"
        csv_file.write_text("x,y,z\n1,2,3")

        df = load_data(str(csv_file))
        assert len(df) == 1

    def test_load_auto_detect_json(self, tmp_path):
        json_file = tmp_path / "auto.json"
        json_file.write_text('[{"a": 1}]')

        df = load_data(str(json_file))
        assert len(df) == 1

    def test_load_nonexistent_file(self):
        with pytest.raises(DataLoadError):
            load_data("/nonexistent/path/file.csv")


class TestValidateDataFrame:
    """测试数据校验"""

    def test_validate_empty_dataframe(self):
        df = pd.DataFrame()
        result = validate_dataframe(df)
        assert result['is_valid'] is False
        assert "数据表为空" in result['errors']

    def test_validate_missing_required_columns(self):
        df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        result = validate_dataframe(df, required_columns=['x', 'y', 'z'])
        assert result['is_valid'] is False
        assert 'x' in result['missing_columns']
        assert 'y' in result['missing_columns']
        assert 'z' in result['missing_columns']

    def test_validate_success(self):
        df = pd.DataFrame({
            'department': ['内科', '外科'],
            'rate': [0.05, 0.03],
            'count': [10, 8]
        })
        result = validate_dataframe(df, required_columns=['department', 'rate'])
        assert result['is_valid'] is True
        assert result['row_count'] == 2
        assert result['column_count'] == 3
        assert len(result['numeric_columns']) == 2
        assert len(result['categorical_columns']) == 1

    def test_validate_null_counts(self):
        df = pd.DataFrame({
            'a': [1, None, 3],
            'b': ['x', 'y', None]
        })
        result = validate_dataframe(df)
        assert result['null_counts']['a'] == 1
        assert result['null_counts']['b'] == 1


class TestCleanData:
    """测试数据清洗"""

    def test_drop_duplicates(self):
        df = pd.DataFrame({
            'a': [1, 2, 2, 3],
            'b': ['x', 'y', 'y', 'z']
        })
        result = clean_data(df, drop_duplicates=True)
        assert len(result) == 3

    def test_fillna_zero(self):
        df = pd.DataFrame({
            'a': [1, None, 3],
            'b': [None, 'y', 'z']
        })
        result = clean_data(df, fillna_method='zero')
        assert result['a'].tolist() == [1, 0, 3]
        assert result['b'].tolist() == [0, 'y', 'z']

    def test_fillna_mean(self):
        df = pd.DataFrame({
            'a': [1.0, None, 3.0, 4.0],
            'b': ['x', 'y', 'z', 'w']
        })
        result = clean_data(df, fillna_method='mean')
        assert result['a'].tolist()[1] == pytest.approx(2.67, rel=0.1)

    def test_fillna_median(self):
        df = pd.DataFrame({
            'a': [1.0, None, 3.0],
            'b': ['x', 'y', 'z']
        })
        result = clean_data(df, fillna_method='median')
        assert result['a'].tolist()[1] == 2.0


class TestGetColumnStats:
    """测试列统计"""

    def test_numeric_column_stats(self):
        df = pd.DataFrame({
            'score': [10, 20, 30, 40, 50]
        })
        stats = get_column_stats(df, 'score')
        assert stats['column'] == 'score'
        assert stats['mean'] == 30.0
        assert stats['median'] == 30.0
        assert stats['min'] == 10
        assert stats['max'] == 50

    def test_categorical_column_stats(self):
        df = pd.DataFrame({
            'dept': ['内科', '外科', '内科', '儿科', '外科']
        })
        stats = get_column_stats(df, 'dept')
        assert stats['column'] == 'dept'
        assert stats['unique_count'] == 3
        assert '内科' in stats['top_values']

    def test_nonexistent_column(self):
        df = pd.DataFrame({'a': [1, 2]})
        with pytest.raises(ValueError):
            get_column_stats(df, 'nonexistent')


class TestDetectAnomaliesIQR:
    """测试IQR异常检测"""

    def test_detect_no_anomalies(self):
        df = pd.DataFrame({'value': [10, 20, 30, 40, 50]})
        anomalies = detect_anomalies_iqr(df, 'value')
        assert anomalies.sum() == 0

    def test_detect_with_anomalies(self):
        df = pd.DataFrame({'value': [10, 20, 30, 40, 100]})
        anomalies = detect_anomalies_iqr(df, 'value', factor=1.5)
        assert anomalies.sum() == 1
        assert anomalies.iloc[4] == True

    def test_non_numeric_column(self):
        df = pd.DataFrame({'cat': ['a', 'b', 'c']})
        with pytest.raises(ValueError):
            detect_anomalies_iqr(df, 'cat')


class TestLoadAndValidate:
    """测试加载并校验"""

    def test_load_and_validate_success(self, tmp_path):
        csv_file = tmp_path / "valid.csv"
        csv_file.write_text("department,rate\nA,0.05\nB,0.03", encoding='utf-8')

        df = load_and_validate(
            str(csv_file),
            required_columns=['department', 'rate']
        )
        assert len(df) == 2
        assert 'department' in df.columns

    def test_load_and_validate_missing_columns(self, tmp_path):
        csv_file = tmp_path / "invalid.csv"
        csv_file.write_text("department\nA", encoding='utf-8')

        with pytest.raises(DataValidationError):
            load_and_validate(str(csv_file), required_columns=['department', 'missing_col'])


if __name__ == '__main__':
    pytest.main([__file__, '-v'])