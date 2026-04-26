#!/usr/bin/env python3
"""
数据加载器模块
支持 CSV/Excel/JSON 格式的质控指标数据加载与校验
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, List, Dict, Any, Union


class DataLoadError(Exception):
    """数据加载异常"""
    pass


class DataValidationError(Exception):
    """数据校验异常"""
    pass


def detect_file_format(file_path: str) -> str:
    """
    根据文件扩展名检测文件格式

    Args:
        file_path: 文件路径

    Returns:
        文件格式 ('csv', 'excel', 'json')

    Raises:
        DataLoadError: 不支持的文件格式
    """
    ext = Path(file_path).suffix.lower()
    format_map = {
        '.csv': 'csv',
        '.xlsx': 'excel',
        '.xls': 'excel',
        '.json': 'json'
    }
    if ext not in format_map:
        raise DataLoadError(f"不支持的文件格式: {ext}，支持的格式: CSV, Excel, JSON")
    return format_map[ext]


def load_csv(file_path: str, **kwargs) -> pd.DataFrame:
    """
    加载 CSV 文件

    Args:
        file_path: CSV 文件路径
        **kwargs: pandas.read_csv 额外参数

    Returns:
        DataFrame
    """
    try:
        df = pd.read_csv(file_path, **kwargs)
        return df
    except Exception as e:
        raise DataLoadError(f"加载CSV文件失败: {file_path}, 错误: {str(e)}")


def load_excel(file_path: str, sheet_name: Optional[Union[str, int]] = 0, **kwargs) -> pd.DataFrame:
    """
    加载 Excel 文件

    Args:
        file_path: Excel 文件路径
        sheet_name: 工作表名称或索引
        **kwargs: pandas.read_excel 额外参数

    Returns:
        DataFrame
    """
    try:
        df = pd.read_excel(file_path, sheet_name=sheet_name, **kwargs)
        return df
    except Exception as e:
        raise DataLoadError(f"加载Excel文件失败: {file_path}, 错误: {str(e)}")


def load_json(file_path: str, **kwargs) -> pd.DataFrame:
    """
    加载 JSON 文件

    Args:
        file_path: JSON 文件路径
        **kwargs: pandas.read_json 额外参数

    Returns:
        DataFrame
    """
    try:
        # 支持多种 JSON 格式
        df = pd.read_json(file_path, **kwargs)
        return df
    except Exception as e:
        raise DataLoadError(f"加载JSON文件失败: {file_path}, 错误: {str(e)}")


def load_data(file_path: str, **kwargs) -> pd.DataFrame:
    """
    自动识别格式并加载数据

    Args:
        file_path: 数据文件路径 (CSV/Excel/JSON)
        **kwargs: 底层加载函数的额外参数

    Returns:
        DataFrame

    Raises:
        DataLoadError: 加载失败
    """
    if not Path(file_path).exists():
        raise DataLoadError(f"文件不存在: {file_path}")

    file_format = detect_file_format(file_path)

    if file_format == 'csv':
        return load_csv(file_path, **kwargs)
    elif file_format == 'excel':
        return load_excel(file_path, **kwargs)
    elif file_format == 'json':
        return load_json(file_path, **kwargs)
    else:
        raise DataLoadError(f"不支持的文件格式: {file_format}")


def validate_dataframe(df: pd.DataFrame, required_columns: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    校验 DataFrame 的基本属性

    Args:
        df: 待校验的 DataFrame
        required_columns: 必须包含的列名列表

    Returns:
        校验结果字典，包含:
        - is_valid: 是否有效
        - row_count: 行数
        - column_count: 列数
        - columns: 列名列表
        - missing_columns: 缺失的必需列
        - null_counts: 每列空值数量
        - numeric_columns: 数值列
        - categorical_columns: 类别列
    """
    result = {
        'is_valid': True,
        'row_count': len(df),
        'column_count': len(df.columns),
        'columns': list(df.columns),
        'missing_columns': [],
        'null_counts': {},
        'numeric_columns': [],
        'categorical_columns': [],
        'errors': []
    }

    # 检查空表
    if df.empty:
        result['is_valid'] = False
        result['errors'].append("数据表为空")
        return result

    # 检查必需列
    if required_columns:
        missing = set(required_columns) - set(df.columns)
        if missing:
            result['is_valid'] = False
            result['missing_columns'] = list(missing)
            result['errors'].append(f"缺少必需列: {missing}")

    # 统计空值
    result['null_counts'] = df.isnull().sum().to_dict()

    # 识别数值列和类别列
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    result['numeric_columns'] = numeric_cols
    result['categorical_columns'] = categorical_cols

    return result


def clean_data(df: pd.DataFrame,
                fillna_method: Optional[str] = None,
                drop_duplicates: bool = True) -> pd.DataFrame:
    """
    数据清洗

    Args:
        df: 原始 DataFrame
        fillna_method: 空值填充方式
            - 'mean': 数值列用均值
            - 'median': 数值列用中位数
            - 'mode': 类别列用众数
            - 'zero': 用0填充
            - None: 不填充
        drop_duplicates: 是否删除重复行

    Returns:
        清洗后的 DataFrame
    """
    df_clean = df.copy()

    # 删除重复行
    if drop_duplicates:
        before = len(df_clean)
        df_clean = df_clean.drop_duplicates()
        after = len(df_clean)
        if before > after:
            print(f"[数据清洗] 删除 {before - after} 行重复数据")

    # 填充空值
    if fillna_method:
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        categorical_cols = df_clean.select_dtypes(include=['object', 'category']).columns

        if fillna_method == 'mean':
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].mean())
        elif fillna_method == 'median':
            df_clean[numeric_cols] = df_clean[numeric_cols].fillna(df_clean[numeric_cols].median())
        elif fillna_method == 'zero':
            df_clean = df_clean.fillna(0)
        elif fillna_method == 'mode' and len(categorical_cols) > 0:
            for col in categorical_cols:
                mode_val = df_clean[col].mode()
                if len(mode_val) > 0:
                    df_clean[col] = df_clean[col].fillna(mode_val[0])

    return df_clean


def get_column_stats(df: pd.DataFrame, column: str) -> Dict[str, Any]:
    """
    获取指定列的统计信息

    Args:
        df: DataFrame
        column: 列名

    Returns:
        统计信息字典
    """
    if column not in df.columns:
        raise ValueError(f"列不存在: {column}")

    col_data = df[column]

    stats = {
        'column': column,
        'dtype': str(col_data.dtype),
        'count': len(col_data),
        'null_count': col_data.isnull().sum(),
        'unique_count': col_data.nunique(),
    }

    if pd.api.types.is_numeric_dtype(col_data):
        stats.update({
            'mean': col_data.mean(),
            'std': col_data.std(),
            'min': col_data.min(),
            'max': col_data.max(),
            'median': col_data.median(),
            'q25': col_data.quantile(0.25),
            'q75': col_data.quantile(0.75),
        })
    else:
        value_counts = col_data.value_counts()
        stats.update({
            'top_values': value_counts.head(5).to_dict(),
            'mode': col_data.mode().tolist() if len(col_data.mode()) > 0 else None,
        })

    return stats


def detect_anomalies_iqr(df: pd.DataFrame, column: str, factor: float = 1.5) -> pd.Series:
    """
    基于 IQR (四分位距) 方法检测数值列异常值

    Args:
        df: DataFrame
        column: 列名（必须是数值列）
        factor: IQR 倍数因子，默认 1.5

    Returns:
        布尔 Series，True 表示异常值
    """
    if column not in df.columns:
        raise ValueError(f"列不存在: {column}")

    if not pd.api.types.is_numeric_dtype(df[column]):
        raise ValueError(f"列必须是数值类型: {column}")

    Q1 = df[column].quantile(0.25)
    Q3 = df[column].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - factor * IQR
    upper_bound = Q3 + factor * IQR

    return (df[column] < lower_bound) | (df[column] > upper_bound)


def load_and_validate(file_path: str,
                      required_columns: Optional[List[str]] = None,
                      clean: bool = True,
                      fillna_method: Optional[str] = None) -> pd.DataFrame:
    """
    加载并校验数据（便捷函数）

    Args:
        file_path: 数据文件路径
        required_columns: 必须包含的列名
        clean: 是否清洗数据
        fillna_method: 空值填充方式

    Returns:
        清洗并校验后的 DataFrame

    Raises:
        DataLoadError: 加载失败
        DataValidationError: 校验失败
    """
    # 加载数据
    print(f"[数据加载] 正在加载: {file_path}")
    df = load_data(file_path)
    print(f"[数据加载] 成功加载 {len(df)} 行 × {len(df.columns)} 列")

    # 校验数据
    validation = validate_dataframe(df, required_columns)
    if not validation['is_valid']:
        error_msg = f"数据校验失败: {validation['errors']}"
        if validation['missing_columns']:
            error_msg += f", 缺失列: {validation['missing_columns']}"
        raise DataValidationError(error_msg)

    # 清洗数据
    if clean:
        df = clean_data(df, fillna_method=fillna_method)
        print(f"[数据清洗] 完成，行数: {len(df)}")

    return df


# 便捷别名
load = load_data
validate = validate_dataframe
clean = clean_data