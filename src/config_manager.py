#!/usr/bin/env python3
"""
配置文件管理模块
支持从.ini配置文件加载默认参数，减少CLI重复参数输入

配置项：
- DAG路径、数据路径、推断算法偏好、输出目录等
"""

import os
import configparser
from typing import Optional, Dict, Any, List


class ConfigManager:
    """
    配置管理器

    从.ini文件加载默认配置，支持以下section：
    [dag]
    config_path = data/example_dag_infection.yaml
    template = infection

    [data]
    default_path = data/infection_synthetic.csv
    department_column = department

    [inference]
    algorithm = variable_elimination
    cpd_method = discrete

    [output]
    default_dir = output
    report_format = html,csv

    [auto]
    auto_anomaly = true
    """

    DEFAULT_CONFIG_FILENAME = "qc_bayesian.ini"
    CONFIG_SEARCH_PATHS = [
        ".",  # 当前目录
        "~/.qc_bayesian/",  # 用户home目录
        os.path.dirname(__file__),  # src目录
    ]

    def __init__(self, config_path: Optional[str] = None):
        """
        初始化配置管理器

        Args:
            config_path: 配置文件路径，如果为None则自动搜索默认位置
        """
        self.config = configparser.ConfigParser()
        self.config_path: Optional[str] = None
        self._loaded = False

        if config_path:
            self.load(config_path)
        else:
            self._auto_discover()

    def _auto_discover(self) -> bool:
        """
        自动搜索配置文件

        Returns:
            是否找到配置文件
        """
        for search_dir in self.CONFIG_SEARCH_PATHS:
            expanded_dir = os.path.expanduser(search_dir)
            config_file = os.path.join(expanded_dir, self.DEFAULT_CONFIG_FILENAME)
            if os.path.exists(config_file):
                self.load(config_file)
                return True
        return False

    def load(self, config_path: str) -> bool:
        """
        加载配置文件

        Args:
            config_path: 配置文件路径

        Returns:
            是否成功加载
        """
        if not os.path.exists(config_path):
            return False

        try:
            self.config.read(config_path, encoding='utf-8')
            self.config_path = config_path
            self._loaded = True
            return True
        except Exception:
            return False

    def is_loaded(self) -> bool:
        """检查是否已加载配置"""
        return self._loaded

    def get(self, section: str, key: str, fallback: Any = None) -> Any:
        """
        获取配置项

        Args:
            section: 配置section
            key: 配置key
            fallback: 默认值

        Returns:
            配置值或默认值
        """
        try:
            return self.config.get(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError):
            return fallback

    def get_path(self, section: str, key: str, fallback: str = "") -> str:
        """
        获取路径配置项，支持相对路径转换

        Args:
            section: 配置section
            key: 配置key
            fallback: 默认值

        Returns:
            绝对路径
        """
        value = self.get(section, key, fallback)
        if not value:
            return fallback

        # 如果是相对路径且有配置文件路径基准
        if not os.path.isabs(value) and self.config_path:
            base_dir = os.path.dirname(os.path.abspath(self.config_path))
            value = os.path.join(base_dir, value)

        return value

    def get_int(self, section: str, key: str, fallback: int = 0) -> int:
        """获取整数配置"""
        try:
            return self.config.getint(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def get_bool(self, section: str, key: str, fallback: bool = False) -> bool:
        """获取布尔配置"""
        try:
            return self.config.getboolean(section, key)
        except (configparser.NoSectionError, configparser.NoOptionError, ValueError):
            return fallback

    def get_list(self, section: str, key: str, fallback: Optional[List[str]] = None, sep: str = ",") -> List[str]:
        """获取列表配置"""
        value = self.get(section, key)
        if not value:
            return fallback or []
        return [item.strip() for item in value.split(sep) if item.strip()]

    def get_dag_config(self) -> tuple:
        """
        获取DAG配置

        Returns:
            (config_path, template)  tuple
        """
        config_path = self.get_path("dag", "config_path", "")
        template = self.get("dag", "template", "")
        return config_path, template

    def get_data_config(self) -> tuple:
        """
        获取数据配置

        Returns:
            (data_path, department_column)  tuple
        """
        data_path = self.get_path("data", "default_path", "")
        dept_col = self.get("data", "department_column", "department")
        return data_path, dept_col

    def get_inference_config(self) -> tuple:
        """
        获取推断配置

        Returns:
            (algorithm, cpd_method)  tuple
        """
        algorithm = self.get("inference", "algorithm", "variable_elimination")
        cpd_method = self.get("inference", "cpd_method", "discrete")
        return algorithm, cpd_method

    def get_output_config(self) -> tuple:
        """
        获取输出配置

        Returns:
            (default_dir, report_format)  tuple
        """
        default_dir = self.get_path("output", "default_dir", "output")
        report_format = self.get_list("output", "report_format", ["html", "csv"])
        return default_dir, report_format

    def get_auto_config(self) -> bool:
        """
        获取自动异常检测配置

        Returns:
            auto_anomaly 是否启用
        """
        return self.get_bool("auto", "auto_anomaly", False)

    def to_dict(self) -> Dict[str, Any]:
        """
        将配置转换为字典

        Returns:
            配置字典
        """
        result = {}
        for section in self.config.sections():
            result[section] = dict(self.config.items(section))
        return result

    @staticmethod
    def create_example_config(output_path: str) -> bool:
        """
        创建示例配置文件

        Args:
            output_path: 输出路径

        Returns:
            是否成功
        """
        example_config = """[dag]
# DAG配置文件路径（与template互斥）
config_path = data/example_dag_infection.yaml
# 或使用预置模板: infection, surgery, transfusion, drug_reaction
# template = infection

[data]
# 默认数据文件路径
default_path = data/infection_synthetic.csv
# 科室列名
department_column = department

[inference]
# 推断算法: variable_elimination, belief_propagation
algorithm = variable_elimination
# CPD构建方法: discrete
cpd_method = discrete

[output]
# 默认输出目录
default_dir = output
# 报告格式（逗号分隔）: html, csv
report_format = html,csv

[auto]
# 是否自动检测异常: true, false
auto_anomaly = false
"""
        try:
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(example_config)
            return True
        except Exception:
            return False


def load_config(config_path: Optional[str] = None) -> ConfigManager:
    """
    加载配置管理器的便捷函数

    Args:
        config_path: 配置文件路径

    Returns:
        ConfigManager实例
    """
    return ConfigManager(config_path)


def merge_args_with_config(args: Dict[str, Any], config: ConfigManager) -> Dict[str, Any]:
    """
    将CLI参数与配置文件合并，CLI参数优先

    Args:
        args: CLI参数字典
        config: ConfigManager实例

    Returns:
        合并后的参数字典
    """
    merged = dict(args)

    # 如果CLI参数未指定，使用配置文件中的默认值
    if not merged.get('data') and config.is_loaded():
        data_path, _ = config.get_data_config()
        if data_path:
            merged['data'] = data_path

    if not merged.get('dag_config') and not merged.get('template') and config.is_loaded():
        dag_path, template = config.get_dag_config()
        if merged.get('template'):
            pass  # CLI的template优先
        elif dag_path:
            merged['dag_config'] = dag_path
        elif template:
            merged['template'] = template

    if not merged.get('output_dir') and config.is_loaded():
        output_dir, _ = config.get_output_config()
        if output_dir:
            merged['output_dir'] = output_dir

    if not merged.get('algorithm') and config.is_loaded():
        algorithm, _ = config.get_inference_config()
        if algorithm:
            merged['algorithm'] = algorithm

    if not merged.get('cpd_method') and config.is_loaded():
        _, cpd_method = config.get_inference_config()
        if cpd_method:
            merged['cpd_method'] = cpd_method

    if not merged.get('auto_anomaly') and config.is_loaded():
        merged['auto_anomaly'] = config.get_auto_config()

    if not merged.get('department_column') and config.is_loaded():
        _, dept_col = config.get_data_config()
        if dept_col:
            merged['department_column'] = dept_col

    return merged
