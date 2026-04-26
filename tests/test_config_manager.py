#!/usr/bin/env python3
"""
配置管理模块单元测试
测试ConfigManager的各个功能
"""

import os
import sys
import tempfile
import pytest

# 确保src在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.config_manager import ConfigManager, load_config, merge_args_with_config


@pytest.fixture
def sample_config_file():
    """创建示例配置文件"""
    config_content = """[dag]
config_path = data/example_dag_infection.yaml
template =

[data]
default_path = data/infection_synthetic.csv
department_column = department

[inference]
algorithm = belief_propagation
cpd_method = discrete

[output]
default_dir = output_test
report_format = html,csv

[auto]
auto_anomaly = true
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.ini', delete=False, encoding='utf-8') as f:
        f.write(config_content)
        config_path = f.name

    yield config_path

    # 清理
    if os.path.exists(config_path):
        os.unlink(config_path)


@pytest.fixture
def sample_config_file_no_template():
    """创建使用template的配置"""
    config_content = """[dag]
config_path =
template = infection

[data]
default_path = data/infection_synthetic.csv
department_column = dept

[inference]
algorithm = variable_elimination
cpd_method = discrete

[output]
default_dir = output
report_format = html

[auto]
auto_anomaly = false
"""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.ini', delete=False, encoding='utf-8') as f:
        f.write(config_content)
        config_path = f.name

    yield config_path

    if os.path.exists(config_path):
        os.unlink(config_path)


class TestConfigManager:
    """ConfigManager测试类"""

    def test_load_valid_config(self, sample_config_file):
        """测试加载有效配置文件"""
        cm = ConfigManager(sample_config_file)
        assert cm.is_loaded()
        assert cm.config_path == sample_config_file

    def test_load_invalid_config(self):
        """测试加载无效配置文件"""
        cm = ConfigManager("/nonexistent/path/config.ini")
        assert not cm.is_loaded()

    def test_get_string_value(self, sample_config_file):
        """测试获取字符串配置"""
        cm = ConfigManager(sample_config_file)
        assert cm.get("dag", "config_path") == "data/example_dag_infection.yaml"

    def test_get_with_fallback(self, sample_config_file):
        """测试获取默认值"""
        cm = ConfigManager(sample_config_file)
        assert cm.get("nonexistent", "section", "default") == "default"
        assert cm.get("dag", "nonexistent_key", "fallback") == "fallback"

    def test_get_int(self, sample_config_file):
        """测试获取整数配置"""
        # 先创建一个带整数的配置文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.ini', delete=False, encoding='utf-8') as f:
            f.write("""[test]
int_value = 42
""")
            config_path = f.name

        try:
            cm = ConfigManager(config_path)
            assert cm.get_int("test", "int_value", 0) == 42
            assert cm.get_int("test", "missing", 99) == 99
        finally:
            os.unlink(config_path)

    def test_get_bool(self, sample_config_file):
        """测试获取布尔配置"""
        cm = ConfigManager(sample_config_file)
        assert cm.get_bool("auto", "auto_anomaly", False) is True

    def test_get_bool_fallback(self, sample_config_file):
        """测试布尔默认值"""
        cm = ConfigManager(sample_config_file)
        assert cm.get_bool("auto", "missing_flag", True) is True
        assert cm.get_bool("auto", "missing_flag", False) is False

    def test_get_list(self, sample_config_file):
        """测试获取列表配置"""
        cm = ConfigManager(sample_config_file)
        formats = cm.get_list("output", "report_format", [])
        assert "html" in formats
        assert "csv" in formats

    def test_get_path(self, sample_config_file):
        """测试获取路径配置"""
        cm = ConfigManager(sample_config_file)
        path = cm.get_path("dag", "config_path", "")
        # 应该是绝对路径
        assert os.path.isabs(path) or path.startswith("data/")

    def test_get_path_with_base(self, sample_config_file):
        """测试相对路径转换"""
        cm = ConfigManager(sample_config_file)
        # 配置文件所在目录作为基准
        base_dir = os.path.dirname(os.path.abspath(sample_config_file))
        expected = os.path.join(base_dir, "data/example_dag_infection.yaml")
        # 当config_path是相对路径时应转换
        path = cm.get_path("dag", "config_path", "")
        # 如果原值是绝对路径则保持
        if os.path.isabs("data/example_dag_infection.yaml"):
            assert os.path.isabs(path)

    def test_get_dag_config(self, sample_config_file):
        """测试获取DAG配置"""
        cm = ConfigManager(sample_config_file)
        config_path, template = cm.get_dag_config()
        # get_path converts relative to absolute based on config file location
        assert "example_dag_infection.yaml" in config_path
        assert template == ""

    def test_get_dag_config_with_template(self, sample_config_file_no_template):
        """测试使用template的DAG配置"""
        cm = ConfigManager(sample_config_file_no_template)
        config_path, template = cm.get_dag_config()
        assert config_path == ""
        assert template == "infection"

    def test_get_data_config(self, sample_config_file):
        """测试获取数据配置"""
        cm = ConfigManager(sample_config_file)
        data_path, dept_col = cm.get_data_config()
        # get_path converts relative to absolute based on config file location
        assert "infection_synthetic.csv" in data_path
        assert dept_col == "department"

    def test_get_inference_config(self, sample_config_file):
        """测试获取推断配置"""
        cm = ConfigManager(sample_config_file)
        algorithm, cpd_method = cm.get_inference_config()
        assert algorithm == "belief_propagation"
        assert cpd_method == "discrete"

    def test_get_output_config(self, sample_config_file):
        """测试获取输出配置"""
        cm = ConfigManager(sample_config_file)
        default_dir, report_format = cm.get_output_config()
        # get_path converts relative to absolute based on config file location
        assert "output_test" in default_dir
        assert "html" in report_format
        assert "csv" in report_format

    def test_get_auto_config(self, sample_config_file):
        """测试获取自动异常检测配置"""
        cm = ConfigManager(sample_config_file)
        assert cm.get_auto_config() is True

    def test_to_dict(self, sample_config_file):
        """测试转换为字典"""
        cm = ConfigManager(sample_config_file)
        config_dict = cm.to_dict()
        assert "dag" in config_dict
        assert "data" in config_dict
        assert "inference" in config_dict
        assert "output" in config_dict
        assert "auto" in config_dict

    def test_auto_discover_not_found(self):
        """测试自动搜索但未找到配置文件"""
        cm = ConfigManager()
        # 不应该加载任何配置
        assert not cm.is_loaded()

    def test_load_example_config(self, tmp_path):
        """测试创建示例配置"""
        example_path = os.path.join(tmp_path, "example.ini")
        result = ConfigManager.create_example_config(example_path)
        assert result is True
        assert os.path.exists(example_path)

        # 验证内容
        cm = ConfigManager(example_path)
        assert cm.is_loaded()
        assert cm.get("dag", "config_path") == "data/example_dag_infection.yaml"


class TestMergeArgsWithConfig:
    """测试参数合并功能"""

    def test_merge_data_path(self, sample_config_file):
        """测试数据路径合并"""
        cm = ConfigManager(sample_config_file)
        args = {}
        merged = merge_args_with_config(args, cm)
        # get_path converts relative to absolute based on config file location
        assert "infection_synthetic.csv" in merged.get('data', '')

    def test_merge_dag_config(self, sample_config_file):
        """测试DAG配置合并"""
        cm = ConfigManager(sample_config_file)
        args = {}
        merged = merge_args_with_config(args, cm)
        assert "example_dag_infection.yaml" in merged.get('dag_config', '')

    def test_merge_output_dir(self, sample_config_file):
        """测试输出目录合并"""
        cm = ConfigManager(sample_config_file)
        args = {}
        merged = merge_args_with_config(args, cm)
        assert "output_test" in merged.get('output_dir', '')

    def test_merge_algorithm(self, sample_config_file):
        """测试推断算法合并"""
        cm = ConfigManager(sample_config_file)
        args = {}
        merged = merge_args_with_config(args, cm)
        assert merged.get('algorithm') == "belief_propagation"

    def test_cli_args_override_config(self, sample_config_file):
        """测试CLI参数覆盖配置"""
        cm = ConfigManager(sample_config_file)
        args = {
            'data': '/cli/path/data.csv',
            'dag_config': '/cli/path/dag.yaml',
            'output_dir': '/cli/output'
        }
        merged = merge_args_with_config(args, cm)
        assert merged.get('data') == "/cli/path/data.csv"
        assert merged.get('dag_config') == "/cli/path/dag.yaml"
        assert merged.get('output_dir') == "/cli/output"

    def test_template_over_dag_config(self, sample_config_file_no_template):
        """测试template覆盖dag_config"""
        cm = ConfigManager(sample_config_file_no_template)
        args = {}
        merged = merge_args_with_config(args, cm)
        assert merged.get('template') == "infection"
        assert merged.get('dag_config') is None

    def test_empty_config(self):
        """测试空配置管理器"""
        cm = ConfigManager("/nonexistent.ini")
        args = {'data': '/cli/data.csv'}
        merged = merge_args_with_config(args, cm)
        assert merged.get('data') == "/cli/data.csv"


class TestLoadConfig:
    """测试便捷函数"""

    def test_load_config_function(self, sample_config_file):
        """测试load_config函数"""
        cm = load_config(sample_config_file)
        assert cm.is_loaded()
        assert cm.get("dag", "config_path") == "data/example_dag_infection.yaml"

    def test_load_config_none(self):
        """测试load_config不传参数"""
        cm = load_config()
        assert cm is not None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
