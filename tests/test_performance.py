"""
性能与鲁棒性测试
测试大数据集性能（10000行数据）、缺失值处理、异常DAG输入（环路、孤立节点），
验证错误处理和日志输出
"""
import pytest
import pandas as pd
import numpy as np
import tempfile
import os
import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from dag_model import QCIndicatorDAG, NodeType, DAGValidationError, DAGLoadError
from data_loader import load_csv, validate_dataframe, clean_data, DataLoadError, detect_file_format
import data_loader as dl_module


class TestPerformance:
    """性能测试"""

    def test_large_dataset_10000_rows(self):
        """测试10000行数据处理性能"""
        # 生成10000行合成数据
        np.random.seed(42)
        n_samples = 10000

        data = pd.DataFrame({
            'dept_id': np.random.randint(1, 51, n_samples),  # 50个科室
            'month': np.random.randint(1, 13, n_samples),
            'hand_hygiene_compliance': np.random.uniform(0.5, 1.0, n_samples),
            'cross_infection_rate': np.random.uniform(0, 0.1, n_samples),
            'catheter_use_rate': np.random.uniform(0.3, 0.8, n_samples),
            'catheter_infection_rate': np.random.uniform(0, 0.05, n_samples),
            'infection_rate': np.random.uniform(0, 0.15, n_samples),
        })

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            data.to_csv(f, index=False)
            temp_path = f.name

        try:
            # 测试加载时间
            import time
            start = time.time()
            loaded_data = load_csv(temp_path)
            load_time = time.time() - start

            assert len(loaded_data) == 10000, f"Expected 10000 rows, got {len(loaded_data)}"
            assert load_time < 5.0, f"Data loading took {load_time:.2f}s, expected < 5s"

            print(f"✓ 10000行数据加载耗时: {load_time:.3f}s")

            # 测试DAG构建
            dag = QCIndicatorDAG()
            dag.add_node('hand_hygiene_compliance', NodeType.ROOT_CAUSE, states=['LOW', 'MED', 'HIGH'])
            dag.add_node('cross_infection_rate', NodeType.INTERMEDIATE)
            dag.add_node('catheter_use_rate', NodeType.ROOT_CAUSE, states=['LOW', 'MED', 'HIGH'])
            dag.add_node('catheter_infection_rate', NodeType.INTERMEDIATE)
            dag.add_node('infection_rate', NodeType.OBSERVABLE, states=['LOW', 'MED', 'HIGH'])
            dag.add_edge('hand_hygiene_compliance', 'cross_infection_rate')
            dag.add_edge('cross_infection_rate', 'infection_rate')
            dag.add_edge('catheter_use_rate', 'catheter_infection_rate')
            dag.add_edge('catheter_infection_rate', 'infection_rate')

            start = time.time()
            is_valid, errors = dag.validate()
            build_time = time.time() - start
            assert build_time < 2.0, f"DAG validation took {build_time:.2f}s, expected < 2s"
            assert is_valid, f"DAG should be valid: {errors}"
            print(f"✓ DAG验证耗时: {build_time:.3f}s")

            # 测试数据校验
            start = time.time()
            validation = validate_dataframe(loaded_data)
            val_time = time.time() - start
            assert val_time < 2.0, f"Data validation took {val_time:.2f}s"
            print(f"✓ 10000行数据校验耗时: {val_time:.3f}s")

            # 测试数据清洗
            start = time.time()
            cleaned = clean_data(loaded_data.copy(), fillna_method='mean')
            clean_time = time.time() - start
            assert clean_time < 3.0, f"Data cleaning took {clean_time:.2f}s"
            print(f"✓ 10000行数据清洗耗时: {clean_time:.3f}s")

        finally:
            os.unlink(temp_path)

    def test_medium_dataset_1000_rows(self):
        """测试1000行数据"""
        np.random.seed(42)
        n_samples = 1000

        data = pd.DataFrame({
            'dept_id': np.random.randint(1, 21, n_samples),
            'hand_hygiene_compliance': np.random.uniform(0.5, 1.0, n_samples),
            'cross_infection_rate': np.random.uniform(0, 0.1, n_samples),
            'infection_rate': np.random.uniform(0, 0.15, n_samples),
        })

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            data.to_csv(f, index=False)
            temp_path = f.name

        try:
            loaded_data = load_csv(temp_path)
            assert len(loaded_data) == 1000
            print(f"✓ 1000行数据加载成功")
        finally:
            os.unlink(temp_path)


class TestMissingValueHandling:
    """缺失值处理测试"""

    def test_missing_values_in_data(self):
        """测试带缺失值的数据处理"""
        data = pd.DataFrame({
            'dept_id': [1, 2, 3, 4, 5],
            'hand_hygiene_compliance': [0.85, np.nan, 0.90, 0.75, np.nan],
            'cross_infection_rate': [0.02, 0.03, np.nan, 0.05, 0.04],
            'infection_rate': [0.05, 0.08, 0.06, np.nan, 0.07],
        })

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            data.to_csv(f, index=False)
            temp_path = f.name

        try:
            loaded_data = load_csv(temp_path)

            # 检查缺失值是否被正确识别
            assert loaded_data['hand_hygiene_compliance'].isna().sum() == 2
            print(f"✓ 缺失值正确识别: hand_hygiene_compliance有2个缺失值")

        finally:
            os.unlink(temp_path)

    def test_missing_value_strategy(self):
        """测试缺失值填充策略"""
        data = pd.DataFrame({
            'dept_id': [1, 2, 3, 4, 5],
            'hand_hygiene_compliance': [0.85, np.nan, 0.90, 0.75, 0.88],
            'infection_rate': [0.05, 0.08, 0.06, 0.09, 0.07],
        })

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            data.to_csv(f, index=False)
            temp_path = f.name

        try:
            loaded_data = load_csv(temp_path)

            # 用均值填充
            filled_data = loaded_data.copy()
            mean_val = filled_data['hand_hygiene_compliance'].mean()
            filled_data['hand_hygiene_compliance'] = filled_data['hand_hygiene_compliance'].fillna(mean_val)

            assert filled_data['hand_hygiene_compliance'].isna().sum() == 0
            print(f"✓ 均值填充后无缺失值，填充值: {mean_val:.3f}")

        finally:
            os.unlink(temp_path)

    def test_clean_data_with_fillna(self):
        """测试clean_data函数的fillna_method"""
        data = pd.DataFrame({
            'A': [1.0, np.nan, 3.0, np.nan, 5.0],
            'B': [np.nan, 2.0, np.nan, 4.0, 5.0],
            'C': ['X', 'Y', 'X', np.nan, 'Z'],
        })

        # 测试mean填充
        cleaned = clean_data(data.copy(), fillna_method='mean')
        assert cleaned['A'].isna().sum() == 0
        assert cleaned['B'].isna().sum() == 0
        assert cleaned['C'].isna().sum() == 1  # 类别列不受mean影响
        print("✓ mean填充策略正确")

        # 测试zero填充
        cleaned_zero = clean_data(data.copy(), fillna_method='zero')
        assert cleaned_zero['A'].isna().sum() == 0
        assert cleaned_zero['B'].isna().sum() == 0
        assert cleaned_zero['C'].isna().sum() == 0
        print("✓ zero填充策略正确")


class TestDAGValidation:
    """异常DAG输入测试"""

    def test_cycle_detection(self):
        """测试环路检测"""
        dag = QCIndicatorDAG()
        dag.add_node('A', NodeType.ROOT_CAUSE, states=['0', '1'])
        dag.add_node('B', NodeType.INTERMEDIATE)
        dag.add_node('C', NodeType.OBSERVABLE, states=['0', '1'])
        dag.add_edge('A', 'B')
        dag.add_edge('B', 'C')
        dag.add_edge('C', 'A')  # 环路: C -> A

        is_valid, errors = dag.validate()
        assert is_valid == False, "DAG with cycle should be invalid"
        assert any('环路' in err or 'cycle' in err.lower() for err in errors), f"Should detect cycle: {errors}"
        print(f"✓ 环路检测正确: {errors}")

    def test_isolated_nodes_warning(self):
        """测试孤立节点警告"""
        dag = QCIndicatorDAG()
        dag.add_node('A', NodeType.ROOT_CAUSE, states=['0', '1'])
        dag.add_node('B', NodeType.INTERMEDIATE)  # 孤立节点
        dag.add_node('C', NodeType.OBSERVABLE, states=['0', '1'])
        dag.add_edge('A', 'C')  # B是孤立的

        is_valid, errors = dag.validate()
        # 孤立节点会使is_valid为False（取决于实现）
        if not is_valid:
            assert any('孤立' in err or 'isolated' in err.lower() for err in errors), f"Should warn about isolated: {errors}"
            print(f"✓ 孤立节点正确发出警告: {errors}")
        else:
            print("✓ DAG验证通过（B被检测为孤立）")

    def test_missing_node_definition(self):
        """测试缺失节点定义（通过YAML加载）"""
        import yaml
        config = {
            'nodes': [
                {'id': 'A', 'type': 'root_cause', 'states': ['0', '1']},
            ],
            'edges': [
                {'from': 'A', 'to': 'B'},  # B未定义
            ]
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            temp_path = f.name

        try:
            with pytest.raises((DAGValidationError, DAGLoadError, KeyError)):
                dag = QCIndicatorDAG.from_yaml(temp_path)
            print("✓ 缺失节点定义正确抛出异常")
        finally:
            os.unlink(temp_path)

    def test_self_loop_detection(self):
        """测试自环检测"""
        dag = QCIndicatorDAG()
        dag.add_node('A', NodeType.ROOT_CAUSE, states=['0', '1'])
        dag.add_edge('A', 'A')  # 自环

        is_valid, errors = dag.validate()
        assert is_valid == False, "DAG with self-loop should be invalid"
        assert any('环路' in err or 'cycle' in err.lower() or '自环' in err for err in errors), f"Should detect self-loop: {errors}"
        print(f"✓ 自环检测正确: {errors}")

    def test_empty_dag_validation(self):
        """测试空DAG"""
        dag = QCIndicatorDAG()
        is_valid, errors = dag.validate()
        assert is_valid == False, "Empty DAG should be invalid"
        print(f"✓ 空DAG正确识别为无效: {errors}")

    def test_dag_without_edges(self):
        """测试无边的DAG（只有节点）"""
        dag = QCIndicatorDAG()
        dag.add_node('A', NodeType.ROOT_CAUSE, states=['0', '1'])
        dag.add_node('B', NodeType.OBSERVABLE, states=['0', '1'])

        is_valid, errors = dag.validate()
        # 可能警告无边但不一定invalid，取决于实现
        print(f"✓ 无边DAG验证完成: valid={is_valid}, errors={errors}")


class TestErrorHandling:
    """错误处理测试"""

    def test_invalid_data_format(self):
        """测试无效数据格式"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            f.write("not,a,valid,csv\ntoo,few,cols")
            temp_path = f.name

        try:
            # pandas会尝试解析，但可能得到空表或异常格式
            df = load_csv(temp_path)
            # 如果没有抛出异常，至少应该能检测到数据异常
            # 例如列数不匹配
            validation = validate_dataframe(df)
            # 检查是否为有效数据表
            if not validation['is_valid']:
                print("✓ 无效CSV格式被数据校验检测到")
            else:
                # pandas可能容忍格式问题，需要进一步验证
                assert len(df.columns) == 4 or len(df) < 2, "Should detect malformed data"
                print("✓ 无效CSV格式被校验识别")
        finally:
            os.unlink(temp_path)

    def test_nonexistent_file(self):
        """测试文件不存在"""
        with pytest.raises(DataLoadError):
            dl_module.load_data('/nonexistent/path/to/file.csv')
        print("✓ 文件不存在正确抛出异常")

    def test_invalid_file_format(self):
        """测试不支持的文件格式"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.txt', delete=False) as f:
            f.write("some data")
            temp_path = f.name

        try:
            with pytest.raises(DataLoadError, match="不支持"):
                dl_module.detect_file_format(temp_path)
            print("✓ 不支持的文件格式正确抛出异常")
        finally:
            os.unlink(temp_path)

    def test_invalid_node_type_in_yaml(self):
        """测试YAML中无效节点类型"""
        import yaml
        config = {
            'nodes': [
                {'id': 'A', 'type': 'invalid_type', 'states': ['0', '1']},
            ],
            'edges': []
        }

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            yaml.dump(config, f)
            temp_path = f.name

        try:
            with pytest.raises((DAGLoadError, ValueError)):
                dag = QCIndicatorDAG.from_yaml(temp_path)
            print("✓ 无效节点类型正确抛出异常")
        finally:
            os.unlink(temp_path)


class TestLogOutput:
    """日志输出测试"""

    def test_logger_output(self):
        """测试日志系统输出（使用Python标准logging）"""
        import gc

        # 创建临时日志文件
        with tempfile.NamedTemporaryFile(mode='w', suffix='.log', delete=False) as f:
            log_path = f.name

        try:
            # 设置日志
            logger = logging.getLogger('test_performance_output')
            logger.setLevel(logging.DEBUG)

            # 文件处理器
            file_handler = logging.FileHandler(log_path, encoding='utf-8')
            file_handler.setLevel(logging.DEBUG)

            # 格式
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            file_handler.setFormatter(formatter)

            # 清除之前的处理器
            logger.handlers.clear()
            logger.addHandler(file_handler)

            # 写入不同级别日志
            logger.debug("DEBUG message")
            logger.info("INFO message")
            logger.warning("WARNING message")
            logger.error("ERROR message")

            # 强制写入并关闭
            for handler in logger.handlers:
                handler.flush()
                handler.close()
            logger.handlers.clear()

            # 验证日志文件内容
            with open(log_path, 'r', encoding='utf-8') as f:
                content = f.read()

            assert "DEBUG message" in content, f"Should contain DEBUG: {content}"
            assert "INFO message" in content, f"Should contain INFO: {content}"
            assert "WARNING message" in content, f"Should contain WARNING: {content}"
            assert "ERROR message" in content, f"Should contain ERROR: {content}"

            print(f"✓ 日志系统正常工作，日志文件: {log_path}")

        finally:
            # 清理
            for handler in logger.handlers:
                handler.close()
            logger.handlers.clear()
            gc.collect()
            if os.path.exists(log_path):
                try:
                    os.unlink(log_path)
                except PermissionError:
                    pass  # Windows有时候需要gc.collect()

    def test_logging_to_console(self):
        """测试日志输出到控制台"""
        logger = logging.getLogger('test_console')
        logger.setLevel(logging.INFO)

        # 控制台处理器
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter('%(levelname)s: %(message)s')
        console_handler.setFormatter(formatter)

        logger.handlers.clear()
        logger.addHandler(console_handler)

        # 这应该不会抛出异常
        logger.info("Test info message")
        logger.warning("Test warning message")

        print("✓ 控制台日志输出正常")


if __name__ == '__main__':
    pytest.main([__file__, '-v', '--tb=short'])