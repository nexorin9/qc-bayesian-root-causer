#!/usr/bin/env python3
"""
统一日志系统模块
支持DEBUG/INFO/WARNING/ERROR级别，输出到文件和控制台
"""

import logging
import sys
from pathlib import Path
from datetime import datetime
from typing import Optional


# 全局日志器实例
_logger: Optional[logging.Logger] = None
_verbose_mode: bool = False


def setup_logger(
    name: str = "qc_bayesian_root_causer",
    log_dir: str = "logs",
    log_file: str = "inference.log",
    level: int = logging.INFO,
    verbose: bool = False
) -> logging.Logger:
    """
    设置日志系统

    Args:
        name: 日志器名称
        log_dir: 日志目录
        log_file: 日志文件名
        level: 日志级别
        verbose: 是否为verbose模式（输出更详细日志）

    Returns:
        配置好的日志器
    """
    global _logger, _verbose_mode
    _verbose_mode = verbose

    # 如果已存在，直接返回
    if _logger is not None:
        return _logger

    logger = logging.getLogger(name)

    # 设置日志级别
    if verbose:
        logger.setLevel(logging.DEBUG)
    else:
        logger.setLevel(level)

    # 避免重复添加handler
    if logger.handlers:
        return logger

    # 创建日志格式
    detailed_formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - [%(filename)s:%(lineno)d] - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    simple_formatter = logging.Formatter(
        '%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )

    # 1. 文件Handler - 输出到logs/inference.log
    log_path = Path(log_dir)
    log_path.mkdir(parents=True, exist_ok=True)
    file_handler = logging.FileHandler(
        log_path / log_file,
        encoding='utf-8'
    )
    file_handler.setLevel(logging.DEBUG)  # 文件记录所有级别
    file_handler.setFormatter(detailed_formatter)

    # 2. 控制台Handler
    console_handler = logging.StreamHandler(sys.stdout)
    if verbose:
        console_handler.setLevel(logging.DEBUG)
    else:
        console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(simple_formatter)

    # 添加处理器
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    # 防止日志向上传播
    logger.propagate = False

    _logger = logger
    return logger


def get_logger(name: Optional[str] = None) -> logging.Logger:
    """
    获取日志器

    Args:
        name: 日志器名称（可选，默认返回全局日志器）

    Returns:
        日志器实例
    """
    global _logger

    if _logger is None:
        _logger = setup_logger()

    if name:
        # 返回指定名称的日志器（子日志器）
        return _logger.getChild(name)

    return _logger


def set_verbose(verbose: bool) -> None:
    """设置verbose模式"""
    global _verbose_mode, _logger

    _verbose_mode = verbose

    if _logger is None:
        return

    # 更新控制台handler级别
    for handler in _logger.handlers:
        if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
            if verbose:
                handler.setLevel(logging.DEBUG)
            else:
                handler.setLevel(logging.INFO)


def log_debug(message: str, name: Optional[str] = None) -> None:
    """记录DEBUG级别日志"""
    logger = get_logger(name)
    logger.debug(message)


def log_info(message: str, name: Optional[str] = None) -> None:
    """记录INFO级别日志"""
    logger = get_logger(name)
    logger.info(message)


def log_warning(message: str, name: Optional[str] = None) -> None:
    """记录WARNING级别日志"""
    logger = get_logger(name)
    logger.warning(message)


def log_error(message: str, name: Optional[str] = None) -> None:
    """记录ERROR级别日志"""
    logger = get_logger(name)
    logger.error(message)


def log_exception(message: str, name: Optional[str] = None) -> None:
    """记录ERROR级别日志（包含异常堆栈）"""
    logger = get_logger(name)
    logger.exception(message)


class LoggerContext:
    """
    日志上下文管理器
    用于在代码块中临时改变日志级别
    """

    def __init__(self, verbose: bool = True):
        self.verbose = verbose
        self.previous_level: Optional[int] = None
        self.logger = get_logger()

    def __enter__(self):
        if self.logger:
            # 保存当前控制台handler的级别
            for handler in self.logger.handlers:
                if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                    self.previous_level = handler.level
                    handler.setLevel(logging.DEBUG)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.logger and self.previous_level is not None:
            # 恢复原有级别
            for handler in self.logger.handlers:
                if isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler):
                    handler.setLevel(self.previous_level)
        return False


class LogSection:
    """
    日志分段管理器
    用于标记代码段的开始和结束
    """

    def __init__(self, name: str, logger: Optional[logging.Logger] = None):
        self.name = name
        self.logger = logger or get_logger()
        self.start_time: Optional[datetime] = None

    def __enter__(self):
        self.start_time = datetime.now()
        self.logger.info(f"[{self.name}] 开始")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        elapsed = (datetime.now() - self.start_time).total_seconds() if self.start_time else 0
        if exc_type is None:
            self.logger.info(f"[{self.name}] 完成 (耗时: {elapsed:.2f}秒)")
        else:
            self.logger.error(f"[{self.name}] 失败 (耗时: {elapsed:.2f}秒, 错误: {exc_val})")
        return False


def reset_logger() -> None:
    """重置全局日志器（用于测试）"""
    global _logger, _verbose_mode
    if _logger:
        # 清除所有handler
        for handler in _logger.handlers[:]:
            handler.close()
            _logger.removeHandler(handler)
    _logger = None
    _verbose_mode = False


if __name__ == '__main__':
    # 测试日志系统
    print("测试日志系统...")

    # 测试基本日志
    logger = setup_logger(verbose=False)
    log_info("这是INFO级别日志")
    log_debug("这是DEBUG级别日志（不应显示）")
    log_warning("这是WARNING级别日志")
    log_error("这是ERROR级别日志")

    print("\n--- 切换到verbose模式 ---")
    set_verbose(True)
    log_info("Verbose模式下的INFO日志")
    log_debug("Verbose模式下的DEBUG日志")

    print("\n--- 使用LogSection ---")
    with LogSection("测试分段"):
        log_info("在分段内记录的日志")

    print("\n--- 使用LoggerContext ---")
    with LoggerContext(verbose=True):
        log_debug("临时DEBUG级别日志")

    print("\n日志系统测试完成")