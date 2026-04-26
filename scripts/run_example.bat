@echo off
REM =============================================================================
REM 质控异常贝叶斯因果追溯引擎 - 示例运行脚本 (Windows)
REM QC Bayesian Root Cause Engine - Example Run Script (Windows)
REM =============================================================================
REM 本脚本演示完整流程：加载数据 → 配置DAG → 注入异常 → 推断 → 生成报告
REM =============================================================================

setlocal enabledelayedexpansion

REM 配置路径
set "SCRIPT_DIR=%~dp0"
set "PROJECT_DIR=%SCRIPT_DIR.."
set "DATA_DIR=%PROJECT_DIR%\data"
set "OUTPUT_DIR=%PROJECT_DIR%\output_example"

echo =============================================================================
echo 质控异常贝叶斯因果追溯引擎 - 示例运行
echo QC Bayesian Root Cause Engine - Example Run
echo =============================================================================
echo.

REM 1. 清理旧输出
echo [1/5] 清理旧输出目录...
if exist "%OUTPUT_DIR%" rmdir /s /q "%OUTPUT_DIR%"
mkdir "%OUTPUT_DIR%"
echo 输出目录: %OUTPUT_DIR%
echo.

REM 2. 检查数据文件
echo [2/5] 检查数据文件...
if not exist "%DATA_DIR%\infection_synthetic.csv" (
    echo 错误: 数据文件不存在: %DATA_DIR%\infection_synthetic.csv
    exit /b 1
)
echo 数据文件: %DATA_DIR%\infection_synthetic.csv
echo.

REM 3. 检查DAG配置文件
echo [3/5] 检查DAG配置文件...
if not exist "%DATA_DIR%\example_dag_infection.yaml" (
    echo 错误: DAG配置文件不存在: %DATA_DIR%\example_dag_infection.yaml
    exit /b 1
)
echo DAG配置: %DATA_DIR%\example_dag_infection.yaml
echo.

REM 4. 运行推断
echo [4/5] 运行贝叶斯推断...
echo 异常配置: infection_rate:HIGH
echo -------------------------------------------------------------------------------

cd /d "%PROJECT_DIR%"
python -m src.main ^
    --data "%DATA_DIR%\infection_synthetic.csv" ^
    --dag-config "%DATA_DIR%\example_dag_infection.yaml" ^
    --anomaly infection_rate:HIGH ^
    --output-dir "%OUTPUT_DIR%" ^
    --verbose

echo -------------------------------------------------------------------------------
echo.

REM 5. 检查输出
echo [5/5] 检查输出结果...
if exist "%OUTPUT_DIR%" (
    echo 输出目录内容:
    dir /b "%OUTPUT_DIR%\"
    echo.
    echo ✓ 推断流程完成!
    echo 输出目录: %OUTPUT_DIR%
) else (
    echo 错误: 输出目录未生成
    exit /b 1
)

echo.
echo =============================================================================
echo 示例运行完成!
echo =============================================================================
echo.
echo 下一步建议:
echo   1. 查看输出目录中的 HTML 报告
echo   2. 查看根因排名 CSV 文件
echo   3. 尝试其他异常配置，如:
echo      python -m src.main --data %%DATA_DIR%%\infection_synthetic.csv \
echo          --template infection --anomaly catheter_infection:HIGH --output-dir ^<output^>
echo   4. 尝试交互模式:
echo      python -m src.main --interactive --template infection \
echo          --data %%DATA_DIR%%\infection_synthetic.csv --output-dir ^<output^>

endlocal