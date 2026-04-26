#!/usr/bin/env python3
"""
批量推断模块
对多个科室同时运行推断，生成科室根因异常排名总表和总览HTML大屏页面
"""

import sys
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from datetime import datetime

# 添加src目录到路径
src_path = Path(__file__).parent.parent
sys.path.insert(0, str(src_path))  # noqa: E402

from src.data_loader import load_data  # noqa: E402
from src.dag_model import QCIndicatorDAG  # noqa: E402
from src.cpd_builder import CPDBuilder  # noqa: E402
from src.inference_engine import BayesianInferenceEngine, InferenceResult, AlgorithmType  # noqa: E402
from src.root_cause_ranker import RootCauseRanker, RootCauseItem  # noqa: E402


class BatchInferenceError(Exception):
    """批量推断异常"""
    pass


class BatchInferenceConfigError(BatchInferenceError):
    """批量推断配置异常"""
    pass


@dataclass
class DepartmentResult:
    """单个科室的推断结果"""
    department: str
    inference_result: InferenceResult
    root_causes: List[RootCauseItem]
    evidence: Dict[str, str]
    top3_root_causes: List[Tuple[str, str, float]]  # [(node_id, state, prob), ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            'department': self.department,
            'evidence': self.evidence,
            'top3_root_causes': [
                {'node_id': n, 'state': s, 'probability': p}
                for n, s, p in self.top3_root_causes
            ],
            'all_root_causes': [
                {
                    'rank': i + 1,
                    'node_id': rc.node_id,
                    'description': rc.description or rc.node_id,
                    'state': rc.most_likely_state,
                    'probability': rc.probability,
                    'probability_pct': f"{rc.probability * 100:.1f}%"
                }
                for i, rc in enumerate(self.root_causes)
            ]
        }


class BatchInferenceEngine:
    """
    批量推断引擎

    对多个科室数据同时运行贝叶斯推断，
    生成科室根因异常排名总表和HTML总览大屏
    """

    def __init__(
        self,
        dag: QCIndicatorDAG,
        cpds: Dict[str, Any],
        department_column: str = 'department',
        algorithm: str = "variable_elimination",
        max_workers: int = 4
    ):
        """
        初始化批量推断引擎

        Args:
            dag: 因果DAG模型
            cpds: CPD字典
            department_column: 科室列名
            algorithm: 推断算法
            max_workers: 最大并行工作线程数
        """
        self.dag = dag
        self.cpds = cpds
        self.department_column = department_column
        self.algorithm = algorithm
        self.max_workers = max_workers
        self.department_results: Dict[str, DepartmentResult] = {}

        # 预计算科室无关的节点列表
        self.root_cause_nodes = dag.get_root_cause_nodes()

    def _detect_anomaly_for_department(
        self,
        dept_data
    ) -> Dict[str, str]:
        """
        为单个科室数据检测异常

        Args:
            dept_data: 单个科室的数据DataFrame

        Returns:
            异常节点字典 {节点ID: 状态}
        """
        anomalies = {}
        observable_nodes = self.dag.get_observable_nodes()

        for node_id in observable_nodes:
            if node_id not in dept_data.columns:
                continue

            node_info = self.dag.get_node_info(node_id)
            states = node_info['states']

            # 获取众数状态
            mode_vals = dept_data[node_id].mode()
            if len(mode_vals) == 0:
                continue
            most_common = mode_vals[0]

            # 判断是否为异常（HIGH/LOW通常是异常）
            if most_common in ['HIGH', 'LOW'] and most_common in states:
                anomalies[node_id] = most_common

        return anomalies

    def _run_single_department_inference(
        self,
        department: str,
        dept_data,
        evidence: Optional[Dict[str, str]] = None
    ) -> DepartmentResult:
        """
        为单个科室运行推断

        Args:
            department: 科室名称
            dept_data: 该科室的数据
            evidence: 手动提供的证据（可选）

        Returns:
            科室推断结果
        """
        try:
            # 自动检测异常或使用提供的证据
            if evidence is None:
                evidence = self._detect_anomaly_for_department(dept_data)

            if not evidence:
                # 如果没有检测到异常，使用默认异常（观测指标为HIGH）
                observable_nodes = self.dag.get_observable_nodes()
                if observable_nodes:
                    evidence = {observable_nodes[0]: 'HIGH'}

            # 构建该科室的推断引擎
            engine = BayesianInferenceEngine(self.dag, self.cpds)

            # 运行推断
            algo_type = AlgorithmType.VARIABLE_ELIMINATION
            if self.algorithm == "belief_propagation":
                algo_type = AlgorithmType.BELIEF_PROPAGATION

            inference_result = engine.infer(
                evidence=evidence,
                query_nodes=self.root_cause_nodes,
                algorithm=algo_type
            )

            # 排名根因
            ranker = RootCauseRanker(dag=self.dag)
            root_causes = ranker.rank(inference_result)

            # 获取TOP3根因
            top3 = []
            for rc in root_causes[:3]:
                top3.append((rc.node_id, rc.most_likely_state, rc.probability))

            return DepartmentResult(
                department=department,
                inference_result=inference_result,
                root_causes=root_causes,
                evidence=evidence,
                top3_root_causes=top3
            )

        except Exception as e:
            raise BatchInferenceError(f"科室 {department} 推断失败: {e}")

    def run_batch(
        self,
        data,
        evidence_map: Optional[Dict[str, Dict[str, str]]] = None
    ) -> Dict[str, DepartmentResult]:
        """
        对整个数据集运行批量推断

        Args:
            data: 包含多科室数据的DataFrame
            evidence_map: 科室→证据字典映射 {科室名: {节点: 状态}}

        Returns:
            {科室名: DepartmentResult}
        """
        if self.department_column not in data.columns:
            raise BatchInferenceConfigError(
                f"数据中未找到科室列: {self.department_column}"
            )

        departments = data[self.department_column].unique()
        print(f"[批量推断] 检测到 {len(departments)} 个科室")

        results = {}
        evidence_map = evidence_map or {}

        for dept in departments:
            dept_data = data[data[self.department_column] == dept]
            evidence = evidence_map.get(dept)

            print(f"[批量推断] 处理科室: {dept} ({len(dept_data)} 条记录)")
            result = self._run_single_department_inference(dept, dept_data, evidence)
            results[dept] = result

            # 显示TOP3
            top3_str = ", ".join([
                f"{n}({s}:{p*100:.1f}%)" for n, s, p in result.top3_root_causes
            ])
            print(f"  TOP3: {top3_str}")

        self.department_results = results
        return results

    def generate_csv_summary(
        self,
        output_dir: str = "output",
        filename: str = "batch_root_causes_summary.csv"
    ) -> str:
        """
        生成科室根因排名总表CSV

        Args:
            output_dir: 输出目录
            filename: 输出文件名

        Returns:
            CSV文件路径
        """
        if not self.department_results:
            raise BatchInferenceError("无推断结果，请先运行 run_batch()")

        output_path = Path(output_dir) / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            'department',
            'rank',
            'node_id',
            'description',
            'most_likely_state',
            'state_label',
            'probability',
            'probability_pct',
            'is_anomaly',
            'all_states_json',
            'causal_path_json',
            'explanation'
        ]

        ranker = RootCauseRanker(dag=self.dag)

        with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()

            for dept, result in sorted(self.department_results.items()):
                for i, rc in enumerate(result.root_causes, 1):
                    explanation = ranker.generate_explanation(
                        rc, result.evidence, include_path=True
                    )
                    row = {
                        'department': dept,
                        'rank': i,
                        'node_id': rc.node_id,
                        'description': rc.description or rc.node_id,
                        'most_likely_state': rc.most_likely_state,
                        'state_label': ranker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state),
                        'probability': round(rc.probability, 6),
                        'probability_pct': f"{rc.probability * 100:.2f}%",
                        'is_anomaly': rc.most_likely_state not in ranker.NORMAL_STATES,
                        'all_states_json': json.dumps(
                            {s: round(p, 6) for s, p in rc.all_states.items()},
                            ensure_ascii=False
                        ),
                        'causal_path_json': json.dumps(rc.causal_path, ensure_ascii=False),
                        'explanation': explanation.replace('\n', ' | ').replace('\r', '')
                    }
                    writer.writerow(row)

        print(f"[批量推断] CSV总表已生成: {output_path}")
        return str(output_path)

    def generate_department_csv(
        self,
        department: str,
        output_dir: str = "output"
    ) -> str:
        """
        生成单个科室的详细CSV报告

        Args:
            department: 科室名称
            output_dir: 输出目录

        Returns:
            CSV文件路径
        """
        if department not in self.department_results:
            raise BatchInferenceError(f"未找到科室: {department}")

        result = self.department_results[department]
        ranker = RootCauseRanker(dag=self.dag)

        output_path = Path(output_dir) / f"dept_{department}_root_causes.csv"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        fieldnames = [
            'rank',
            'node_id',
            'description',
            'most_likely_state',
            'state_label',
            'probability',
            'probability_pct',
            'is_anomaly',
            'all_states_json',
            'causal_path_json',
            'explanation'
        ]

        with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, quoting=csv.QUOTE_ALL)
            writer.writeheader()

            for i, rc in enumerate(result.root_causes, 1):
                explanation = ranker.generate_explanation(
                    rc, result.evidence, include_path=True
                )
                row = {
                    'rank': i,
                    'node_id': rc.node_id,
                    'description': rc.description or rc.node_id,
                    'most_likely_state': rc.most_likely_state,
                    'state_label': ranker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state),
                    'probability': round(rc.probability, 6),
                    'probability_pct': f"{rc.probability * 100:.2f}%",
                    'is_anomaly': rc.most_likely_state not in ranker.NORMAL_STATES,
                    'all_states_json': json.dumps(
                        {s: round(p, 6) for s, p in rc.all_states.items()},
                        ensure_ascii=False
                    ),
                    'causal_path_json': json.dumps(rc.causal_path, ensure_ascii=False),
                    'explanation': explanation.replace('\n', ' | ').replace('\r', '')
                }
                writer.writerow(row)

        print(f"[批量推断] 科室CSV已生成: {output_path}")
        return str(output_path)

    def generate_html_dashboard(
        self,
        output_dir: str = "output",
        filename: str = "batch_dashboard.html"
    ) -> str:
        """
        生成总览HTML大屏页面（所有科室TOP3根因一览）

        Args:
            output_dir: 输出目录
            filename: 输出文件名

        Returns:
            HTML文件路径
        """
        if not self.department_results:
            raise BatchInferenceError("无推断结果，请先运行 run_batch()")

        output_path = Path(output_dir) / filename
        output_path.parent.mkdir(parents=True, exist_ok=True)

        ranker = RootCauseRanker(dag=self.dag)

        # 构建科室卡片HTML
        dept_cards = []
        for dept, result in sorted(self.department_results.items()):
            # 异常证据标签
            evidence_badges = ""
            for node, state in result.evidence.items():
                state_label = ranker.STATE_LABELS.get(state, state)
                badge_class = "badge-danger" if state in ['HIGH', 'LOW'] else "badge-warning"
                node_desc = result.root_causes[0].description if result.root_causes else node
                evidence_badges += f'<span class="badge {badge_class}">{node_desc}: {state_label}</span> '

            # TOP3根因行
            top3_rows = ""
            for i, (node_id, state, prob) in enumerate(result.top3_root_causes, 1):
                # 找到对应的RootCauseItem获取描述
                rc_item = next((rc for rc in result.root_causes if rc.node_id == node_id), None)
                desc = rc_item.description or node_id if rc_item else node_id
                state_label = ranker.STATE_LABELS.get(state, state)
                is_anomaly = state not in ranker.NORMAL_STATES
                row_class = "table-danger" if is_anomaly else ""
                bar_width = int(prob * 100)
                bar_color = "#dc3545" if is_anomaly else "#28a745"

                top3_rows += f'''
                <tr class="{row_class}">
                    <td><strong>{i}</strong></td>
                    <td>{desc}</td>
                    <td><span class="badge {"badge-danger" if is_anomaly else "badge-success"}">{state_label}</span></td>
                    <td>
                        <div class="prob-bar">
                            <div class="prob-fill" style="width: {bar_width}%; background: {bar_color}"></div>
                        </div>
                        <span class="prob-text">{prob*100:.1f}%</span>
                    </td>
                </tr>'''

            # 计算异常根因数量
            abnormal_count = sum(
                1 for rc in result.root_causes[:5]
                if rc.most_likely_state not in ranker.NORMAL_STATES
            )

            card = f'''
            <div class="dept-card">
                <div class="dept-header">
                    <h3>{dept}</h3>
                    <span class="abnormal-count">{abnormal_count} 个异常根因</span>
                </div>
                <div class="evidence-row">
                    <small class="text-muted">异常指标:</small> {evidence_badges}
                </div>
                <table class="top3-table">
                    <thead>
                        <tr>
                            <th>#</th>
                            <th>根因</th>
                            <th>状态</th>
                            <th>后验概率</th>
                        </tr>
                    </thead>
                    <tbody>
                        {top3_rows}
                    </tbody>
                </table>
            </div>'''
            dept_cards.append(card)

        dept_cards_html = '\n'.join(dept_cards)

        # 统计摘要
        total_depts = len(self.department_results)
        total_anomalies = sum(
            1 for r in self.department_results.values()
            for rc in r.root_causes[:5]
            if rc.most_likely_state not in ranker.NORMAL_STATES
        )

        # 高频根因统计
        root_cause_freq: Dict[str, int] = {}
        for result in self.department_results.values():
            if result.top3_root_causes:
                top_node = result.top3_root_causes[0][0]
                root_cause_freq[top_node] = root_cause_freq.get(top_node, 0) + 1

        top_root_causes = sorted(root_cause_freq.items(), key=lambda x: x[1], reverse=True)[:5]
        top_causes_html = '\n'.join([
            f'<li class="list-group-item">{desc}: <strong>{count}</strong> 个科室</li>'
            for desc, count in top_root_causes
        ]) or '<li class="list-group-item text-muted">无数据</li>'

        html_content = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>质控异常批量分析大屏</title>
    <style>
        * {{
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f0f2f5;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        .page-header {{
            text-align: center;
            margin-bottom: 30px;
            padding: 20px;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border-radius: 12px;
        }}
        .page-header h1 {{
            margin: 0 0 10px 0;
            font-size: 28px;
        }}
        .page-header .subtitle {{
            opacity: 0.9;
            font-size: 14px;
        }}
        .stats-row {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 15px;
            margin-bottom: 30px;
        }}
        .stat-card {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            text-align: center;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .stat-value {{
            font-size: 36px;
            font-weight: bold;
            color: #333;
        }}
        .stat-label {{
            color: #666;
            font-size: 14px;
            margin-top: 5px;
        }}
        .summary-row {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 20px;
            margin-bottom: 30px;
        }}
        .summary-panel {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .summary-panel h4 {{
            margin: 0 0 15px 0;
            color: #333;
            border-bottom: 2px solid #eee;
            padding-bottom: 10px;
        }}
        .grid-row {{
            display: grid;
            grid-template-columns: repeat(auto-fill, minmax(350px, 1fr));
            gap: 20px;
        }}
        .dept-card {{
            background: white;
            border-radius: 8px;
            padding: 20px;
            box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        }}
        .dept-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #eee;
        }}
        .dept-header h3 {{
            margin: 0;
            color: #333;
            font-size: 18px;
        }}
        .abnormal-count {{
            background: #dc3545;
            color: white;
            padding: 4px 10px;
            border-radius: 12px;
            font-size: 12px;
            font-weight: bold;
        }}
        .evidence-row {{
            margin-bottom: 15px;
            min-height: 30px;
        }}
        .badge {{
            display: inline-block;
            padding: 3px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: bold;
            margin: 2px;
        }}
        .badge-danger {{
            background-color: #dc3545;
            color: white;
        }}
        .badge-warning {{
            background-color: #ffc107;
            color: #333;
        }}
        .badge-success {{
            background-color: #28a745;
            color: white;
        }}
        .top3-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 13px;
        }}
        .top3-table th {{
            background: #f8f9fa;
            text-align: left;
            padding: 8px;
            font-weight: 600;
            border-bottom: 1px solid #dee2e6;
        }}
        .top3-table td {{
            padding: 8px;
            border-bottom: 1px solid #eee;
        }}
        .table-danger td {{
            background-color: #fff5f5;
        }}
        .prob-bar {{
            height: 8px;
            background: #e9ecef;
            border-radius: 4px;
            overflow: hidden;
            display: inline-block;
            width: 60%;
            vertical-align: middle;
        }}
        .prob-fill {{
            height: 100%;
            border-radius: 4px;
        }}
        .prob-text {{
            font-weight: bold;
            margin-left: 5px;
            font-size: 12px;
        }}
        .text-muted {{
            color: #666;
        }}
        .list-group {{
            padding: 0;
            margin: 0;
            list-style: none;
        }}
        .list-group-item {{
            padding: 10px 0;
            border-bottom: 1px solid #eee;
        }}
        .list-group-item:last-child {{
            border-bottom: none;
        }}
        .footer {{
            text-align: center;
            color: #666;
            font-size: 12px;
            margin-top: 30px;
            padding-top: 20px;
            border-top: 1px solid #eee;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="page-header">
            <h1>🏥 质控异常批量分析大屏</h1>
            <div class="subtitle">多科室根因追溯批量分析报告 | {datetime.now().strftime('%Y-%m-%d %H:%M')}</div>
        </div>

        <div class="stats-row">
            <div class="stat-card">
                <div class="stat-value">{total_depts}</div>
                <div class="stat-label">分析科室数</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="color: #dc3545;">{total_anomalies}</div>
                <div class="stat-label">异常根因总数</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{len(top_root_causes)}</div>
                <div class="stat-label">TOP1高频根因</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{datetime.now().strftime('%Y-%m-%d')}</div>
                <div class="stat-label">生成日期</div>
            </div>
        </div>

        <div class="summary-row">
            <div class="summary-panel">
                <h4>📊 TOP1根因分布（各科室）</h4>
                <ul class="list-group">
                    {top_causes_html}
                </ul>
            </div>
            <div class="summary-panel">
                <h4>📋 分析说明</h4>
                <p class="text-muted">
                    本报告对 <strong>{total_depts}</strong> 个科室的质控指标数据进行批量贝叶斯推断分析。
                    每个科室独立运行因果追溯，识别异常根因及其后验概率。
                </p>
                <p class="text-muted">
                    <strong>表格说明：</strong><br>
                    - 异常指标：各科室检测到的质控异常表现<br>
                    - TOP3根因：根据贝叶斯推断得出的最可能根因<br>
                    - 后验概率：该根因导致当前异常的可能性<br>
                    - 红色行：状态为HIGH/LOW的异常根因
                </p>
            </div>
        </div>

        <h3 style="color: #333; margin-bottom: 20px;">🏢 各科室根因详情</h3>
        <div class="grid-row">
            {dept_cards_html}
        </div>

        <div class="footer">
            <p>质控异常贝叶斯根因追溯引擎 | QC Bayesian Root Cause Engine</p>
            <p>Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>
</body>
</html>'''

        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"[批量推断] HTML大屏已生成: {output_path}")
        return str(output_path)

    def generate_all_reports(
        self,
        output_dir: str = "output"
    ) -> Dict[str, str]:
        """
        生成所有批量报告

        Args:
            output_dir: 输出目录

        Returns:
            报告文件路径字典
        """
        reports = {}

        # CSV总表
        csv_path = self.generate_csv_summary(output_dir)
        reports['csv_summary'] = csv_path

        # 各科室CSV
        for dept in self.department_results:
            dept_csv_path = self.generate_department_csv(dept, output_dir)
            reports[f'dept_{dept}'] = dept_csv_path

        # HTML大屏
        html_path = self.generate_html_dashboard(output_dir)
        reports['html_dashboard'] = html_path

        return reports


def run_batch_inference(
    data_path: str,
    dag_config_path: str,
    department_column: str = 'department',
    evidence_map: Optional[Dict[str, Dict[str, str]]] = None,
    output_dir: str = "output_batch",
    algorithm: str = "variable_elimination"
) -> Dict[str, DepartmentResult]:
    """
    便捷函数：运行批量推断

    Args:
        data_path: 数据文件路径
        dag_config_path: DAG配置文件路径
        department_column: 科室列名
        evidence_map: 科室→证据字典
        output_dir: 输出目录
        algorithm: 推断算法

    Returns:
        {科室名: DepartmentResult}
    """
    # 加载数据
    print(f"[批量推断] 加载数据: {data_path}")
    data = load_data(data_path)

    # 加载DAG
    print(f"[批量推断] 加载DAG: {dag_config_path}")
    dag = QCIndicatorDAG.from_yaml(dag_config_path)

    # 构建CPD
    print("[批量推断] 构建CPD...")
    builder = CPDBuilder(dag)
    cpds = builder.build_all_cpds(data, method='discrete')

    # 创建批量推断引擎
    engine = BatchInferenceEngine(
        dag=dag,
        cpds=cpds,
        department_column=department_column,
        algorithm=algorithm
    )

    # 运行批量推断
    results = engine.run_batch(data, evidence_map)

    # 生成报告
    engine.generate_all_reports(output_dir)

    return results


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description='质控异常批量推断工具',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument('--data', '-d', type=str, required=True,
                        help='质控指标数据文件路径 (CSV/Excel/JSON)')
    parser.add_argument('--dag-config', '-c', type=str, required=True,
                        help='DAG YAML配置文件路径')
    parser.add_argument('--department-column', type=str, default='department',
                        help='科室列名 (默认: department)')
    parser.add_argument('--output-dir', '-o', type=str, default='output_batch',
                        help='输出目录 (默认: output_batch)')
    parser.add_argument('--algorithm', type=str,
                        choices=['variable_elimination', 'belief_propagation'],
                        default='variable_elimination',
                        help='推断算法 (默认: variable_elimination)')

    args = parser.parse_args()

    results = run_batch_inference(
        data_path=args.data,
        dag_config_path=args.dag_config,
        department_column=args.department_column,
        output_dir=args.output_dir,
        algorithm=args.algorithm
    )

    print(f"\n[完成] 共分析 {len(results)} 个科室")