#!/usr/bin/env python3
"""
报告生成器模块
生成根因排名CSV明细表和HTML汇总报告
"""

import csv
import json
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime

from src.root_cause_ranker import RootCauseRanker, RootCauseItem, InferenceResult


class ReportGenerationError(Exception):
    """报告生成异常"""
    pass


class ReportGenerator:
    """
    报告生成器

    生成结构化报告:
    - CSV明细表（根因排名、概率、解释）
    - HTML汇总报告（带可视化）
    """

    def __init__(
        self,
        output_dir: str = "output",
        include_confidence_intervals: bool = False
    ):
        """
        初始化报告生成器

        Args:
            output_dir: 输出目录
            include_confidence_intervals: 是否包含置信区间
        """
        self.output_dir = Path(output_dir)
        self.include_confidence_intervals = include_confidence_intervals
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_csv_report(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str],
        filename: str = "root_causes.csv"
    ) -> str:
        """
        生成CSV格式根因排名明细表

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据
            filename: 输出文件名

        Returns:
            CSV文件路径
        """
        output_path = self.output_dir / filename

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

        try:
            with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
                writer = csv.DictWriter(
                    f, fieldnames=fieldnames,
                    quoting=csv.QUOTE_ALL,
                    escapechar='\\'
                )
                writer.writeheader()

                for i, rc in enumerate(root_causes, 1):
                    explanation = RootCauseRanker().generate_explanation(
                        rc, observed_evidence, include_path=True
                    )
                    row = {
                        'rank': i,
                        'node_id': rc.node_id,
                        'description': rc.description or rc.node_id,
                        'most_likely_state': rc.most_likely_state,
                        'state_label': RootCauseRanker.STATE_LABELS.get(
                            rc.most_likely_state, rc.most_likely_state
                        ),
                        'probability': round(rc.probability, 6),
                        'probability_pct': f"{rc.probability * 100:.2f}%",
                        'is_anomaly': rc.most_likely_state not in RootCauseRanker.NORMAL_STATES,
                        'all_states_json': json.dumps(
                            {s: round(p, 6) for s, p in rc.all_states.items()},
                            ensure_ascii=False
                        ),
                        'causal_path_json': json.dumps(rc.causal_path, ensure_ascii=False),
                        'explanation': explanation.replace('\n', ' | ').replace('\r', '')
                    }
                    writer.writerow(row)

            print(f"[报告生成器] CSV报告已生成: {output_path}")
            return str(output_path)

        except Exception as e:
            raise ReportGenerationError(f"生成CSV报告失败: {e}")

    def generate_summary_csv(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str],
        filename: str = "summary.csv"
    ) -> str:
        """
        生成汇总CSV报告

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据
            filename: 输出文件名

        Returns:
            CSV文件路径
        """
        output_path = self.output_dir / filename

        # 汇总统计
        abnormal_count = sum(
            1 for rc in root_causes[:5]
            if rc.most_likely_state not in RootCauseRanker.NORMAL_STATES
        )

        top3 = root_causes[:3] if len(root_causes) >= 3 else root_causes

        with open(output_path, 'w', newline='', encoding='utf-8-sig') as f:
            writer = csv.writer(f)

            # 报告头
            writer.writerow(['质控异常贝叶斯根因分析 - 汇总报告'])
            writer.writerow(['生成时间', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
            writer.writerow([])

            # 观测证据
            writer.writerow(['【观测异常】'])
            for node, state in observed_evidence.items():
                writer.writerow([f"  {node}", state])
            writer.writerow([])

            # 根因统计
            writer.writerow(['【统计信息】'])
            writer.writerow(['总候选根因数', len(root_causes)])
            writer.writerow(['异常根因数（TOP5）', abnormal_count])
            writer.writerow([])

            # TOP3根因
            writer.writerow(['【TOP3根因】'])
            writer.writerow(['排名', '节点', '描述', '最可能状态', '后验概率'])
            for i, rc in enumerate(top3, 1):
                writer.writerow([
                    i,
                    rc.node_id,
                    rc.description or rc.node_id,
                    RootCauseRanker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state),
                    f"{rc.probability * 100:.2f}%"
                ])

        print(f"[报告生成器] 汇总CSV已生成: {output_path}")
        return str(output_path)

    def generate_html_report(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str],
        inference_result: Optional[InferenceResult] = None,
        filename: str = "report.html",
        causal_graph_svg: Optional[str] = None,
        historical_data: Optional[List[Dict[str, Any]]] = None
    ) -> str:
        """
        生成HTML格式汇总报告（增强版仪表盘）

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据
            inference_result: 推断结果（可选，用于附加信息）
            filename: 输出文件名
            causal_graph_svg: 因果图SVG字符串（可选）
            historical_data: 历史数据列表（可选），用于生成迷你趋势图
                格式: [{'date': '2026-01', 'node_id': 'xxx', 'value': 0.85}, ...]

        Returns:
            HTML文件路径
        """
        output_path = self.output_dir / filename

        # 统计信息
        total_candidates = len(root_causes)
        abnormal_count = sum(
            1 for rc in root_causes[:5]
            if rc.most_likely_state not in RootCauseRanker.NORMAL_STATES
        )

        # TOP3根因
        top3_causes = root_causes[:3] if len(root_causes) >= 3 else root_causes
        top_cause_name = top3_causes[0].description or top3_causes[0].node_id if top3_causes else 'N/A'
        top_cause_prob = top3_causes[0].probability * 100 if top3_causes else 0

        # 证据字符串
        evidence_rows = ''
        for node, state in observed_evidence.items():
            state_label = RootCauseRanker.STATE_LABELS.get(state, state)
            evidence_rows += f'<tr><td>{node}</td><td><span class="badge badge-danger">{state_label}</span></td></tr>'

        # 生成根因JSON数据（供JavaScript使用）
        root_causes_json = []
        for i, rc in enumerate(root_causes, 1):
            all_states_json = json.dumps({s: round(p, 4) for s, p in rc.all_states.items()}, ensure_ascii=False)
            causal_path_str = json.dumps(rc.causal_path, ensure_ascii=False)
            is_anomaly = rc.most_likely_state not in RootCauseRanker.NORMAL_STATES
            state_label = RootCauseRanker.STATE_LABELS.get(rc.most_likely_state, rc.most_likely_state)

            # 迷你趋势图SVG数据
            sparkline_svg = ""
            if historical_data:
                node_history = [h for h in historical_data if h.get('node_id') == rc.node_id]
                if node_history:
                    sparkline_svg = self._generate_sparkline(node_history)

            root_causes_json.append({
                'rank': i,
                'node_id': rc.node_id,
                'description': rc.description or rc.node_id,
                'state': rc.most_likely_state,
                'state_label': state_label,
                'probability': rc.probability,
                'probability_pct': rc.probability * 100,
                'is_anomaly': is_anomaly,
                'all_states': all_states_json,
                'causal_path': causal_path_str,
                'sparkline': sparkline_svg
            })

        root_causes_json_str = json.dumps(root_causes_json, ensure_ascii=False)

        # 因果图SVG（如果有）
        causal_graph_section = ""
        if causal_graph_svg:
            causal_graph_section = f'''
        <div class="card">
            <h2>🔗 因果追溯图</h2>
            <div class="dag-container">
                {causal_graph_svg}
            </div>
        </div>
        '''

        html_content = f'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>质控异常根因分析仪表盘</title>
    <!-- Bootstrap 5 CSS -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/css/bootstrap.min.css" rel="stylesheet">
    <!-- Chart.js -->
    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.1/dist/chart.umd.min.js"></script>
    <!-- Bootstrap Icons -->
    <link href="https://cdn.jsdelivr.net/npm/bootstrap-icons@1.11.1/font/bootstrap-icons.css" rel="stylesheet">
    <style>
        :root {{
            --primary-gradient: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            --success-gradient: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
            --danger-gradient: linear-gradient(135deg, #ff416c 0%, #ff4b2b 100%);
            --card-shadow: 0 4px 15px rgba(0,0,0,0.08);
            --hover-shadow: 0 8px 25px rgba(0,0,0,0.12);
        }}
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            margin: 0;
            padding: 0;
            background-color: #f0f2f5;
            color: #2c3e50;
        }}
        .dashboard {{
            max-width: 1400px;
            margin: 0 auto;
            padding: 20px;
        }}
        .header {{
            background: var(--primary-gradient);
            color: white;
            padding: 30px;
            border-radius: 16px;
            margin-bottom: 24px;
            box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
        }}
        .header h1 {{
            font-size: 28px;
            margin-bottom: 8px;
            font-weight: 600;
        }}
        .header p {{
            font-size: 14px;
            opacity: 0.9;
            margin-bottom: 0;
        }}
        .stat-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }}
        .stat-card {{
            background: white;
            border-radius: 12px;
            padding: 20px;
            text-align: center;
            box-shadow: var(--card-shadow);
            transition: all 0.3s ease;
            border: none;
            position: relative;
            overflow: hidden;
        }}
        .stat-card::before {{
            content: '';
            position: absolute;
            top: 0;
            left: 0;
            right: 0;
            height: 4px;
            background: var(--primary-gradient);
        }}
        .stat-card:hover {{
            transform: translateY(-4px);
            box-shadow: var(--hover-shadow);
        }}
        .stat-card.danger::before {{
            background: var(--danger-gradient);
        }}
        .stat-card.success::before {{
            background: var(--success-gradient);
        }}
        .stat-icon {{
            font-size: 32px;
            margin-bottom: 12px;
            opacity: 0.8;
        }}
        .stat-value {{
            font-size: 36px;
            font-weight: bold;
            color: #2c3e50;
            line-height: 1.2;
        }}
        .stat-value.danger {{
            color: #e74c3c;
        }}
        .stat-value.warning {{
            color: #f39c12;
        }}
        .stat-value.success {{
            color: #27ae60;
        }}
        .stat-label {{
            color: #7f8c8d;
            font-size: 14px;
            margin-top: 8px;
        }}
        .card {{
            background: white;
            border-radius: 16px;
            padding: 24px;
            margin-bottom: 24px;
            box-shadow: var(--card-shadow);
            border: none;
        }}
        .card-header {{
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin-bottom: 20px;
            padding-bottom: 15px;
            border-bottom: 2px solid #f0f2f5;
        }}
        .card h2 {{
            font-size: 18px;
            color: #2c3e50;
            margin: 0;
            font-weight: 600;
        }}
        .card h2 .icon {{
            margin-right: 8px;
            color: #667eea;
        }}
        .dag-container {{
            text-align: center;
            overflow-x: auto;
            padding: 15px 0;
        }}
        .dag-container svg {{
            max-width: 100%;
            height: auto;
        }}
        .search-box {{
            display: flex;
            gap: 12px;
            margin-bottom: 20px;
        }}
        .search-box input {{
            flex: 1;
            padding: 12px 16px;
            border: 2px solid #e9ecef;
            border-radius: 10px;
            font-size: 14px;
            transition: all 0.2s;
        }}
        .search-box input:focus {{
            outline: none;
            border-color: #667eea;
            box-shadow: 0 0 0 3px rgba(102, 126, 234, 0.1);
        }}
        .search-box select {{
            padding: 12px 16px;
            border: 2px solid #e9ecef;
            border-radius: 10px;
            font-size: 14px;
            background: white;
            cursor: pointer;
            min-width: 140px;
        }}
        .table {{
            margin-bottom: 0;
        }}
        .table thead th {{
            background-color: #f8f9fa;
            text-align: left;
            padding: 14px 16px;
            font-weight: 600;
            color: #495057;
            border-bottom: 2px solid #dee2e6;
            cursor: pointer;
            user-select: none;
            white-space: nowrap;
            font-size: 14px;
        }}
        .table thead th:hover {{
            background-color: #e9ecef;
        }}
        .table tbody td {{
            padding: 14px 16px;
            border-bottom: 1px solid #f0f2f5;
            vertical-align: middle;
            font-size: 14px;
        }}
        .table tbody tr:hover {{
            background-color: #f8f9fa;
        }}
        .table tbody tr.anomaly {{
            background-color: #fff5f5;
        }}
        .table tbody tr.anomaly:hover {{
            background-color: #ffe8e8;
        }}
        .badge {{
            display: inline-block;
            padding: 5px 10px;
            border-radius: 6px;
            font-size: 12px;
            font-weight: 600;
            text-transform: uppercase;
        }}
        .badge-danger {{
            background-color: #ffebe8;
            color: #e74c3c;
        }}
        .badge-warning {{
            background-color: #fff4e5;
            color: #f39c12;
        }}
        .badge-success {{
            background-color: #e8f8f0;
            color: #27ae60;
        }}
        .badge-info {{
            background-color: #e8f4ff;
            color: #3498db;
        }}
        .prob-bar {{
            display: flex;
            align-items: center;
            gap: 12px;
            min-width: 150px;
        }}
        .prob-bar-track {{
            flex: 1;
            height: 10px;
            background: #f0f2f5;
            border-radius: 5px;
            overflow: hidden;
        }}
        .prob-bar-fill {{
            height: 100%;
            background: var(--primary-gradient);
            border-radius: 5px;
            transition: width 0.4s ease;
        }}
        .prob-bar-value {{
            font-weight: bold;
            color: #2c3e50;
            min-width: 55px;
            text-align: right;
            font-size: 14px;
        }}
        .sparkline {{
            display: inline-block;
            vertical-align: middle;
        }}
        .all-states {{
            font-size: 12px;
            color: #7f8c8d;
            max-width: 180px;
        }}
        .causal-path {{
            font-size: 12px;
            color: #95a5a6;
            max-width: 200px;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }}
        .causal-path:hover {{
            white-space: normal;
            word-break: break-all;
        }}
        .footer {{
            text-align: center;
            color: #95a5a6;
            font-size: 13px;
            padding: 24px 0;
            border-top: 1px solid #e9ecef;
            margin-top: 24px;
        }}
        .top-cause-highlight {{
            background: var(--primary-gradient);
            color: white;
            border-radius: 16px;
            padding: 28px;
            margin-bottom: 24px;
            text-align: center;
            box-shadow: 0 4px 20px rgba(102, 126, 234, 0.4);
        }}
        .top-cause-highlight h3 {{
            font-size: 16px;
            margin-bottom: 12px;
            opacity: 0.9;
            font-weight: 500;
        }}
        .top-cause-highlight .name {{
            font-size: 26px;
            font-weight: bold;
            margin-bottom: 10px;
        }}
        .top-cause-highlight .prob {{
            font-size: 52px;
            font-weight: bold;
            line-height: 1;
        }}
        .top-cause-highlight .sub {{
            font-size: 14px;
            opacity: 0.8;
            margin-top: 8px;
        }}
        .pagination {{
            display: flex;
            justify-content: center;
            align-items: center;
            gap: 6px;
            margin-top: 20px;
        }}
        .pagination button {{
            padding: 8px 14px;
            border: 1px solid #dee2e6;
            background: white;
            border-radius: 8px;
            cursor: pointer;
            transition: all 0.2s;
            font-size: 14px;
        }}
        .pagination button:hover:not(:disabled) {{
            background: #667eea;
            color: white;
            border-color: #667eea;
        }}
        .pagination button.active {{
            background: #667eea;
            color: white;
            border-color: #667eea;
        }}
        .pagination button:disabled {{
            opacity: 0.4;
            cursor: not-allowed;
        }}
        .rows-info {{
            text-align: center;
            color: #95a5a6;
            font-size: 13px;
            margin-top: 16px;
        }}
        /* Chart container */
        .chart-container {{
            position: relative;
            height: 300px;
            margin-top: 15px;
        }}
        /* Detail modal */
        .modal-header {{
            background: var(--primary-gradient);
            color: white;
        }}
        .btn-primary {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            border: none;
        }}
        .btn-primary:hover {{
            background: linear-gradient(135deg, #5a6fd6 0%, #6a4190 100%);
        }}
        /* Responsive */
        @media (max-width: 768px) {{
            .stat-grid {{
                grid-template-columns: repeat(2, 1fr);
            }}
            .search-box {{
                flex-direction: column;
            }}
            .card-header {{
                flex-direction: column;
                gap: 12px;
                align-items: flex-start;
            }}
            .top-cause-highlight .prob {{
                font-size: 40px;
            }}
        }}
    </style>
</head>
<body>
    <!-- Bootstrap JS -->
    <script src="https://cdn.jsdelivr.net/npm/bootstrap@5.3.2/dist/js/bootstrap.bundle.min.js"></script>
    <div class="dashboard">
        <div class="header">
            <h1><i class="bi bi-hospital"></i> 质控异常贝叶斯根因分析仪表盘</h1>
            <p>QC Bayesian Root Cause Analysis Dashboard | 生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>

        <div class="row stat-grid">
            <div class="col-md-3 col-6 mb-3">
                <div class="stat-card">
                    <div class="stat-icon"><i class="bi bi-list-ul"></i></div>
                    <div class="stat-value">{total_candidates}</div>
                    <div class="stat-label">候选根因数</div>
                </div>
            </div>
            <div class="col-md-3 col-6 mb-3">
                <div class="stat-card danger">
                    <div class="stat-icon"><i class="bi bi-exclamation-triangle"></i></div>
                    <div class="stat-value danger">{abnormal_count}</div>
                    <div class="stat-label">异常根因（TOP5）</div>
                </div>
            </div>
            <div class="col-md-3 col-6 mb-3">
                <div class="stat-card success">
                    <div class="stat-icon"><i class="bi bi-check-circle"></i></div>
                    <div class="stat-value success">{total_candidates - abnormal_count}</div>
                    <div class="stat-label">正常根因</div>
                </div>
            </div>
            <div class="col-md-3 col-6 mb-3">
                <div class="stat-card">
                    <div class="stat-icon"><i class="bi bi-calendar3"></i></div>
                    <div class="stat-value" style="font-size: 24px;">{datetime.now().strftime('%Y-%m-%d')}</div>
                    <div class="stat-label">生成日期</div>
                </div>
            </div>
        </div>

        <div class="top-cause-highlight">
            <h3><i class="bi bi-trophy-fill"></i> 最可能根因</h3>
            <div class="name">{top_cause_name}</div>
            <div class="prob">{top_cause_prob:.1f}%</div>
            <div class="sub">后验概率</div>
        </div>

        <div class="card">
            <div class="card-header">
                <h2><span class="icon"><i class="bi bi-clipboard-data"></i></span>观测异常</h2>
            </div>
            <table class="table table-sm table-hover">
                <thead>
                    <tr>
                        <th>指标节点</th>
                        <th>观测状态</th>
                    </tr>
                </thead>
                <tbody>
                    {evidence_rows}
                </tbody>
            </table>
        </div>
{causal_graph_section}
        <div class="card">
            <div class="card-header">
                <h2><span class="icon"><i class="bi bi-search"></i></span>根因排名</h2>
                <div class="d-flex gap-2">
                    <button class="btn btn-sm btn-outline-primary" onclick="exportCSV()">
                        <i class="bi bi-download"></i> 导出CSV
                    </button>
                </div>
            </div>
            <div class="search-box">
                <input type="text" id="searchInput" class="form-control" placeholder="搜索根因节点..." onkeyup="filterTable()">
                <select id="sortSelect" class="form-select" onchange="sortTable()" style="max-width: 160px;">
                    <option value="rank-asc">排名 ↑</option>
                    <option value="rank-desc">排名 ↓</option>
                    <option value="prob-desc">概率 高→低</option>
                    <option value="prob-asc">概率 低→高</option>
                    <option value="name-asc">名称 A→Z</option>
                    <option value="name-desc">名称 Z→A</option>
                    <option value="anomaly-first">异常优先</option>
                </select>
            </div>
            <div class="table-responsive">
                <table id="rootCauseTable" class="table table-hover">
                    <thead>
                        <tr>
                            <th onclick="sortBy('rank')" data-sort="rank" style="cursor:pointer;">排名 <i class="bi bi-chevron-expand"></i></th>
                            <th onclick="sortBy('name')" data-sort="name" style="cursor:pointer;">根因节点 <i class="bi bi-chevron-expand"></i></th>
                            <th onclick="sortBy('state')" data-sort="state" style="cursor:pointer;">最可能状态 <i class="bi bi-chevron-expand"></i></th>
                            <th onclick="sortBy('prob')" data-sort="prob" style="cursor:pointer;">后验概率 <i class="bi bi-chevron-expand"></i></th>
                            <th>趋势</th>
                            <th>各状态概率</th>
                            <th>因果路径</th>
                        </tr>
                    </thead>
                    <tbody id="rootCauseTableBody">
                    </tbody>
                </table>
            </div>
            <div class="rows-info" id="rowsInfo"></div>
            <div class="pagination" id="pagination"></div>
        </div>

        <!-- Chart Card -->
        <div class="card">
            <div class="card-header">
                <h2><span class="icon"><i class="bi bi-bar-chart-fill"></i></span>根因概率分布</h2>
            </div>
            <div class="chart-container">
                <canvas id="probChart"></canvas>
            </div>
        </div>

        <div class="card">
            <h2><span class="icon"><i class="bi bi-lightbulb"></i></span>分析结论</h2>
            <p class="mb-1">根据贝叶斯推断结果，共发现 <strong>{total_candidates}</strong> 个候选根因，
               其中 <strong class="text-danger">{abnormal_count}</strong> 个呈现异常状态。</p>
            <p class="mb-0">最可能的根因是 <strong>{top_cause_name}</strong>，
               后验概率为 <strong>{top_cause_prob:.1f}%</strong>。</p>
        </div>

        <div class="footer">
            <p><i class="bi bi-gear"></i> 质控异常贝叶斯根因追溯引擎 | QC Bayesian Root Cause Engine</p>
            <p class="mb-0">Generated at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        </div>
    </div>

    <!-- Detail Modal -->
    <div class="modal fade" id="detailModal" tabindex="-1">
        <div class="modal-dialog modal-lg">
            <div class="modal-content">
                <div class="modal-header">
                    <h5 class="modal-title"><i class="bi bi-info-circle"></i> 根因详情</h5>
                    <button type="button" class="btn-close btn-close-white" data-bs-dismiss="modal"></button>
                </div>
                <div class="modal-body" id="modalBody">
                </div>
                <div class="modal-footer">
                    <button type="button" class="btn btn-light" data-bs-dismiss="modal">关闭</button>
                </div>
            </div>
        </div>
    </div>

    <script>
    const rootCausesData = {root_causes_json_str};
    let currentData = [...rootCausesData];
    let currentSort = {{ field: 'rank', direction: 'asc' }};
    const pageSize = 10;
    let currentPage = 1;

    function renderTable() {{
        const tbody = document.getElementById('rootCauseTableBody');
        const start = (currentPage - 1) * pageSize;
        const end = start + pageSize;
        const pageData = currentData.slice(start, end);

        let html = '';
        for (let i = 0; i < pageData.length; i++) {{
            const rc = pageData[i];
            const anomalyClass = rc.is_anomaly ? 'anomaly' : '';
            const badgeClass = rc.is_anomaly ? 'badge-danger' : 'badge-success';
            const sparkline = rc.sparkline || '<span style="color:#ccc;">-</span>';
            const allStates = formatAllStates(rc.all_states);
            const causalPath = formatCausalPath(rc.causal_path);

            html += '<tr class="' + anomalyClass + '" onclick="showDetail(\'' + rc.node_id + '\')" style="cursor:pointer;" title="点击查看详情">';
            html += '<td><strong>' + rc.rank + '</strong></td>';
            html += '<td><strong>' + rc.description + '</strong><br><small style="color: #95a5a6;">' + rc.node_id + '</small></td>';
            html += '<td><span class="badge ' + badgeClass + '">' + rc.state_label + '</span></td>';
            html += '<td><div class="prob-bar"><div class="prob-bar-track"><div class="prob-bar-fill" style="width:' + rc.probability_pct.toFixed(1) + '%;"></div></div><span class="prob-bar-value">' + rc.probability_pct.toFixed(1) + '%</span></div></td>';
            html += '<td>' + sparkline + '</td>';
            html += '<td class="all-states" style="font-size:11px;">' + allStates + '</td>';
            html += '<td class="causal-path" title="' + causalPath + '">' + causalPath + '</td>';
            html += '</tr>';
        }}
        tbody.innerHTML = html;

        renderPagination();
        document.getElementById('rowsInfo').textContent = '显示 ' + (start + 1) + '-' + Math.min(end, currentData.length) + ' 共 ' + currentData.length + ' 条';
    }}

    function formatAllStates(allStatesJson) {{
        try {{
            const states = JSON.parse(allStatesJson);
            const parts = [];
            for (const [k, v] of Object.entries(states)) {{
                parts.push(k + ': ' + (v * 100).toFixed(1) + '%');
            }}
            return parts.join(', ');
        }} catch (e) {{
            return allStatesJson;
        }}
    }}

    function formatCausalPath(pathJson) {{
        try {{
            const path = JSON.parse(pathJson);
            return path.join(' → ') || '无';
        }} catch (e) {{
            return pathJson;
        }}
    }}

    function renderPagination() {{
        const totalPages = Math.ceil(currentData.length / pageSize);
        const pagination = document.getElementById('pagination');

        let html = '<button onclick="goToPage(1)" ' + (currentPage === 1 ? 'disabled' : '') + '>«</button>';
        html += '<button onclick="goToPage(' + (currentPage - 1) + ')" ' + (currentPage === 1 ? 'disabled' : '') + '>‹</button>';

        const maxButtons = 5;
        let startPage = Math.max(1, currentPage - Math.floor(maxButtons / 2));
        let endPage = Math.min(totalPages, startPage + maxButtons - 1);
        startPage = Math.max(1, endPage - maxButtons + 1);

        for (let i = startPage; i <= endPage; i++) {{
            html += '<button onclick="goToPage(' + i + ')" class="' + (i === currentPage ? 'active' : '') + '">' + i + '</button>';
        }}

        html += '<button onclick="goToPage(' + (currentPage + 1) + ')" ' + (currentPage === totalPages ? 'disabled' : '') + '>›</button>';
        html += '<button onclick="goToPage(' + totalPages + ')" ' + (currentPage === totalPages ? 'disabled' : '') + '>»</button>';

        pagination.innerHTML = html;
    }}

    function goToPage(page) {{
        const totalPages = Math.ceil(currentData.length / pageSize);
        if (page < 1 || page > totalPages) return;
        currentPage = page;
        renderTable();
    }}

    function sortBy(field) {{
        if (currentSort.field === field) {{
            currentSort.direction = currentSort.direction === 'asc' ? 'desc' : 'asc';
        }} else {{
            currentSort.field = field;
            currentSort.direction = 'asc';
        }}
        applySort();
        renderTable();
    }}

    function sortTable() {{
        const select = document.getElementById('sortSelect');
        const [field, direction] = select.value.split('-');
        currentSort = {{ field, direction }};
        applySort();
        renderTable();
    }}

    function applySort() {{
        currentData.sort((a, b) => {{
            let valA, valB;
            switch (currentSort.field) {{
                case 'rank': valA = a.rank; valB = b.rank; break;
                case 'name': valA = a.description; valB = b.description; break;
                case 'state': valA = a.state_label; valB = b.state_label; break;
                case 'prob': valA = a.probability; valB = b.probability; break;
                default: valA = a.rank; valB = b.rank;
            }}

            if (typeof valA === 'string') {{
                return currentSort.direction === 'asc'
                    ? valA.localeCompare(valB)
                    : valB.localeCompare(valA);
            }}
            return currentSort.direction === 'asc' ? valA - valB : valB - valA;
        }});

        // Anomaly-first sort
        if (document.getElementById('sortSelect').value === 'anomaly-first') {{
            currentData.sort((a, b) => (b.is_anomaly ? 1 : 0) - (a.is_anomaly ? 1 : 0));
        }}
    }}

    function filterTable() {{
        const searchText = document.getElementById('searchInput').value.toLowerCase();
        currentData = rootCausesData.filter(rc =>
            rc.node_id.toLowerCase().includes(searchText) ||
            rc.description.toLowerCase().includes(searchText)
        );
        currentPage = 1;
        applySort();
        renderTable();
        updateChart();
    }}

    // Export CSV
    function exportCSV() {{
        const headers = ['排名', '节点ID', '描述', '最可能状态', '状态标签', '概率', '概率百分比', '是否异常', '因果路径'];
        let csv = headers.join(',') + '\\n';
        for (let i = 0; i < currentData.length; i++) {{
            const rc = currentData[i];
            const row = [
                rc.rank,
                rc.node_id,
                rc.description,
                rc.state,
                rc.state_label,
                rc.probability.toFixed(4),
                rc.probability_pct.toFixed(2) + '%',
                rc.is_anomaly ? '是' : '否',
                formatCausalPath(rc.causal_path)
            ];
            csv += row.join(',') + '\\n';
        }}

        const blob = new Blob([csv], {{ type: 'text/csv;charset=utf-8;' }});
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = 'root_causes_export.csv';
        a.click();
        URL.revokeObjectURL(url);
    }}

    // Show detail modal
    function showDetail(nodeId) {{
        const rc = rootCausesData.find(r => r.node_id === nodeId);
        if (!rc) return;

        const states = JSON.parse(rc.all_states);
        let statesHtml = '';
        for (const [k, v] of Object.entries(states)) {{
            const bgClass = k === rc.state ? 'bg-primary text-white' : '';
            statesHtml += '<div class="d-flex justify-content-between p-2 ' + bgClass + ' rounded mb-1"><span>' + k + '</span><strong>' + (v * 100).toFixed(1) + '%</strong></div>';
        }}

        const badgeClass = rc.is_anomaly ? 'badge-danger' : 'badge-success';
        let html = '<div class="row"><div class="col-md-6"><h6><i class="bi bi-info-circle"></i> 基本信息</h6>';
        html += '<table class="table table-sm">';
        html += '<tr><td class="fw-bold">节点ID</td><td>' + rc.node_id + '</td></tr>';
        html += '<tr><td class="fw-bold">描述</td><td>' + rc.description + '</td></tr>';
        html += '<tr><td class="fw-bold">最可能状态</td><td><span class="badge ' + badgeClass + '">' + rc.state_label + '</span></td></tr>';
        html += '<tr><td class="fw-bold">后验概率</td><td><strong>' + rc.probability_pct.toFixed(2) + '%</strong></td></tr>';
        html += '</table></div><div class="col-md-6"><h6><i class="bi bi-pie-chart"></i> 状态概率分布</h6>' + statesHtml + '</div></div>';
        html += '<div class="mt-3"><h6><i class="bi bi-arrow-left-right"></i> 因果路径</h6>';
        html += '<p class="text-muted">' + formatCausalPath(rc.causal_path) + '</p></div>';

        document.getElementById('modalBody').innerHTML = html;
        const modal = new bootstrap.Modal(document.getElementById('detailModal'));
        modal.show();
    }}

    // Chart.js initialization
    let probChart = null;
    function initChart() {{
        const ctx = document.getElementById('probChart').getContext('2d');
        const top10 = rootCausesData.slice(0, 10);

        probChart = new Chart(ctx, {{
            type: 'bar',
            data: {{
                labels: top10.map(rc => rc.description.length > 12 ? rc.description.substring(0, 12) + '...' : rc.description),
                datasets: [{{
                    label: '后验概率',
                    data: top10.map(rc => rc.probability_pct),
                    backgroundColor: top10.map(rc =>
                        rc.is_anomaly
                            ? 'rgba(231, 76, 60, 0.8)'
                            : 'rgba(102, 126, 234, 0.8)'
                    ),
                    borderColor: top10.map(rc =>
                        rc.is_anomaly
                            ? 'rgba(231, 76, 60, 1)'
                            : 'rgba(102, 126, 234, 1)'
                    ),
                    borderWidth: 1,
                    borderRadius: 6,
                }}]
            }},
            options: {{
                responsive: true,
                maintainAspectRatio: false,
                plugins: {{
                    legend: {{ display: false }},
                    tooltip: {{
                        callbacks: {{
                            title: function(context) {{
                                const idx = context[0].dataIndex;
                                return top10[idx].description + ' (' + top10[idx].node_id + ')';
                            }},
                            label: function(context) {{
                                return '概率: ' + context.raw.toFixed(2) + '%';
                            }}
                        }}
                    }}
                }},
                scales: {{
                    y: {{
                        beginAtZero: true,
                        title: {{ display: true, text: '后验概率 (%)' }},
                        ticks: {{
                            callback: function(value) {{ return value + '%'; }}
                        }}
                    }},
                    x: {{
                        title: {{ display: true, text: '根因节点' }},
                        ticks: {{ maxRotation: 45 }}
                    }}
                }},
                onClick: function(event, elements) {{
                    if (elements.length > 0) {{
                        const idx = elements[0].index;
                        showDetail(top10[idx].node_id);
                    }}
                }}
            }}
        }});
    }}

    function updateChart() {{
        if (!probChart) return;
        const top10 = currentData.slice(0, 10);
        probChart.data.labels = top10.map(rc => rc.description.length > 12 ? rc.description.substring(0, 12) + '...' : rc.description);
        probChart.data.datasets[0].data = top10.map(rc => rc.probability_pct);
        probChart.data.datasets[0].backgroundColor = top10.map(rc =>
            rc.is_anomaly ? 'rgba(231, 76, 60, 0.8)' : 'rgba(102, 126, 234, 0.8)'
        );
        probChart.update();
    }}

    // Initial render
    renderTable();
    initChart();
    </script>
</body>
</html>'''

        try:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(html_content)
            print(f"[报告生成器] HTML仪表盘已生成: {output_path}")
            return str(output_path)
        except Exception as e:
            raise ReportGenerationError(f"生成HTML报告失败: {e}")

    def _generate_sparkline(self, node_history: List[Dict[str, Any]]) -> str:
        """
        生成迷你趋势图SVG

        Args:
            node_history: 历史数据 [{'date': '2026-01', 'value': 0.85}, ...]

        Returns:
            SVG字符串
        """
        if not node_history or len(node_history) < 2:
            return ""

        # 排序
        sorted_data = sorted(node_history, key=lambda x: x.get('date', ''))
        values = [h.get('value', 0) for h in sorted_data]

        if not values:
            return ""

        min_val = min(values)
        max_val = max(values)
        val_range = max_val - min_val if max_val != min_val else 0.1

        # SVG尺寸
        width = 80
        height = 24
        padding = 2

        # 计算路径点
        points = []
        for i, v in enumerate(values):
            x = padding + (i / (len(values) - 1)) * (width - 2 * padding)
            y = height - padding - ((v - min_val) / val_range) * (height - 2 * padding)
            points.append("{x},{y}")

        # 判断趋势
        is_up = values[-1] > values[0]
        is_down = values[-1] < values[0]
        color = "#e74c3c" if is_up else "#27ae60" if is_down else "#3498db"

        path_d = f"M {points[0].replace(',', ',')} " + " L ".join(["{x},{y}".format(x=p.split(',')[0], y=p.split(',')[1]) for p in points[1:]])

        # 简化路径
        path_parts = []
        for i, v in enumerate(values):
            x = padding + (i / (len(values) - 1)) * (width - 2 * padding)
            y = height - padding - ((v - min_val) / val_range) * (height - 2 * padding)
            path_parts.append("{x},{y}".format(x=round(x, 1), y=round(y, 1)))

        path_d = f"M {path_parts[0]} " + " L ".join(path_parts[1:])

        return f'''<svg class="sparkline" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
    <path d="{path_d}" fill="none" stroke="{color}" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>
</svg>'''

    def generate_full_report(
        self,
        root_causes: List[RootCauseItem],
        observed_evidence: Dict[str, str],
        inference_result: Optional[InferenceResult] = None,
        prefix: str = "qc_analysis",
        causal_graph_svg: Optional[str] = None,
        historical_data: Optional[List[Dict[str, Any]]] = None
    ) -> Dict[str, str]:
        """
        生成完整报告包（CSV明细 + CSV汇总 + HTML报告仪表盘）

        Args:
            root_causes: 根因列表
            observed_evidence: 观测证据
            inference_result: 推断结果
            prefix: 文件名前缀
            causal_graph_svg: 因果图SVG字符串（可选）
            historical_data: 历史数据列表（可选），用于生成迷你趋势图

        Returns:
            生成的报告文件路径字典
        """
        reports = {}

        # CSV明细表
        csv_path = self.generate_csv_report(
            root_causes, observed_evidence,
            filename=f"{prefix}_root_causes.csv"
        )
        reports['csv_detail'] = csv_path

        # CSV汇总
        summary_path = self.generate_summary_csv(
            root_causes, observed_evidence,
            filename=f"{prefix}_summary.csv"
        )
        reports['csv_summary'] = summary_path

        # HTML报告（增强仪表盘版）
        html_path = self.generate_html_report(
            root_causes, observed_evidence, inference_result,
            filename=f"{prefix}_report.html",
            causal_graph_svg=causal_graph_svg,
            historical_data=historical_data
        )
        reports['html_report'] = html_path

        return reports


def generate_reports(
    root_causes: List[RootCauseItem],
    observed_evidence: Dict[str, str],
    output_dir: str = "output",
    inference_result: Optional[InferenceResult] = None,
    causal_graph_svg: Optional[str] = None,
    historical_data: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, str]:
    """
    便捷函数：生成完整报告包

    Args:
        root_causes: 根因列表
        observed_evidence: 观测证据
        output_dir: 输出目录
        inference_result: 推断结果
        causal_graph_svg: 因果图SVG字符串（可选）
        historical_data: 历史数据列表（可选）

    Returns:
        报告文件路径字典
    """
    generator = ReportGenerator(output_dir=output_dir)
    return generator.generate_full_report(
        root_causes, observed_evidence, inference_result,
        causal_graph_svg=causal_graph_svg,
        historical_data=historical_data
    )