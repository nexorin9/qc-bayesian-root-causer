#!/usr/bin/env python3
"""
批量历史推断趋势分析模块
读取历史推断记录，分析同一科室/同一异常类型的根因排名随时间的变化趋势，输出趋势HTML图表
"""

import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import math

from history_tracker import HistoryTracker, InferenceRecord


class TrendAnalysisError(Exception):
    """趋势分析异常"""
    pass


def parse_timestamp(ts: str) -> datetime:
    """解析时间戳字符串"""
    if isinstance(ts, str):
        return datetime.fromisoformat(ts)
    return ts


def extract_root_cause_sequence(
    records: List[InferenceRecord],
    department: Optional[str] = None,
    anomaly_type: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    从历史记录中提取根因序列

    Args:
        records: 历史记录列表
        department: 科室筛选（可选）
        anomaly_type: 异常类型筛选（可选）

    Returns:
        按时间排序的根因序列列表
    """
    filtered = records

    if department:
        filtered = [r for r in filtered if r.department == department]
    if anomaly_type:
        filtered = [r for r in filtered if anomaly_type in r.anomalies]

    # 按时间排序
    filtered = sorted(filtered, key=lambda r: parse_timestamp(r.timestamp))

    sequence = []
    for record in filtered:
        record_entry = {
            'timestamp': record.timestamp,
            'record_id': record.record_id,
            'department': record.department,
            'anomalies': record.anomalies,
            'root_causes': record.root_causes[:10] if record.root_causes else [],  # TOP10
        }
        sequence.append(record_entry)

    return sequence


def compute_trend_metrics(
    root_cause_sequence: List[Dict[str, Any]],
    target_node_id: str
) -> Dict[str, Any]:
    """
    计算指定根因节点的趋势指标

    Args:
        root_cause_sequence: 根因序列
        target_node_id: 目标节点ID

    Returns:
        趋势指标字典
    """
    if not root_cause_sequence:
        return {
            'node_id': target_node_id,
            'data_points': 0,
            'trend': 'insufficient_data',
            'avg_probability': None,
            'min_probability': None,
            'max_probability': None,
            'std_deviation': None,
            'change_rate': None,
            'first_value': None,
            'last_value': None,
        }

    values = []
    timestamps = []

    for entry in root_cause_sequence:
        ts = parse_timestamp(entry['timestamp'])
        timestamps.append(ts)

        # 在根因列表中查找目标节点
        prob = None
        for rc in entry['root_causes']:
            rc_id = rc.get('node_id', '')
            if rc_id == target_node_id:
                prob = rc.get('probability', 0)
                break
        values.append(prob if prob is not None else 0.0)

    if not values:
        return {
            'node_id': target_node_id,
            'data_points': 0,
            'trend': 'no_data',
            'avg_probability': None,
            'min_probability': None,
            'max_probability': None,
            'std_deviation': None,
            'change_rate': None,
            'first_value': None,
            'last_value': None,
        }

    # 计算统计指标
    n = len(values)
    avg_prob = sum(values) / n
    min_prob = min(values)
    max_prob = max(values)

    # 标准差
    variance = sum((v - avg_prob) ** 2 for v in values) / n
    std_dev = math.sqrt(variance)

    # 变化率 (线性回归斜率)
    change_rate = None
    if n >= 2:
        # 简化的线性回归斜率
        x_mean = (n - 1) / 2
        y_mean = avg_prob
        numerator = sum((i - x_mean) * (values[i] - y_mean) for i in range(n))
        denominator = sum((i - x_mean) ** 2 for i in range(n))
        if denominator > 0:
            change_rate = numerator / denominator

    # 趋势判断
    trend = 'insufficient_data'
    if n >= 3 and change_rate is not None:
        if change_rate > 0.02:
            trend = 'increasing'
        elif change_rate < -0.02:
            trend = 'decreasing'
        else:
            trend = 'stable'

    return {
        'node_id': target_node_id,
        'data_points': n,
        'trend': trend,
        'avg_probability': avg_prob,
        'min_probability': min_prob,
        'max_probability': max_prob,
        'std_deviation': std_dev,
        'change_rate': change_rate,
        'first_value': values[0],
        'last_value': values[-1],
    }


def analyze_department_trends(
    root_cause_sequence: List[Dict[str, Any]]
) -> Dict[str, Any]:
    """
    分析科室维度的趋势

    Args:
        root_cause_sequence: 根因序列

    Returns:
        科室趋势分析结果
    """
    # 收集所有出现过的根因节点
    all_nodes = set()
    for entry in root_cause_sequence:
        for rc in entry['root_causes']:
            all_nodes.add(rc.get('node_id', ''))

    node_trends = {}
    for node_id in sorted(all_nodes):
        if node_id:
            metrics = compute_trend_metrics(root_cause_sequence, node_id)
            node_trends[node_id] = metrics

    return node_trends


def generate_trend_html(
    root_cause_sequence: List[Dict[str, Any]],
    department: Optional[str] = None,
    anomaly_type: Optional[str] = None,
    output_path: Optional[str] = None
) -> str:
    """
    生成趋势分析HTML报告

    Args:
        root_cause_sequence: 根因序列
        department: 科室名称
        anomaly_type: 异常类型
        output_path: 输出文件路径（可选）

    Returns:
        HTML内容字符串
    """
    node_trends = analyze_department_trends(root_cause_sequence)

    # 准备图表数据
    if not root_cause_sequence:
        chart_data = {}
    else:
        # 按时间排序的各节点概率数据
        chart_data = {}
        for entry in root_cause_sequence:
            ts_key = parse_timestamp(entry['timestamp']).strftime('%Y-%m-%d %H:%M')
            for rc in entry['root_causes']:
                node_id = rc.get('node_id', '')
                prob = rc.get('probability', 0)
                if node_id not in chart_data:
                    chart_data[node_id] = []
                chart_data[node_id].append({'timestamp': ts_key, 'probability': prob})

    # 生成HTML
    html_parts = []
    html_parts.append('<!DOCTYPE html>')
    html_parts.append('<html lang="zh-CN">')
    html_parts.append('<head>')
    html_parts.append('    <meta charset="UTF-8">')
    html_parts.append('    <meta name="viewport" content="width=device-width, initial-scale=1.0">')
    html_parts.append('    <title>根因追溯趋势分析报告</title>')
    html_parts.append('    <script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>')
    html_parts.append('    <style>')
    html_parts.append('        * { margin: 0; padding: 0; box-sizing: border-box; }')
    html_parts.append('        body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif; background: #f5f7fa; padding: 20px; }')
    html_parts.append('        .container { max-width: 1400px; margin: 0 auto; }')
    html_parts.append('        h1 { color: #1a1a2e; margin-bottom: 20px; font-size: 28px; }')
    html_parts.append('        .summary { background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }')
    html_parts.append('        .summary h2 { color: #16213e; margin-bottom: 16px; font-size: 20px; }')
    html_parts.append('        .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; }')
    html_parts.append('        .stat-card { background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 16px; border-radius: 8px; }')
    html_parts.append('        .stat-card.green { background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%); }')
    html_parts.append('        .stat-card.orange { background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%); }')
    html_parts.append('        .stat-card.blue { background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%); }')
    html_parts.append('        .stat-label { font-size: 12px; opacity: 0.9; margin-bottom: 4px; }')
    html_parts.append('        .stat-value { font-size: 24px; font-weight: bold; }')
    html_parts.append('        .chart-section { background: white; border-radius: 12px; padding: 24px; margin-bottom: 24px; box-shadow: 0 2px 8px rgba(0,0,0,0.08); }')
    html_parts.append('        .chart-section h2 { color: #16213e; margin-bottom: 16px; font-size: 20px; }')
    html_parts.append('        .chart-container { position: relative; height: 400px; margin-bottom: 24px; }')
    html_parts.append('        .trend-table { width: 100%; border-collapse: collapse; }')
    html_parts.append('        .trend-table th { background: #f8f9fa; padding: 12px 16px; text-align: left; font-weight: 600; color: #495057; border-bottom: 2px solid #dee2e6; }')
    html_parts.append('        .trend-table td { padding: 12px 16px; border-bottom: 1px solid #eee; }')
    html_parts.append('        .trend-badge { display: inline-block; padding: 4px 12px; border-radius: 20px; font-size: 12px; font-weight: 600; }')
    html_parts.append('        .trend-increasing { background: #fff3cd; color: #856404; }')
    html_parts.append('        .trend-decreasing { background: #d4edda; color: #155724; }')
    html_parts.append('        .trend-stable { background: #e2e3e5; color: #383d41; }')
    html_parts.append('        .trend-insufficient { background: #f8f9fa; color: #6c757d; }')
    html_parts.append('        .filter-info { color: #6c757d; margin-bottom: 16px; font-size: 14px; }')
    html_parts.append('        .no-data { text-align: center; padding: 60px 20px; color: #6c757d; }')
    html_parts.append('    </style>')
    html_parts.append('</head>')
    html_parts.append('<body>')
    html_parts.append('    <div class="container">')
    html_parts.append('        <h1>根因追溯趋势分析报告</h1>')

    # 筛选条件
    if department or anomaly_type:
        filters = []
        if department:
            filters.append(f"科室: {department}")
        if anomaly_type:
            filters.append(f"异常类型: {anomaly_type}")
        html_parts.append(f'        <div class="filter-info">筛选条件: {" | ".join(filters)}</div>')

    # 统计摘要
    html_parts.append('        <div class="summary">')
    html_parts.append('            <h2>统计摘要</h2>')
    html_parts.append('            <div class="summary-grid">')

    n_records = len(root_cause_sequence)
    n_nodes = len(node_trends)
    n_increasing = sum(1 for m in node_trends.values() if m['trend'] == 'increasing')
    n_decreasing = sum(1 for m in node_trends.values() if m['trend'] == 'decreasing')

    html_parts.append(f'                <div class="stat-card"><div class="stat-label">推断记录数</div><div class="stat-value">{n_records}</div></div>')
    html_parts.append(f'                <div class="stat-card blue"><div class="stat-label">监控根因数</div><div class="stat-value">{n_nodes}</div></div>')
    html_parts.append(f'                <div class="stat-card orange"><div class="stat-label">上升趋势</div><div class="stat-value">{n_increasing}</div></div>')
    html_parts.append(f'                <div class="stat-card green"><div class="stat-label">下降趋势</div><div class="stat-value">{n_decreasing}</div></div>')

    html_parts.append('            </div>')
    html_parts.append('        </div>')

    if root_cause_sequence:
        # 趋势图表
        html_parts.append('        <div class="chart-section">')
        html_parts.append('            <h2>根因概率趋势</h2>')
        html_parts.append('            <div class="chart-container">')
        html_parts.append('                <canvas id="trendChart"></canvas>')
        html_parts.append('            </div>')
        html_parts.append('        </div>')

        # 注入Chart.js数据
        timestamps_js = json.dumps([parse_timestamp(e['timestamp']).strftime('%Y-%m-%d %H:%M') for e in root_cause_sequence])

        datasets_js = []
        colors = ['#FF6384', '#36A2EB', '#FFCE56', '#4BC0C0', '#9966FF', '#FF9F40', '#C9CBC4', '#4D5360', '#F7464A', '#46BFBD']
        for i, (node_id, data) in enumerate(chart_data.items()):
            color = colors[i % len(colors)]
            prob_values = [d['probability'] for d in data]
            datasets_js.append(f'{{ label: "{node_id}", data: {json.dumps(prob_values)}, borderColor: "{color}", backgroundColor: "{color}20", tension: 0.3, fill: false }}')

        html_parts.append('        <script>')
        html_parts.append('            const ctx = document.getElementById("trendChart").getContext("2d");')
        html_parts.append(f'            const labels = {timestamps_js};')
        html_parts.append(f'            const datasets = [{", ".join(datasets_js)}];')
        html_parts.append('            new Chart(ctx, { type: "line", data: { labels, datasets }, options: { responsive: true, maintainAspectRatio: false, plugins: { legend: { position: "bottom" } }, scales: { y: { beginAtZero: true, max: 1 } } } });')
        html_parts.append('        </script>')

        # 趋势表格
        html_parts.append('        <div class="chart-section">')
        html_parts.append('            <h2>根因趋势明细</h2>')
        html_parts.append('            <table class="trend-table">')
        html_parts.append('                <thead>')
        html_parts.append('                    <tr>')
        html_parts.append('                        <th>根因节点</th>')
        html_parts.append('                        <th>数据点数</th>')
        html_parts.append('                        <th>趋势</th>')
        html_parts.append('                        <th>平均概率</th>')
        html_parts.append('                        <th>最小值</th>')
        html_parts.append('                        <th>最大值</th>')
        html_parts.append('                        <th>变化率</th>')
        html_parts.append('                        <th>首次值</th>')
        html_parts.append('                        <th>最近值</th>')
        html_parts.append('                    </tr>')
        html_parts.append('                </thead>')
        html_parts.append('                <tbody>')

        for node_id, metrics in sorted(node_trends.items()):
            trend = metrics['trend']
            if trend == 'increasing':
                badge_class = 'trend-increasing'
                trend_text = '上升'
            elif trend == 'decreasing':
                badge_class = 'trend-decreasing'
                trend_text = '下降'
            elif trend == 'stable':
                badge_class = 'trend-stable'
                trend_text = '稳定'
            else:
                badge_class = 'trend-insufficient'
                trend_text = '数据不足'

            avg_p = f"{metrics['avg_probability']:.3f}" if metrics['avg_probability'] is not None else '-'
            min_p = f"{metrics['min_probability']:.3f}" if metrics['min_probability'] is not None else '-'
            max_p = f"{metrics['max_probability']:.3f}" if metrics['max_probability'] is not None else '-'
            cr = f"{metrics['change_rate']:.4f}" if metrics['change_rate'] is not None else '-'
            first_v = f"{metrics['first_value']:.3f}" if metrics['first_value'] is not None else '-'
            last_v = f"{metrics['last_value']:.3f}" if metrics['last_value'] is not None else '-'

            html_parts.append('                    <tr>')
            html_parts.append(f'                        <td>{node_id}</td>')
            html_parts.append(f'                        <td>{metrics["data_points"]}</td>')
            html_parts.append(f'                        <td><span class="trend-badge {badge_class}">{trend_text}</span></td>')
            html_parts.append(f'                        <td>{avg_p}</td>')
            html_parts.append(f'                        <td>{min_p}</td>')
            html_parts.append(f'                        <td>{max_p}</td>')
            html_parts.append(f'                        <td>{cr}</td>')
            html_parts.append(f'                        <td>{first_v}</td>')
            html_parts.append(f'                        <td>{last_v}</td>')
            html_parts.append('                    </tr>')

        html_parts.append('                </tbody>')
        html_parts.append('            </table>')
        html_parts.append('        </div>')
    else:
        html_parts.append('        <div class="chart-section">')
        html_parts.append('            <div class="no-data">暂无历史数据可供分析</div>')
        html_parts.append('        </div>')

    html_parts.append('    </div>')
    html_parts.append('</body>')
    html_parts.append('</html>')

    html_content = '\n'.join(html_parts)

    if output_path:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

    return html_content


class TrendAnalyzer:
    """
    趋势分析器
    读取历史记录，分析根因排名趋势，生成HTML报告
    """

    def __init__(self, history_dir: str = "data/history"):
        self.history_dir = history_dir
        self.tracker = HistoryTracker(history_dir)

    def analyze(
        self,
        department: Optional[str] = None,
        anomaly_type: Optional[str] = None,
        output_path: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        执行趋势分析

        Args:
            department: 科室筛选
            anomaly_type: 异常类型筛选
            output_path: 输出HTML文件路径

        Returns:
            趋势分析结果
        """
        records = self.tracker.list_all()

        if not records:
            return {
                'success': False,
                'error': 'No history records found',
                'department': department,
                'anomaly_type': anomaly_type,
            }

        sequence = extract_root_cause_sequence(records, department, anomaly_type)

        if not sequence:
            return {
                'success': False,
                'error': 'No records match the filter criteria',
                'department': department,
                'anomaly_type': anomaly_type,
            }

        node_trends = analyze_department_trends(sequence)

        html_content = None
        if output_path:
            html_content = generate_trend_html(sequence, department, anomaly_type, output_path)

        return {
            'success': True,
            'department': department,
            'anomaly_type': anomaly_type,
            'record_count': len(sequence),
            'node_trends': node_trends,
            'output_path': output_path,
            'html_content': html_content,
        }


def main():
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(description='批量历史推断趋势分析')
    parser.add_argument('--history-dir', default='data/history', help='历史记录目录')
    parser.add_argument('--department', help='科室筛选')
    parser.add_argument('--anomaly-type', help='异常类型筛选')
    parser.add_argument('--output', default='output_trend/trend_report.html', help='输出HTML路径')

    args = parser.parse_args()

    analyzer = TrendAnalyzer(args.history_dir)
    result = analyzer.analyze(
        department=args.department,
        anomaly_type=args.anomaly_type,
        output_path=args.output
    )

    if result['success']:
        print(f"趋势分析完成: {result['record_count']} 条记录")
        print(f"监控节点数: {len(result['node_trends'])}")
        print(f"报告已生成: {result['output_path']}")

        # 打印趋势摘要
        increasing = sum(1 for m in result['node_trends'].values() if m['trend'] == 'increasing')
        decreasing = sum(1 for m in result['node_trends'].values() if m['trend'] == 'decreasing')
        stable = sum(1 for m in result['node_trends'].values() if m['trend'] == 'stable')

        print(f"上升趋势: {increasing}, 下降趋势: {decreasing}, 稳定: {stable}")
    else:
        print(f"分析失败: {result.get('error', 'Unknown error')}")


if __name__ == '__main__':
    main()