#!/usr/bin/env python3
"""
HTML因果图可视化模块
生成因果DAG的HTML可视化（用matplotlib/networkx渲染为SVG嵌入HTML），
高亮后验概率高的根因节点，标注边权重
"""

import io
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import networkx as nx

from src.dag_model import QCIndicatorDAG, NodeType
from src.inference_engine import InferenceResult


class VisualizerError(Exception):
    """可视化异常"""
    pass


class ContributionDecomposer:
    """
    根因贡献度分解器

    当多根因同时异常时，计算各根因对观测异常的贡献度分解。
    使用因果效应分解公式，基于路径贡献度和后验概率计算各根因的贡献比例。
    """

    def __init__(self, dag: QCIndicatorDAG, inference_result: InferenceResult):
        """
        初始化贡献度分解器

        Args:
            dag: 因果DAG模型
            inference_result: 贝叶斯推断结果
        """
        self.dag = dag
        self.inference_result = inference_result

    def compute_contributions(self) -> Dict[str, float]:
        """
        计算各根因的贡献度

        使用因果路径分解：
        1. 对于每个根因，计算其到观测节点的路径集合
        2. 每条路径的贡献 = 路径上所有边权重的乘积
        3. 总贡献 = 后验概率 × 路径贡献权重
        4. 归一化使各根因贡献之和为1

        Returns:
            {根因节点ID: 贡献比例(0-1)} 归一化的贡献度字典
        """
        root_nodes = self.dag.get_root_cause_nodes()
        observable_nodes = self.dag.get_observable_nodes()

        if not root_nodes or not observable_nodes:
            return {}

        contributions = {}

        # 计算每个根因的路径贡献
        for root in root_nodes:
            # 获取该根因到所有观测节点的路径
            path_weights = []
            for observable in observable_nodes:
                paths = self._get_all_paths(root, observable)
                for path in paths:
                    # 路径权重 = 路径上所有边权重的乘积
                    path_weight = self._compute_path_weight(path)
                    path_weights.append(path_weight)

            # 该根因的总路径贡献（去重后求和）
            unique_weight = sum(set(path_weights)) if path_weights else 0.0

            # 获取后验概率
            posterior = self._get_posterior_probability(root)

            # 贡献 = 后验概率 × 路径权重
            contributions[root] = posterior * unique_weight

        # 归一化使总和为1
        total = sum(contributions.values())
        if total > 0:
            contributions = {k: v / total for k, v in contributions.items()}

        return contributions

    def compute_contributions_with_states(self) -> Dict[str, Dict[str, float]]:
        """
        计算各根因在不同状态下的贡献度

        Returns:
            {根因节点ID: {状态: 贡献比例}}
        """
        root_nodes = self.dag.get_root_cause_nodes()
        observable_nodes = self.dag.get_observable_nodes()

        if not root_nodes or not observable_nodes:
            return {}

        all_state_contributions = {}

        for root in root_nodes:
            state_contributions = {}
            root_posteriors = self.inference_result.root_cause_posteriors.get(root, {})

            for state, posterior in root_posteriors.items():
                # 计算该状态下的路径贡献
                path_weights = []
                for observable in observable_nodes:
                    paths = self._get_all_paths(root, observable)
                    for path in paths:
                        path_weight = self._compute_path_weight(path)
                        path_weights.append(path_weight)

                unique_weight = sum(set(path_weights)) if path_weights else 0.0
                state_contributions[state] = posterior * unique_weight

            # 归一化
            total = sum(state_contributions.values())
            if total > 0:
                state_contributions = {k: v / total for k, v in state_contributions.items()}

            all_state_contributions[root] = state_contributions

        return all_state_contributions

    def _get_all_paths(self, source: str, target: str) -> List[List[str]]:
        """
        获取两个节点之间的所有有向路径

        Args:
            source: 起始节点
            target: 目标节点

        Returns:
            所有路径的节点列表
        """
        try:
            return list(nx.all_simple_paths(self.dag.graph, source, target))
        except Exception:
            return []

    def _compute_path_weight(self, path: List[str]) -> float:
        """
        计算路径权重（路径上所有边权重的乘积）

        Args:
            path: 路径节点列表

        Returns:
            路径权重
        """
        weight = 1.0
        for i in range(len(path) - 1):
            edge_data = self.dag.edge_metadata.get((path[i], path[i + 1]), {})
            edge_weight = edge_data.get('weight', 1.0)
            weight *= edge_weight
        return weight

    def _get_posterior_probability(self, node_id: str) -> float:
        """
        获取节点的最大后验概率

        Args:
            node_id: 节点ID

        Returns:
            最大后验概率
        """
        state_probs = self.inference_result.root_cause_posteriors.get(node_id, {})
        if not state_probs:
            return 0.0
        return max(state_probs.values())

    def get_top_contributors(self, top_n: int = 5) -> List[Tuple[str, float]]:
        """
        获取贡献最大的前N个根因

        Args:
            top_n: 返回数量

        Returns:
            [(根因ID, 贡献比例), ...]
        """
        contributions = self.compute_contributions()
        sorted_items = sorted(contributions.items(), key=lambda x: x[1], reverse=True)
        return sorted_items[:top_n]


def render_contribution_stacked_bar(
    contributions: Dict[str, float],
    title: str = "Contribution Decomposition"
) -> str:
    """
    渲染贡献度堆叠柱状图（返回SVG字符串）

    使用纯SVG渲染，避免matplotlib中文字体问题

    Args:
        contributions: 归一化的贡献度字典
        title: 图表标题（英文）

    Returns:
        SVG字符串
    """
    if not contributions:
        return ""

    # 颜色映射
    COLORS = [
        '#E74C3C', '#3498DB', '#27AE60', '#F39C12', '#9B59B6',
        '#1ABC9C', '#E91E63', '#00BCD4', '#FF5722', '#795548'
    ]

    # 排序并准备数据
    sorted_items = sorted(contributions.items(), key=lambda x: x[1], reverse=True)

    # 构建SVG
    width = 600
    height = 300
    bar_height = 40
    margin_top = 60
    margin_left = 120
    margin_right = 20

    svg_parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
    ]

    # 标题
    svg_parts.append(f'<text x="{width//2}" y="30" text-anchor="middle" font-size="14" font-weight="bold" fill="#2C3E50">{title}</text>')

    # Y轴标签
    svg_parts.append(f'<text x="{margin_left - 10}" y="{margin_top + bar_height//2 + 5}" text-anchor="end" font-size="11" fill="#2C3E50">Contribution</text>')

    # 绘制堆叠条形
    y = margin_top
    bar_total_width = width - margin_left - margin_right

    for i, (node_id, value) in enumerate(sorted_items):
        color = COLORS[i % len(COLORS)]
        bar_width = value * bar_total_width

        # 条形
        svg_parts.append(f'<rect x="{margin_left}" y="{y}" width="{bar_width}" height="{bar_height}" fill="{color}" rx="3"/>')

        # 百分比标签（只在大到足够显示时）
        if bar_width > 40:
            svg_parts.append(f'<text x="{margin_left + bar_width/2}" y="{y + bar_height/2 + 4}" text-anchor="middle" font-size="11" font-weight="bold" fill="white">{value*100:.1f}%</text>')

        # Y轴刻度标签
        label = node_id.replace('_', ' ')
        svg_parts.append(f'<text x="{margin_left - 10}" y="{y + bar_height//2 + 4}" text-anchor="end" font-size="10" fill="#2C3E50">{label}</text>')

        # X轴辅助线
        svg_parts.append(f'<line x1="{margin_left + bar_width}" y1="{y}" x2="{margin_left + bar_width}" y2="{y + bar_height}" stroke="#fff" stroke-width="1"/>')

        y += bar_height + 10

    # X轴标签
    svg_parts.append(f'<text x="{width//2}" y="{height - 10}" text-anchor="middle" font-size="11" fill="#7F8C8D">Contribution Ratio</text>')

    # X轴比例尺
    scale_y = y + 10
    for pct in [0, 25, 50, 75, 100]:
        x = margin_left + (pct / 100) * bar_total_width
        svg_parts.append(f'<line x1="{x}" y1="{scale_y}" x2="{x}" y2="{scale_y + 5}" stroke="#7F8C8D" stroke-width="1"/>')
        svg_parts.append(f'<text x="{x}" y="{scale_y + 15}" text-anchor="middle" font-size="9" fill="#7F8C8D">{pct}%</text>')

    svg_parts.append('</svg>')
    return '\n'.join(svg_parts)


# 节点类型颜色映射
NODE_COLORS = {
    NodeType.ROOT_CAUSE: '#E74C3C',      # 红色 - 根因
    NodeType.INTERMEDIATE: '#F39C12',    # 橙色 - 中间变量
    NodeType.OBSERVABLE: '#27AE60',      # 绿色 - 观测指标
}

# 状态颜色映射（用于高亮后验概率）
STATE_COLORS = {
    'HIGH': '#E74C3C',    # 红色
    'MEDIUM': '#F39C12',  # 橙色
    'LOW': '#27AE60',     # 绿色
}


class DAGVisualizer:
    """
    因果DAG可视化器
    生成HTML格式的因果图可视化
    """

    def __init__(self, dag: QCIndicatorDAG):
        """
        初始化可视化器

        Args:
            dag: 因果DAG模型
        """
        self.dag = dag
        self._pos: Optional[Dict[str, Tuple[float, float]]] = None

    def _compute_layout(self) -> Dict[str, Tuple[float, float]]:
        """
        计算节点布局（层次结构：根因在左，观测在右）

        Returns:
            {节点ID: (x, y)} 字典
        """
        G = self.dag.graph

        # 按节点类型分层
        root_nodes = self.dag.get_root_cause_nodes()
        intermediate_nodes = self.dag.get_intermediate_nodes()
        observable_nodes = self.dag.get_observable_nodes()

        pos = {}

        # 根因节点：最左侧
        for i, node in enumerate(root_nodes):
            y = 1.0 - (i + 1) / (len(root_nodes) + 1)
            pos[node] = (0.0, y)

        # 中间节点：中间
        for i, node in enumerate(intermediate_nodes):
            y = 1.0 - (i + 1) / (len(intermediate_nodes) + 1)
            pos[node] = (0.5, y)

        # 观测节点：最右侧
        for i, node in enumerate(observable_nodes):
            y = 1.0 - (i + 1) / (len(observable_nodes) + 1)
            pos[node] = (1.0, y)

        # 如果有未分配的节点，使用spring布局填充
        assigned = set(pos.keys())
        unassigned = [n for n in G.nodes() if n not in assigned]
        if unassigned:
            # 使用NetworkX的spring布局
            subG = G.subgraph(unassigned)
            sub_pos = nx.spring_layout(subG, seed=42)
            for node, (x, y) in sub_pos.items():
                pos[node] = (x * 0.3 + 0.35, y * 0.3 + 0.5)

        self._pos = pos
        return pos

    def _draw_node(self,
                   ax,
                   node_id: str,
                   pos: Dict[str, Tuple[float, float]],
                   posterior: Optional[float] = None,
                   state: Optional[str] = None) -> None:
        """
        在图上绘制单个节点

        Args:
            ax: matplotlib Axes
            node_id: 节点ID
            pos: 节点位置字典
            posterior: 后验概率（用于高亮）
            state: 最可能状态
        """
        x, y = pos[node_id]
        node_info = self.dag.get_node_info(node_id)
        node_type = node_info['type']

        # 根据后验概率选择颜色
        if posterior is not None and state is not None:
            # 使用状态颜色
            color = STATE_COLORS.get(state, '#3498DB')
            # 边缘加粗表示高概率
            edgecolor = '#2C3E50'
            linewidth = 2.5 if posterior > 0.6 else 1.5
        else:
            color = NODE_COLORS.get(NodeType(node_type), '#3498DB')
            edgecolor = '#2C3E50'
            linewidth = 1.5

        # 绘制节点（圆形）
        circle = plt.Circle(
            (x, y), 0.06,
            color=color,
            ec=edgecolor,
            linewidth=linewidth,
            zorder=3
        )
        ax.add_patch(circle)

        # 添加节点标签
        label = node_id.replace('_', '\n')
        ax.text(x, y, label,
                ha='center', va='center',
                fontsize=8, fontweight='bold',
                color='white',
                zorder=4)

        # 如果有后验概率信息，添加到节点下方
        if posterior is not None:
            prob_text = f"{posterior:.2f}"
            ax.text(x, y - 0.10, prob_text,
                    ha='center', va='top',
                    fontsize=7, color='#2C3E50',
                    zorder=4)

    def _draw_edge(self,
                   ax,
                   from_node: str,
                   to_node: str,
                   pos: Dict[str, Tuple[float, float]],
                   weight: float = 1.0) -> None:
        """
        在图上绘制边

        Args:
            ax: matplotlib Axes
            from_node: 起始节点
            to_node: 目标节点
            pos: 节点位置字典
            weight: 边权重
        """
        x1, y1 = pos[from_node]
        x2, y2 = pos[to_node]

        # 计算起点和终点（避免穿过节点圆心）
        dx = x2 - x1
        dy = y2 - y1
        length = np.sqrt(dx**2 + dy**2)
        if length == 0:
            return

        # 从圆周开始到圆周
        start_x = x1 + 0.07 * dx / length
        start_y = y1 + 0.07 * dy / length
        end_x = x2 - 0.07 * dx / length
        end_y = y2 - 0.07 * dy / length

        # 边的粗细与权重成正比
        linewidth = max(1.0, weight * 2.0)

        ax.annotate('',
                    xy=(end_x, end_y),
                    xytext=(start_x, start_y),
                    arrowprops=dict(
                        arrowstyle='->',
                        color='#7F8C8D',
                        lw=linewidth,
                        connectionstyle='arc3,rad=0.1'
                    ),
                    zorder=2)

    def render_to_svg(self,
                      posterior_probs: Optional[Dict[str, float]] = None,
                      node_states: Optional[Dict[str, str]] = None) -> str:
        """
        渲染DAG为SVG字符串

        Args:
            posterior_probs: 根因后验概率 {节点ID: 概率}
            node_states: 节点最可能状态 {节点ID: 状态}

        Returns:
            SVG字符串
        """
        fig, ax = plt.subplots(1, 1, figsize=(12, 8))
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(-0.2, 1.2)
        ax.set_aspect('equal')
        ax.axis('off')

        pos = self._compute_layout()

        # 绘制边
        for from_node, to_node in self.dag.graph.edges():
            edge_data = self.dag.edge_metadata.get((from_node, to_node), {})
            weight = edge_data.get('weight', 1.0)
            self._draw_edge(ax, from_node, to_node, pos, weight)

        # 绘制节点
        for node_id in self.dag.graph.nodes():
            posterior = posterior_probs.get(node_id) if posterior_probs else None
            state = node_states.get(node_id) if node_states else None
            self._draw_node(ax, node_id, pos, posterior, state)

        # 添加图例
        self._add_legend(ax)

        # 添加标题
        ax.set_title('质控指标因果追溯图', fontsize=14, fontweight='bold', pad=20)

        plt.tight_layout()

        # 转换为SVG
        buf = io.BytesIO()
        plt.savefig(buf, format='svg', bbox_inches='tight', dpi=150)
        buf.seek(0)
        svg_str = buf.read().decode('utf-8')
        plt.close(fig)

        return svg_str

    def _add_legend(self, ax) -> None:
        """添加图例"""
        legend_elements = [
            mpatches.Patch(color=NODE_COLORS[NodeType.ROOT_CAUSE], label='根因节点'),
            mpatches.Patch(color=NODE_COLORS[NodeType.INTERMEDIATE], label='中间变量'),
            mpatches.Patch(color=NODE_COLORS[NodeType.OBSERVABLE], label='观测指标'),
        ]
        ax.legend(handles=legend_elements,
                  loc='upper right',
                  fontsize=9,
                  framealpha=0.9)

    def generate_html(self,
                      output_path: str,
                      posterior_probs: Optional[Dict[str, float]] = None,
                      node_states: Optional[Dict[str, str]] = None,
                      title: str = "质控异常贝叶斯根因追溯",
                      inference_result: Optional[InferenceResult] = None) -> None:
        """
        生成完整的HTML报告

        Args:
            output_path: 输出HTML文件路径
            posterior_probs: 根因后验概率
            node_states: 节点最可能状态
            title: 报告标题
            inference_result: 贝叶斯推断结果（用于贡献度分解）
        """
        svg_str = self.render_to_svg(posterior_probs, node_states)

        # 计算贡献度分解
        contribution_svg = ""
        contribution_data = {}
        if inference_result is not None:
            try:
                decomposer = ContributionDecomposer(self.dag, inference_result)
                contributions = decomposer.compute_contributions()
                if contributions:
                    contribution_svg = render_contribution_stacked_bar(
                        contributions, "根因贡献度分解"
                    )
                    contribution_data = contributions
            except Exception as e:
                print(f"[可视化] 贡献度分解失败: {e}")

        # 构建HTML
        html_content = self._build_html(
            title, svg_str, posterior_probs, node_states,
            contribution_svg, contribution_data
        )

        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"[可视化] HTML报告已生成: {output_path}")

    def _build_html(self,
                     title: str,
                     svg_str: str,
                     posterior_probs: Optional[Dict[str, float]],
                     node_states: Optional[Dict[str, str]],
                     contribution_svg: str = "",
                     contribution_data: Optional[Dict[str, float]] = None) -> str:
        """构建完整HTML页面"""
        # 生成根因排名表格
        ranking_html = ""
        if posterior_probs:
            sorted_causes = sorted(posterior_probs.items(), key=lambda x: x[1], reverse=True)
            ranking_rows = ""
            for i, (node_id, prob) in enumerate(sorted_causes, 1):
                state = node_states.get(node_id, 'N/A') if node_states else 'N/A'
                prob_bar = f"<div style='width:{prob*100:.1f}%;background:#E74C3C;height:20px;border-radius:3px;'></div>"
                ranking_rows += f"""
                <tr>
                    <td>{i}</td>
                    <td><strong>{node_id}</strong></td>
                    <td>{state}</td>
                    <td style="width:40%;">
                        <div style="background:#ECF0F1;height:20px;border-radius:3px;">
                            {prob_bar}
                        </div>
                        <span>{prob:.3f}</span>
                    </td>
                </tr>
                """
            ranking_html = f"""
            <div class="section">
                <h2>根因概率排名</h2>
                <table>
                    <thead>
                        <tr>
                            <th>排名</th>
                            <th>根因节点</th>
                            <th>最可能状态</th>
                            <th>后验概率</th>
                        </tr>
                    </thead>
                    <tbody>
                        {ranking_rows}
                    </tbody>
                </table>
            </div>
            """

        # 生成贡献度分解部分
        contribution_html = ""
        if contribution_svg and contribution_data:
            # 生成贡献度详情表格
            contrib_rows = ""
            sorted_contrib = sorted(contribution_data.items(), key=lambda x: x[1], reverse=True)
            colors = ['#E74C3C', '#3498DB', '#27AE60', '#F39C12', '#9B59B6',
                     '#1ABC9C', '#E91E63', '#00BCD4', '#FF5722', '#795548']
            for i, (node_id, contrib) in enumerate(sorted_contrib):
                color = colors[i % len(colors)]
                contrib_bar = f"<div style='width:{contrib*100:.1f}%;background:{color};height:20px;border-radius:3px;'></div>"
                contrib_rows += f"""
                <tr>
                    <td>{i + 1}</td>
                    <td><strong>{node_id}</strong></td>
                    <td style="width:50%;">
                        <div style="background:#ECF0F1;height:20px;border-radius:3px;">
                            {contrib_bar}
                        </div>
                        <span>{contrib:.1%}</span>
                    </td>
                </tr>
                """
            contribution_html = f"""
            <div class="section">
                <h2>根因贡献度分解</h2>
                <p style="color:#7F8C8D;font-size:13px;margin-bottom:15px;">
                    当多根因同时异常时，计算各根因对观测异常的贡献比例（基于因果路径权重与后验概率归一化）
                </p>
                <div class="contribution-chart">
                    {contribution_svg}
                </div>
                <table style="margin-top:20px;">
                    <thead>
                        <tr>
                            <th>排名</th>
                            <th>根因节点</th>
                            <th>贡献比例</th>
                        </tr>
                    </thead>
                    <tbody>
                        {contrib_rows}
                    </tbody>
                </table>
            </div>
            """

        html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{title}</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', Arial, sans-serif;
            background: #F5F7FA;
            color: #2C3E50;
            padding: 20px;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
        }}
        .header {{
            background: linear-gradient(135deg, #667EEA 0%, #764BA2 100%);
            color: white;
            padding: 30px;
            border-radius: 12px;
            margin-bottom: 20px;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }}
        .header h1 {{
            font-size: 28px;
            margin-bottom: 10px;
        }}
        .header p {{
            font-size: 14px;
            opacity: 0.9;
        }}
        .section {{
            background: white;
            border-radius: 12px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        }}
        .section h2 {{
            font-size: 18px;
            color: #2C3E50;
            margin-bottom: 15px;
            padding-bottom: 10px;
            border-bottom: 2px solid #ECF0F1;
        }}
        .dag-container {{
            text-align: center;
            overflow-x: auto;
        }}
        .dag-container svg {{
            max-width: 100%;
            height: auto;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
        }}
        th, td {{
            padding: 12px 15px;
            text-align: left;
            border-bottom: 1px solid #ECF0F1;
        }}
        th {{
            background: #F8F9FA;
            font-weight: 600;
            color: #2C3E50;
        }}
        tr:hover {{
            background: #F8F9FA;
        }}
        .legend {{
            display: flex;
            justify-content: center;
            gap: 30px;
            margin-top: 15px;
            padding: 15px;
            background: #F8F9FA;
            border-radius: 8px;
        }}
        .legend-item {{
            display: flex;
            align-items: center;
            gap: 8px;
        }}
        .legend-color {{
            width: 20px;
            height: 20px;
            border-radius: 50%;
        }}
        .contribution-chart {{
            text-align: center;
            overflow-x: auto;
        }}
        .contribution-chart svg {{
            max-width: 100%;
            height: auto;
        }}
        .footer {{
            text-align: center;
            color: #7F8C8D;
            font-size: 12px;
            margin-top: 20px;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{title}</h1>
            <p>基于贝叶斯网络的质控异常根因追溯分析</p>
        </div>

        <div class="section">
            <h2>因果追溯图</h2>
            <div class="dag-container">
                {svg_str}
            </div>
            <div class="legend">
                <div class="legend-item">
                    <div class="legend-color" style="background:#E74C3C;"></div>
                    <span>根因节点</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background:#F39C12;"></div>
                    <span>中间变量</span>
                </div>
                <div class="legend-item">
                    <div class="legend-color" style="background:#27AE60;"></div>
                    <span>观测指标</span>
                </div>
            </div>
        </div>

        {ranking_html}

        {contribution_html}

        <div class="footer">
            <p>质控异常贝叶斯因果追溯引擎 | QC Bayesian Root Cause Engine</p>
        </div>
    </div>
</body>
</html>"""
        return html


def visualize_dag(dag: QCIndicatorDAG,
                  output_path: str,
                  posterior_probs: Optional[Dict[str, float]] = None,
                  node_states: Optional[Dict[str, str]] = None,
                  title: str = "质控异常贝叶斯根因追溯",
                  inference_result: Optional[InferenceResult] = None) -> None:
    """
    便捷函数：生成DAG可视化HTML

    Args:
        dag: 因果DAG
        output_path: 输出路径
        posterior_probs: 后验概率
        node_states: 节点状态
        title: 标题
        inference_result: 贝叶斯推断结果（用于贡献度分解）
    """
    visualizer = DAGVisualizer(dag)
    visualizer.generate_html(output_path, posterior_probs, node_states, title, inference_result)
