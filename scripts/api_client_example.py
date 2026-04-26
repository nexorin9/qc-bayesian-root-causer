#!/usr/bin/env python3
"""
API 客户端示例
演示如何调用质控异常贝叶斯因果追溯引擎的 REST API

依赖: requests (pip install requests)
用法:
    1. 先启动 API 服务: python -m src.api --port 5000
    2. 再运行本脚本: python scripts/api_client_example.py
"""

import json
import sys
import time
from pathlib import Path

# 尝试导入 requests，若未安装则给出友好提示
try:
    import requests
except ImportError:
    print("[ERROR] 请先安装 requests: pip install requests")
    sys.exit(1)

# API 基础地址
BASE_URL = "http://localhost:5000"

# 示例 DAG 配置（院感因果链）
EXAMPLE_DAG_CONFIG = {
    "nodes": [
        {"id": "hand_hygiene_compliance", "type": "root_cause", "description": "手卫生依从性", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "catheter_usage_rate", "type": "root_cause", "description": "导管使用率", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "antibiotic_prophylaxis_ratio", "type": "root_cause", "description": "抗生素预防性使用比例", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "isolation_compliance", "type": "root_cause", "description": "隔离依从性", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "environmental_disinfection", "type": "root_cause", "description": "环境消毒质量", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "cross_infection_rate", "type": "intermediate", "description": "交叉感染率", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "catheter_associated_infection", "type": "intermediate", "description": "导管相关感染率", "states": ["HIGH", "NORMAL", "LOW"]},
        {"id": "infection_rate", "type": "observable", "description": "院感发生率", "states": ["HIGH", "NORMAL", "LOW"]},
    ],
    "edges": [
        {"from": "hand_hygiene_compliance", "to": "cross_infection_rate", "weight": 1.0},
        {"from": "isolation_compliance", "to": "cross_infection_rate", "weight": 0.8},
        {"from": "environmental_disinfection", "to": "cross_infection_rate", "weight": 0.7},
        {"from": "catheter_usage_rate", "to": "catheter_associated_infection", "weight": 1.0},
        {"from": "cross_infection_rate", "to": "infection_rate", "weight": 1.0},
        {"from": "catheter_associated_infection", "to": "infection_rate", "weight": 1.0},
        {"from": "antibiotic_prophylaxis_ratio", "to": "infection_rate", "weight": 0.6},
    ]
}

# 简短 CSV 示例数据（内联，无需外部文件）
EXAMPLE_CSV_DATA = """hand_hygiene_compliance,catheter_usage_rate,antibiotic_prophylaxis_ratio,isolation_compliance,environmental_disinfection,cross_infection_rate,catheter_associated_infection,infection_rate
HIGH,NORMAL,NORMAL,NORMAL,HIGH,NORMAL,NORMAL,NORMAL
NORMAL,HIGH,NORMAL,NORMAL,NORMAL,NORMAL,NORMAL,NORMAL
LOW,HIGH,HIGH,LOW,LOW,HIGH,HIGH,HIGH
NORMAL,NORMAL,HIGH,NORMAL,NORMAL,HIGH,NORMAL,NORMAL
HIGH,NORMAL,LOW,HIGH,HIGH,NORMAL,NORMAL,NORMAL
NORMAL,HIGH,NORMAL,HIGH,NORMAL,NORMAL,NORMAL,NORMAL
LOW,LOW,HIGH,LOW,LOW,HIGH,HIGH,HIGH
NORMAL,NORMAL,NORMAL,NORMAL,HIGH,NORMAL,NORMAL,NORMAL
HIGH,HIGH,LOW,NORMAL,LOW,NORMAL,HIGH,NORMAL
NORMAL,NORMAL,HIGH,NORMAL,NORMAL,HIGH,NORMAL,HIGH"""


def check_server_ready(max_retries: int = 10, delay: float = 1.0) -> bool:
    """检查 API 服务是否就绪"""
    for i in range(max_retries):
        try:
            resp = requests.get(f"{BASE_URL}/health", timeout=2)
            if resp.status_code == 200:
                print(f"[OK] API 服务已就绪 ({resp.json()})")
                return True
        except requests.exceptions.ConnectionError:
            pass
        except requests.exceptions.Timeout:
            pass
        if i < max_retries - 1:
            print(f"[WARN] 等待 API 服务启动... ({i+1}/{max_retries})")
            time.sleep(delay)
    print("[ERROR] API 服务未响应，请确保已启动: python -m src.api --port 5000")
    return False


def demo_health_check() -> None:
    """演示健康检查接口"""
    print("\n=== 健康检查 ===")
    resp = requests.get(f"{BASE_URL}/health")
    print(f"状态码: {resp.status_code}")
    print(f"响应: {json.dumps(resp.json(), ensure_ascii=False, indent=2)}")


def demo_dag_validate() -> None:
    """演示 DAG 配置验证接口"""
    print("\n=== DAG 配置验证 ===")
    payload = {"dag_config": EXAMPLE_DAG_CONFIG}
    resp = requests.post(f"{BASE_URL}/dag/validate", json=payload)
    print(f"状态码: {resp.status_code}")
    result = resp.json()
    if result.get("success"):
        print(f"验证通过: {result['summary']['nodes']} 节点, {result['summary']['edges']} 条边")
        print(f"根因节点: {result['summary']['root_causes']}")
        print(f"观测节点: {result['summary']['observables']}")
    else:
        print(f"验证失败: {result.get('error')}")


def demo_infer_with_inline_data() -> None:
    """使用内联 CSV 数据演示推断接口"""
    print("\n=== 推断（内联 CSV 数据）===")
    payload = {
        "dag_config": EXAMPLE_DAG_CONFIG,
        "data": EXAMPLE_CSV_DATA,
        "data_format": "csv",
        "anomaly": {"infection_rate": "HIGH"},
        "algorithm": "variable_elimination"
    }
    resp = requests.post(f"{BASE_URL}/infer", json=payload, timeout=30)
    print(f"状态码: {resp.status_code}")
    result = resp.json()
    if result.get("success"):
        data = result["data"]
        summary = data.get("summary", {})
        print(f"总候选根因: {summary.get('total_candidates', 'N/A')}")
        print(f"观测证据: {summary.get('observed_evidence', {})}")
        print("\n根因排名:")
        for rc in data.get("root_causes", []):
            print(f"  #{rc['rank']} {rc['node_id']} ({rc['description']}) "
                  f"- 状态={rc['most_likely_state']} "
                  f"- 概率={rc['probability_pct']} "
                  f"- 异常={'是' if rc['is_anomaly'] else '否'}")
        print(f"\nMeta: 节点={result['meta']['dag_nodes']}, "
              f"边={result['meta']['dag_edges']}, "
              f"算法={result['meta']['algorithm']}")
    else:
        print(f"推断失败: {result.get('error')}")


def demo_infer_with_external_file() -> None:
    """使用外部 CSV 文件演示推断接口"""
    print("\n=== 推断（外部 CSV 文件）===")
    csv_path = Path(__file__).parent.parent / "data" / "infection_synthetic.csv"
    if not csv_path.exists():
        print(f"[SKIP] 示例文件不存在: {csv_path}")
        return

    with open(csv_path, "r", encoding="utf-8") as f:
        csv_content = f.read()

    payload = {
        "dag_config": EXAMPLE_DAG_CONFIG,
        "data": csv_content,
        "data_format": "csv",
        "anomaly": {"infection_rate": "HIGH"},
        "algorithm": "variable_elimination"
    }
    print(f"发送请求 (CSV {len(csv_content)} 字符)...")
    resp = requests.post(f"{BASE_URL}/infer", json=payload, timeout=60)
    print(f"状态码: {resp.status_code}")
    result = resp.json()
    if result.get("success"):
        data = result["data"]
        print(f"推断成功: {len(data.get('root_causes', []))} 个根因候选")
        top3 = data.get("root_causes", [])[:3]
        print("TOP3 根因:")
        for rc in top3:
            print(f"  #{rc['rank']} {rc['node_id']} - {rc['probability_pct']} ({rc['most_likely_state']})")
    else:
        print(f"推断失败: {result.get('error')}")


def demo_infer_belief_propagation() -> None:
    """使用 Belief Propagation 算法演示推断"""
    print("\n=== 推断（Belief Propagation 算法）===")
    payload = {
        "dag_config": EXAMPLE_DAG_CONFIG,
        "data": EXAMPLE_CSV_DATA,
        "data_format": "csv",
        "anomaly": {"infection_rate": "HIGH"},
        "algorithm": "belief_propagation"
    }
    resp = requests.post(f"{BASE_URL}/infer", json=payload, timeout=30)
    print(f"状态码: {resp.status_code}")
    result = resp.json()
    if result.get("success"):
        data = result["data"]
        print(f"算法: {result['meta']['algorithm']}")
        print("TOP3 根因:")
        for rc in data.get("root_causes", [])[:3]:
            print(f"  #{rc['rank']} {rc['node_id']} - {rc['probability_pct']}")
    else:
        print(f"推断失败: {result.get('error')}")


def demo_infer_no_data() -> None:
    """无外部数据（使用合成数据）演示"""
    print("\n=== 推断（无数据，自动合成）===")
    payload = {
        "dag_config": EXAMPLE_DAG_CONFIG,
        "data": "",  # 空数据，服务端自动生成合成数据
        "anomaly": {"infection_rate": "HIGH"},
        "algorithm": "variable_elimination"
    }
    resp = requests.post(f"{BASE_URL}/infer", json=payload, timeout=30)
    print(f"状态码: {resp.status_code}")
    result = resp.json()
    if result.get("success"):
        print("合成数据推断成功")
        for rc in result["data"].get("root_causes", [])[:3]:
            print(f"  #{rc['rank']} {rc['node_id']} - {rc['probability_pct']}")
    else:
        print(f"失败: {result.get('error')}")


def demo_openapi_spec() -> None:
    """获取 OpenAPI 规范"""
    print("\n=== OpenAPI 规范 ===")
    resp = requests.get(f"{BASE_URL}/openapi.yaml")
    print(f"状态码: {resp.status_code}")
    if resp.status_code == 200:
        # Flask 返回 JSON，OpenAPI 实为 YAML 但通过 jsonify 返回
        spec = resp.json()
        print(f"标题: {spec.get('info', {}).get('title', 'N/A')}")
        print(f"版本: {spec.get('info', {}).get('version', 'N/A')}")
        print(f"路径数: {len(spec.get('paths', {}))}")


def main():
    print("=" * 60)
    print("质控异常贝叶斯因果追溯引擎 - API 客户端示例")
    print("=" * 60)

    if not check_server_ready():
        sys.exit(1)

    demo_health_check()
    demo_openapi_spec()
    demo_dag_validate()
    demo_infer_no_data()
    demo_infer_with_inline_data()
    demo_infer_with_external_file()
    demo_infer_belief_propagation()

    print("\n" + "=" * 60)
    print("所有示例演示完成！")
    print("=" * 60)


if __name__ == "__main__":
    main()
