#!/usr/bin/env python3
"""
Flask REST API 模块
提供贝叶斯因果推断的 RESTful 接口
"""

import io
import yaml
from typing import Dict, Any

from flask import Flask, request, jsonify, Response

from src.dag_model import QCIndicatorDAG, NodeType, DAGLoadError, DAGValidationError
from src.cpd_builder import CPDBuilder, CPDBuilderError
from src.inference_engine import (
    BayesianInferenceEngine,
    AlgorithmType,
    InferenceError
)
from src.root_cause_ranker import RootCauseRanker


app = Flask(__name__)

# 全局存储（生产环境应使用数据库或缓存）
_model_cache: Dict[str, Any] = {}


class APIError(Exception):
    """API异常"""
    def __init__(self, message: str, status_code: int = 400):
        self.message = message
        self.status_code = status_code
        super().__init__(message)


def parse_dag_config(dag_config: Dict[str, Any]) -> QCIndicatorDAG:
    """
    解析DAG配置，支持多种输入格式

    Args:
        dag_config: DAG配置字典

    Returns:
        QCIndicatorDAG对象
    """
    dag = QCIndicatorDAG()

    # 加载节点
    nodes = dag_config.get('nodes', [])
    for node_def in nodes:
        node_id = node_def.get('id')
        if not node_id:
            raise APIError("节点缺少ID字段", 400)

        node_type_str = node_def.get('type', 'intermediate')
        try:
            node_type = NodeType(node_type_str)
        except ValueError:
            raise APIError(f"无效的节点类型: {node_type_str}", 400)

        dag.add_node(
            node_id=node_id,
            node_type=node_type,
            description=node_def.get('description', ''),
            states=node_def.get('states'),
        )

    # 加载边
    edges = dag_config.get('edges', [])
    for edge_def in edges:
        from_node = edge_def.get('from')
        to_node = edge_def.get('to')
        if not from_node or not to_node:
            raise APIError("边缺少from或to定义", 400)

        dag.add_edge(
            from_node=from_node,
            to_node=to_node,
            weight=edge_def.get('weight', 1.0),
            description=edge_def.get('description', ''),
        )

    return dag


def parse_data(data_content: str, data_format: str = 'csv'):
    """
    解析数据内容

    Args:
        data_content: 数据内容字符串
        data_format: 数据格式（csv, json）

    Returns:
        pandas DataFrame
    """
    import pandas as pd

    if data_format == 'csv':
        return pd.read_csv(io.StringIO(data_content))
    elif data_format == 'json':
        return pd.read_json(io.StringIO(data_content))
    else:
        raise APIError(f"不支持的数据格式: {data_format}", 400)


def run_inference_from_request(
    dag: QCIndicatorDAG,
    data,
    evidence: Dict[str, str],
    algorithm: str = 'variable_elimination'
) -> Dict[str, Any]:
    """
    执行推断的核心逻辑

    Args:
        dag: 因果DAG
        data: DataFrame数据
        evidence: 证据字典
        algorithm: 推断算法

    Returns:
        推断结果字典
    """
    # 构建CPD
    cpd_builder = CPDBuilder(dag)
    cpds = cpd_builder.build_all_cpds(data, method='discrete')

    # 构建推断引擎
    algo_type = AlgorithmType(algorithm) if algorithm else AlgorithmType.VARIABLE_ELIMINATION
    engine = BayesianInferenceEngine(dag, cpds)

    # 执行推断
    result = engine.infer(
        evidence=evidence,
        query_nodes=dag.get_root_cause_nodes(),
        algorithm=algo_type
    )

    # 根因排名
    ranker = RootCauseRanker(dag=dag)
    root_causes = ranker.rank(result)
    structured = ranker.generate_structured_output(root_causes, evidence)

    return structured


@app.route('/infer', methods=['POST'])
def infer() -> Response:
    """
    POST /infer
    执行贝叶斯因果推断

    请求体 (JSON):
    {
        "dag_config": { ... },      // DAG配置对象（见下方）
        "data": "...",               // CSV数据内容字符串
        "data_format": "csv",         // 数据格式（csv或json）
        "anomaly": {                 // 异常/证据节点配置
            "infection_rate": "HIGH"
        },
        "algorithm": "variable_elimination"  // 可选：variable_elimination 或 belief_propagation
    }

    DAG配置格式:
    {
        "nodes": [
            {"id": "hand_hygiene", "type": "root_cause", "description": "手卫生依从性", "states": ["HIGH", "MEDIUM", "LOW"]},
            ...
        ],
        "edges": [
            {"from": "hand_hygiene", "to": "cross_infection", "weight": 1.0},
            ...
        ]
    }

    响应 (JSON):
    {
        "success": true,
        "data": {
            "summary": { ... },
            "root_causes": [ ... ]
        }
    }
    """
    try:
        body = request.get_json(silent=True)
        if not body:
            return jsonify({'success': False, 'error': '请求体不能为空'}), 400

        # 解析DAG配置
        dag_config = body.get('dag_config')
        if not dag_config:
            return jsonify({'success': False, 'error': 'dag_config 不能为空'}), 400

        dag = parse_dag_config(dag_config)

        # 解析数据
        data_content = body.get('data', '')
        data_format = body.get('data_format', 'csv')

        if not data_content:
            # 无数据时生成合成数据（均匀分布），确保CPD可构建
            import pandas as pd
            node_ids = list(dag.graph.nodes())
            node_infos = {nid: dag.get_node_info(nid) for nid in node_ids}
            n_samples = 30
            records = []
            for i in range(n_samples):
                record = {}
                for nid, info in node_infos.items():
                    states = info['states']
                    record[nid] = states[i % len(states)]
                records.append(record)
            data = pd.DataFrame(records)
        else:
            data = parse_data(data_content, data_format)

        # 解析异常证据
        anomaly = body.get('anomaly', {})
        if not anomaly:
            return jsonify({'success': False, 'error': 'anomaly 不能为空'}), 400

        # 推断算法
        algorithm = body.get('algorithm', 'variable_elimination')

        # 执行推断
        result = run_inference_from_request(dag, data, anomaly, algorithm)

        return jsonify({
            'success': True,
            'data': result,
            'meta': {
                'dag_nodes': len(dag.graph.nodes()),
                'dag_edges': len(dag.graph.edges()),
                'root_cause_count': len(dag.get_root_cause_nodes()),
                'algorithm': algorithm
            }
        })

    except APIError as e:
        return jsonify({'success': False, 'error': e.message}), e.status_code
    except DAGLoadError as e:
        return jsonify({'success': False, 'error': f'DAG加载失败: {str(e)}'}), 400
    except DAGValidationError as e:
        return jsonify({'success': False, 'error': f'DAG验证失败: {str(e)}'}), 400
    except CPDBuilderError as e:
        return jsonify({'success': False, 'error': f'CPD构建失败: {str(e)}'}), 400
    except InferenceError as e:
        return jsonify({'success': False, 'error': f'推断失败: {str(e)}'}), 500
    except Exception as e:
        return jsonify({'success': False, 'error': f'服务器内部错误: {str(e)}'}), 500


@app.route('/health', methods=['GET'])
def health() -> Response:
    """健康检查端点"""
    return jsonify({
        'status': 'ok',
        'service': 'qc-bayesian-root-causer-api'
    })


@app.route('/dag/validate', methods=['POST'])
def validate_dag() -> Response:
    """
    POST /dag/validate
    验证DAG配置是否有效

    请求体:
    {
        "dag_config": { ... }
    }
    """
    try:
        body = request.get_json(silent=True)
        if not body:
            return jsonify({'success': False, 'error': '请求体不能为空'}), 400

        dag_config = body.get('dag_config')
        if not dag_config:
            return jsonify({'success': False, 'error': 'dag_config 不能为空'}), 400

        dag = parse_dag_config(dag_config)
        is_valid, errors = dag.validate()

        return jsonify({
            'success': True,
            'valid': is_valid,
            'errors': errors,
            'summary': {
                'nodes': len(dag.graph.nodes()),
                'edges': len(dag.graph.edges()),
                'root_causes': dag.get_root_cause_nodes(),
                'observables': dag.get_observable_nodes()
            }
        })

    except APIError as e:
        return jsonify({'success': False, 'error': e.message}), e.status_code
    except Exception as e:
        return jsonify({'success': False, 'error': f'验证失败: {str(e)}'}), 500


def create_app() -> Flask:
    """创建并配置Flask应用"""
    app.config['JSON_AS_ASCII'] = False
    app.config['JSON_SORT_KEYS'] = False
    return app


def generate_openapi_spec() -> Dict[str, Any]:
    """
    生成 OpenAPI 3.0 规范文档

    Returns:
        OpenAPI规范字典
    """
    return {
        'openapi': '3.0.3',
        'info': {
            'title': '质控异常贝叶斯因果追溯引擎 API',
            'description': '用贝叶斯网络对院感/质控指标异常进行根因追溯的 RESTful 接口',
            'version': '1.0.0'
        },
        'servers': [
            {'url': 'http://localhost:5000', 'description': '本地开发服务器'}
        ],
        'paths': {
            '/infer': {
                'post': {
                    'summary': '执行贝叶斯因果推断',
                    'operationId': 'runInference',
                    'requestBody': {
                        'required': True,
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': '#/components/schemas/InferRequest'
                                },
                                'example': {
                                    'dag_config': {
                                        'nodes': [
                                            {'id': 'hand_hygiene', 'type': 'root_cause', 'description': '手卫生依从性', 'states': ['HIGH', 'MEDIUM', 'LOW']},
                                            {'id': 'infection_rate', 'type': 'observable', 'description': '院感发生率', 'states': ['HIGH', 'MEDIUM', 'LOW']}
                                        ],
                                        'edges': [
                                            {'from': 'hand_hygiene', 'to': 'infection_rate'}
                                        ]
                                    },
                                    'data': 'hand_hygiene,infection_rate\nHIGH,HIGH\nMEDIUM,MEDIUM\nLOW,LOW',
                                    'data_format': 'csv',
                                    'anomaly': {'infection_rate': 'HIGH'},
                                    'algorithm': 'variable_elimination'
                                }
                            }
                        }
                    },
                    'responses': {
                        '200': {
                            'description': '推断成功',
                            'content': {
                                'application/json': {
                                    'schema': {
                                        '$ref': '#/components/schemas/InferResponse'
                                    }
                                }
                            }
                        },
                        '400': {'description': '请求参数错误'},
                        '500': {'description': '服务器内部错误'}
                    }
                }
            },
            '/health': {
                'get': {
                    'summary': '健康检查',
                    'responses': {
                        '200': {
                            'description': '服务正常',
                            'content': {
                                'application/json': {
                                    'schema': {
                                        'type': 'object',
                                        'properties': {
                                            'status': {'type': 'string'},
                                            'service': {'type': 'string'}
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            },
            '/dag/validate': {
                'post': {
                    'summary': '验证DAG配置',
                    'requestBody': {
                        'required': True,
                        'content': {
                            'application/json': {
                                'schema': {
                                    '$ref': '#/components/schemas/DAGValidateRequest'
                                }
                            }
                        }
                    },
                    'responses': {
                        '200': {
                            'description': '验证结果',
                            'content': {
                                'application/json': {
                                    'schema': {
                                        '$ref': '#/components/schemas/DAGValidateResponse'
                                    }
                                }
                            }
                        }
                    }
                }
            }
        },
        'components': {
            'schemas': {
                'InferRequest': {
                    'type': 'object',
                    'required': ['dag_config', 'anomaly'],
                    'properties': {
                        'dag_config': {
                            'type': 'object',
                            'description': 'DAG配置对象',
                            'properties': {
                                'nodes': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'object',
                                        'properties': {
                                            'id': {'type': 'string'},
                                            'type': {'type': 'string', 'enum': ['root_cause', 'intermediate', 'observable']},
                                            'description': {'type': 'string'},
                                            'states': {'type': 'array', 'items': {'type': 'string'}}
                                        }
                                    }
                                },
                                'edges': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'object',
                                        'properties': {
                                            'from': {'type': 'string'},
                                            'to': {'type': 'string'},
                                            'weight': {'type': 'number'}
                                        }
                                    }
                                }
                            }
                        },
                        'data': {'type': 'string', 'description': 'CSV或JSON格式数据内容'},
                        'data_format': {'type': 'string', 'enum': ['csv', 'json'], 'default': 'csv'},
                        'anomaly': {
                            'type': 'object',
                            'description': '异常节点配置 {节点ID: 状态}',
                            'additionalProperties': {'type': 'string'}
                        },
                        'algorithm': {
                            'type': 'string',
                            'enum': ['variable_elimination', 'belief_propagation'],
                            'default': 'variable_elimination'
                        }
                    }
                },
                'InferResponse': {
                    'type': 'object',
                    'properties': {
                        'success': {'type': 'boolean'},
                        'data': {
                            'type': 'object',
                            'properties': {
                                'summary': {
                                    'type': 'object',
                                    'properties': {
                                        'total_candidates': {'type': 'integer'},
                                        'observed_evidence': {'type': 'object'},
                                        'top_anomaly_count': {'type': 'integer'}
                                    }
                                },
                                'root_causes': {
                                    'type': 'array',
                                    'items': {
                                        'type': 'object',
                                        'properties': {
                                            'rank': {'type': 'integer'},
                                            'node_id': {'type': 'string'},
                                            'description': {'type': 'string'},
                                            'most_likely_state': {'type': 'string'},
                                            'state_label': {'type': 'string'},
                                            'probability': {'type': 'number'},
                                            'probability_pct': {'type': 'string'},
                                            'is_anomaly': {'type': 'boolean'},
                                            'causal_path': {'type': 'array', 'items': {'type': 'string'}}
                                        }
                                    }
                                }
                            }
                        },
                        'meta': {
                            'type': 'object',
                            'properties': {
                                'dag_nodes': {'type': 'integer'},
                                'dag_edges': {'type': 'integer'},
                                'root_cause_count': {'type': 'integer'},
                                'algorithm': {'type': 'string'}
                            }
                        }
                    }
                },
                'DAGValidateRequest': {
                    'type': 'object',
                    'required': ['dag_config'],
                    'properties': {
                        'dag_config': {'$ref': '#/components/schemas/InferRequest/properties/dag_config'}
                    }
                },
                'DAGValidateResponse': {
                    'type': 'object',
                    'properties': {
                        'success': {'type': 'boolean'},
                        'valid': {'type': 'boolean'},
                        'errors': {'type': 'array', 'items': {'type': 'string'}},
                        'summary': {
                            'type': 'object',
                            'properties': {
                                'nodes': {'type': 'integer'},
                                'edges': {'type': 'integer'},
                                'root_causes': {'type': 'array', 'items': {'type': 'string'}},
                                'observables': {'type': 'array', 'items': {'type': 'string'}}
                            }
                        }
                    }
                }
            }
        }
    }


@app.route('/openapi.yaml', methods=['GET'])
def openapi_spec() -> Response:
    """返回 OpenAPI 3.0 规范文档"""
    spec = generate_openapi_spec()
    return jsonify(spec)


def save_openapi_spec(output_path: str = 'openapi.yaml') -> None:
    """将 OpenAPI 规范保存到文件"""
    spec = generate_openapi_spec()
    with open(output_path, 'w', encoding='utf-8') as f:
        yaml.dump(spec, f, allow_unicode=True, default_flow_style=False)
    print(f"[API] OpenAPI规范已保存到: {output_path}")


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description='质控异常贝叶斯因果追溯引擎 API 服务')
    parser.add_argument('--host', default='0.0.0.0', help='监听地址')
    parser.add_argument('--port', type=int, default=5000, help='监听端口')
    parser.add_argument('--debug', action='store_true', help='开启调试模式')
    parser.add_argument('--save-openapi', action='store_true', help='保存OpenAPI规范后退出')

    args = parser.parse_args()

    if args.save_openapi:
        save_openapi_spec()
    else:
        print(f"[API] 启动服务: http://{args.host}:{args.port}")
        print(f"[API] 文档: http://{args.host}:{args.port}/openapi.yaml")
        app.run(host=args.host, port=args.port, debug=args.debug)