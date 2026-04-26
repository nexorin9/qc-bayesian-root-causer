#!/usr/bin/env python3
"""
API模块单元测试
测试Flask REST API的各个端点
"""

import json
import pytest
import sys
import os

# 确保src在路径中
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.api import app, parse_dag_config, generate_openapi_spec


@pytest.fixture
def client():
    """创建测试客户端"""
    app.config['TESTING'] = True
    with app.test_client() as client:
        yield client


@pytest.fixture
def sample_dag_config():
    """示例DAG配置"""
    return {
        'nodes': [
            {
                'id': 'hand_hygiene',
                'type': 'root_cause',
                'description': '手卫生依从性',
                'states': ['HIGH', 'MEDIUM', 'LOW']
            },
            {
                'id': 'cross_infection',
                'type': 'intermediate',
                'description': '交叉感染率',
                'states': ['HIGH', 'MEDIUM', 'LOW']
            },
            {
                'id': 'infection_rate',
                'type': 'observable',
                'description': '院感发生率',
                'states': ['HIGH', 'MEDIUM', 'LOW']
            }
        ],
        'edges': [
            {'from': 'hand_hygiene', 'to': 'cross_infection'},
            {'from': 'cross_infection', 'to': 'infection_rate'}
        ]
    }


@pytest.fixture
def sample_csv_data():
    """示例CSV数据"""
    return """hand_hygiene,cross_infection,infection_rate
HIGH,HIGH,HIGH
MEDIUM,MEDIUM,MEDIUM
LOW,LOW,LOW
HIGH,MEDIUM,HIGH
MEDIUM,HIGH,MEDIUM"""


class TestHealthEndpoint:
    """健康检查端点测试"""

    def test_health_returns_ok(self, client):
        """测试健康检查端点返回正常状态"""
        response = client.get('/health')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['status'] == 'ok'
        assert data['service'] == 'qc-bayesian-root-causer-api'


class TestInferEndpoint:
    """推断端点测试"""

    def test_infer_missing_body(self, client):
        """测试空请求体返回错误"""
        response = client.post('/infer', content_type='application/json')
        assert response.status_code == 400

    def test_infer_missing_dag_config(self, client):
        """测试缺少dag_config返回错误"""
        response = client.post('/infer',
                               data=json.dumps({'anomaly': {'x': 'HIGH'}}),
                               content_type='application/json')
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'dag_config' in data['error']

    def test_infer_missing_anomaly(self, client, sample_dag_config):
        """测试缺少anomaly返回错误"""
        response = client.post('/infer',
                               data=json.dumps({'dag_config': sample_dag_config}),
                               content_type='application/json')
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False
        assert 'anomaly' in data['error']

    def test_infer_invalid_node_type(self, client):
        """测试无效节点类型返回错误"""
        dag_config = {
            'nodes': [
                {'id': 'test', 'type': 'invalid_type'}
            ],
            'edges': []
        }
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': dag_config,
                                   'anomaly': {'test': 'HIGH'}
                               }),
                               content_type='application/json')
        assert response.status_code == 400
        data = json.loads(response.data)
        assert data['success'] is False

    def test_infer_success_simple(self, client, sample_dag_config):
        """测试基本推断成功"""
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': sample_dag_config,
                                   'anomaly': {'infection_rate': 'HIGH'}
                               }),
                               content_type='application/json')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert 'data' in data
        assert 'summary' in data['data']
        assert 'root_causes' in data['data']
        assert 'meta' in data
        assert data['meta']['dag_nodes'] == 3
        assert data['meta']['dag_edges'] == 2

    def test_infer_success_with_data(self, client, sample_dag_config, sample_csv_data):
        """测试带数据的推断成功"""
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': sample_dag_config,
                                   'data': sample_csv_data,
                                   'data_format': 'csv',
                                   'anomaly': {'infection_rate': 'HIGH'}
                               }),
                               content_type='application/json')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert len(data['data']['root_causes']) > 0

    def test_infer_belief_propagation(self, client, sample_dag_config):
        """测试使用Belief Propagation算法"""
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': sample_dag_config,
                                   'anomaly': {'infection_rate': 'HIGH'},
                                   'algorithm': 'belief_propagation'
                               }),
                               content_type='application/json')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert data['meta']['algorithm'] == 'belief_propagation'

    def test_infer_result_has_root_causes(self, client, sample_dag_config):
        """测试推断结果包含根因排名"""
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': sample_dag_config,
                                   'anomaly': {'infection_rate': 'HIGH'}
                               }),
                               content_type='application/json')
        data = json.loads(response.data)
        root_causes = data['data']['root_causes']
        assert len(root_causes) > 0
        # 检查根因结构
        rc = root_causes[0]
        assert 'rank' in rc
        assert 'node_id' in rc
        assert 'probability' in rc
        assert 'most_likely_state' in rc
        assert 'is_anomaly' in rc

    def test_infer_invalid_algorithm(self, client, sample_dag_config):
        """测试无效算法返回错误"""
        response = client.post('/infer',
                               data=json.dumps({
                                   'dag_config': sample_dag_config,
                                   'anomaly': {'infection_rate': 'HIGH'},
                                   'algorithm': 'invalid_algo'
                               }),
                               content_type='application/json')
        # 应返回500（算法不支持会抛出异常）
        assert response.status_code == 500


class TestDAGValidateEndpoint:
    """DAG验证端点测试"""

    def test_validate_valid_dag(self, client, sample_dag_config):
        """测试验证有效DAG"""
        response = client.post('/dag/validate',
                              data=json.dumps({'dag_config': sample_dag_config}),
                              content_type='application/json')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['success'] is True
        assert data['valid'] is True
        assert data['errors'] == []
        assert data['summary']['nodes'] == 3
        assert data['summary']['edges'] == 2

    def test_validate_missing_dag_config(self, client):
        """测试验证缺少dag_config"""
        response = client.post('/dag/validate',
                              data=json.dumps({}),
                              content_type='application/json')
        assert response.status_code == 400

    def test_validate_empty_nodes(self, client):
        """测试验证空节点DAG"""
        dag_config = {'nodes': [], 'edges': []}
        response = client.post('/dag/validate',
                              data=json.dumps({'dag_config': dag_config}),
                              content_type='application/json')
        assert response.status_code == 200
        data = json.loads(response.data)
        # 空DAG应被标记为无效
        assert data['valid'] is False
        assert len(data['errors']) > 0


class TestOpenAPISpec:
    """OpenAPI规范测试"""

    def test_openapi_endpoint(self, client):
        """测试OpenAPI规范端点"""
        response = client.get('/openapi.yaml')
        assert response.status_code == 200
        data = json.loads(response.data)
        assert data['openapi'] == '3.0.3'
        assert 'paths' in data
        assert '/infer' in data['paths']
        assert '/health' in data['paths']
        assert '/dag/validate' in data['paths']

    def test_openapi_spec_structure(self):
        """测试OpenAPI规范结构完整性"""
        spec = generate_openapi_spec()
        assert 'openapi' in spec
        assert 'info' in spec
        assert 'paths' in spec
        assert 'components' in spec
        assert 'schemas' in spec['components']
        assert 'InferRequest' in spec['components']['schemas']
        assert 'InferResponse' in spec['components']['schemas']


class TestParseDAGConfig:
    """DAG配置解析测试"""

    def test_parse_valid_config(self, sample_dag_config):
        """测试解析有效配置"""
        dag = parse_dag_config(sample_dag_config)
        assert len(dag.graph.nodes()) == 3
        assert len(dag.graph.edges()) == 2
        assert dag.get_root_cause_nodes() == ['hand_hygiene']
        assert dag.get_observable_nodes() == ['infection_rate']

    def test_parse_missing_node_id(self):
        """测试解析缺少节点ID的配置"""
        dag_config = {
            'nodes': [
                {'type': 'root_cause'}
            ],
            'edges': []
        }
        with pytest.raises(Exception):
            parse_dag_config(dag_config)

    def test_parse_node_without_type(self):
        """测试解析无类型节点（应使用默认值）"""
        dag_config = {
            'nodes': [
                {'id': 'test_node'}
            ],
            'edges': []
        }
        dag = parse_dag_config(dag_config)
        assert 'test_node' in dag.graph.nodes()
