#!/usr/bin/env python3
"""
预置DAG模板模块
提供多种质控场景的预定义因果DAG模板
用户可通过 --template 参数直接加载，无需编写YAML
"""

import sys
from pathlib import Path
from typing import Dict, Any

# 处理导入路径
_current_file = Path(__file__).resolve()
_src_dir = _current_file.parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))  # noqa: E402

from dag_model import QCIndicatorDAG, NodeType  # noqa: E402


# 全局模板注册表
_TEMPLATES: Dict[str, Dict[str, Any]] = {}


def _register_template(name: str, template_def: Dict[str, Any]) -> None:
    """注册模板到全局注册表"""
    _TEMPLATES[name] = template_def


def _init_templates() -> None:
    """初始化所有预置模板"""

    # ========== 模板1: 院感因果DAG ==========
    infection_template = {
        "name": "院感因果追溯DAG",
        "description": "医院感染指标异常根因追溯因果模型",
        "nodes": [
            {"id": "hand_hygiene_compliance", "type": "root_cause",
             "description": "手卫生依从率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "60-100", "dept_impact": "全院通用"}},
            {"id": "catheter_usage_rate", "type": "root_cause",
             "description": "导尿管使用率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "days/100 patient-days", "typical_range": "10-30", "dept_impact": "ICU/内科"}},
            {"id": "antibiotic_prophylaxis_ratio", "type": "root_cause",
             "description": "抗菌药物预防性使用比例", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "20-50", "dept_impact": "外科"}},
            {"id": "isolation_compliance", "type": "root_cause",
             "description": "接触隔离依从率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "70-95", "dept_impact": "传染科/ICU"}},
            {"id": "environmental_disinfection", "type": "root_cause",
             "description": "环境消毒达标率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "85-100", "dept_impact": "后勤/院感科"}},
            {"id": "cross_infection_rate", "type": "intermediate",
             "description": "交叉感染率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "1-5"}},
            {"id": "catheter_associated_infection", "type": "intermediate",
             "description": "导管相关感染率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "‰", "typical_range": "1-8"}},
            {"id": "infection_rate", "type": "observable",
             "description": "院感发生率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "0.5-3", "reportable": True}},
        ],
        "edges": [
            {"from": "hand_hygiene_compliance", "to": "cross_infection_rate", "weight": 0.85,
             "description": "手卫生不达标导致交叉感染风险升高"},
            {"from": "catheter_usage_rate", "to": "catheter_associated_infection", "weight": 0.75,
             "description": "导尿管使用率升高导致导管相关感染增多"},
            {"from": "antibiotic_prophylaxis_ratio", "to": "cross_infection_rate", "weight": 0.60,
             "description": "预防性用药比例高导致耐药菌筛选和交叉感染"},
            {"from": "isolation_compliance", "to": "cross_infection_rate", "weight": 0.70,
             "description": "隔离依从性差导致交叉感染风险升高"},
            {"from": "environmental_disinfection", "to": "cross_infection_rate", "weight": 0.65,
             "description": "环境消毒不达标导致环境病原体积聚"},
            {"from": "cross_infection_rate", "to": "infection_rate", "weight": 0.90,
             "description": "交叉感染率升高导致院感发生率升高"},
            {"from": "catheter_associated_infection", "to": "infection_rate", "weight": 0.80,
             "description": "导管相关感染增多导致院感发生率升高"},
        ]
    }
    _register_template("infection", infection_template)

    # ========== 模板2: 手术并发症因果DAG ==========
    surgery_template = {
        "name": "手术并发症因果追溯DAG",
        "description": "手术后并发症根因追溯因果模型",
        "nodes": [
            {"id": "surgeon_experience", "type": "root_cause",
             "description": "主刀手术经验年限", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "years", "typical_range": "5-30", "level_impact": "手术分级"}},
            {"id": "anesthesia_risk_score", "type": "root_cause",
             "description": "麻醉风险评分(ASA)", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "ASA-I~V", "typical_range": "I-III", "dept_impact": "麻醉科"}},
            {"id": "operation_duration", "type": "root_cause",
             "description": "手术持续时间", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "hours", "typical_range": "1-8", "dept_impact": "手术室"}},
            {"id": "wound_care_compliance", "type": "root_cause",
             "description": "术后换药依从率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "90-100", "dept_impact": "外科/病房"}},
            {"id": "antibiotic_use_protocol", "type": "root_cause",
             "description": "围手术期抗生素使用规范度", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "compliance_score", "typical_range": "80-100", "dept_impact": "外科/药剂科"}},
            {"id": "postoperative_infection", "type": "intermediate",
             "description": "术后感染发生", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "case/100 operations", "typical_range": "1-5"}},
            {"id": "intraoperative_complication", "type": "intermediate",
             "description": "术中并发症发生", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "case/100 operations", "typical_range": "0.5-3"}},
            {"id": "complication_rate", "type": "observable",
             "description": "手术并发症发生率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "2-10", "reportable": True}},
        ],
        "edges": [
            {"from": "surgeon_experience", "to": "intraoperative_complication", "weight": 0.80,
             "description": "主刀经验不足导致术中操作失误增多"},
            {"from": "anesthesia_risk_score", "to": "intraoperative_complication", "weight": 0.85,
             "description": "ASA分级高导致麻醉风险和术中并发症升高"},
            {"from": "operation_duration", "to": "postoperative_infection", "weight": 0.75,
             "description": "手术时间越长导致组织暴露时间增加和感染风险升高"},
            {"from": "wound_care_compliance", "to": "postoperative_infection", "weight": 0.70,
             "description": "换药依从性差导致切口感染风险升高"},
            {"from": "antibiotic_use_protocol", "to": "postoperative_infection", "weight": 0.65,
             "description": "抗生素使用不规范导致感染预防失效"},
            {"from": "intraoperative_complication", "to": "complication_rate", "weight": 0.90,
             "description": "术中并发症增多导致总体并发症发生率升高"},
            {"from": "postoperative_infection", "to": "complication_rate", "weight": 0.85,
             "description": "术后感染增多导致总体并发症发生率升高"},
        ]
    }
    _register_template("surgery", surgery_template)

    # ========== 模板3: 输血反应因果DAG ==========
    transfusion_template = {
        "name": "输血反应因果追溯DAG",
        "description": "输血不良反应根因追溯因果模型",
        "nodes": [
            {"id": "blood_type_match_accuracy", "type": "root_cause",
             "description": "血型匹配准确率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "99.9-100", "dept_impact": "输血科"}},
            {"id": "crossmatch_procedure", "type": "root_cause",
             "description": "交叉配血操作规范度", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "compliance_score", "typical_range": "95-100", "dept_impact": "输血科"}},
            {"id": "blood_storage_condition", "type": "root_cause",
             "description": "血液储存条件合规率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "98-100", "dept_impact": "输血科/后勤"}},
            {"id": "patient_allergy_history", "type": "root_cause",
             "description": "患者过敏史评估完整度", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "completeness %", "typical_range": "90-100", "dept_impact": "临床科室"}},
            {"id": "transfusion_monitoring", "type": "root_cause",
             "description": "输血过程监测到位率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "临床科室/护理部"}},
            {"id": "hemolytic_reaction_risk", "type": "intermediate",
             "description": "溶血反应风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-10"}},
            {"id": "allergic_reaction_risk", "type": "intermediate",
             "description": "过敏反应风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-10"}},
            {"id": "transfusion_reaction_rate", "type": "observable",
             "description": "输血反应发生率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "‰", "typical_range": "1-5", "reportable": True}},
        ],
        "edges": [
            {"from": "blood_type_match_accuracy", "to": "hemolytic_reaction_risk", "weight": 0.95,
             "description": "血型匹配错误直接导致溶血反应"},
            {"from": "crossmatch_procedure", "to": "hemolytic_reaction_risk", "weight": 0.80,
             "description": "交叉配血操作失误增加溶血风险"},
            {"from": "blood_storage_condition", "to": "hemolytic_reaction_risk", "weight": 0.70,
             "description": "储存不当导致血液成分破坏"},
            {"from": "patient_allergy_history", "to": "allergic_reaction_risk", "weight": 0.85,
             "description": "过敏史评估不完整导致过敏反应"},
            {"from": "transfusion_monitoring", "to": "allergic_reaction_risk", "weight": 0.75,
             "description": "监测不到位导致过敏反应发现延迟"},
            {"from": "transfusion_monitoring", "to": "hemolytic_reaction_risk", "weight": 0.60,
             "description": "监测不到位导致溶血反应发现延迟"},
            {"from": "hemolytic_reaction_risk", "to": "transfusion_reaction_rate", "weight": 0.90,
             "description": "溶血反应风险升高导致输血反应率升高"},
            {"from": "allergic_reaction_risk", "to": "transfusion_reaction_rate", "weight": 0.85,
             "description": "过敏反应风险升高导致输血反应率升高"},
        ]
    }
    _register_template("transfusion", transfusion_template)

    # ========== 模板4: 药品不良反应因果DAG ==========
    drug_reaction_template = {
        "name": "药品不良反应因果追溯DAG",
        "description": "药物不良反应根因追溯因果模型",
        "nodes": [
            {"id": "prescription_check_compliance", "type": "root_cause",
             "description": "处方审核执行率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "药剂科"}},
            {"id": "allergy_screening", "type": "root_cause",
             "description": "用药前过敏筛查率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "90-100", "dept_impact": "临床科室"}},
            {"id": "dosage_calculation_accuracy", "type": "root_cause",
             "description": "剂量计算准确率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "98-100", "dept_impact": "临床科室"}},
            {"id": "drug_interaction_check", "type": "root_cause",
             "description": "药物相互作用检查覆盖率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "药剂科"}},
            {"id": "renal_function_adaptation", "type": "root_cause",
             "description": "肾功能适应性调整率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "85-100", "dept_impact": "临床科室/药剂科"}},
            {"id": "adverse_drug_reaction_risk", "type": "intermediate",
             "description": "药物不良反应风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-20"}},
            {"id": "overdose_risk", "type": "intermediate",
             "description": "药物过量风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-10"}},
            {"id": "adr_incidence_rate", "type": "observable",
             "description": "药物不良反应发生率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "0.5-3", "reportable": True}},
        ],
        "edges": [
            {"from": "prescription_check_compliance", "to": "adverse_drug_reaction_risk", "weight": 0.85,
             "description": "处方审核不到位导致不良反应发现延迟"},
            {"from": "allergy_screening", "to": "adverse_drug_reaction_risk", "weight": 0.90,
             "description": "过敏筛查缺失导致过敏反应"},
            {"from": "dosage_calculation_accuracy", "to": "overdose_risk", "weight": 0.85,
             "description": "剂量计算错误导致药物过量"},
            {"from": "drug_interaction_check", "to": "adverse_drug_reaction_risk", "weight": 0.75,
             "description": "相互作用检查缺失导致不良相互作用"},
            {"from": "renal_function_adaptation", "to": "overdose_risk", "weight": 0.70,
             "description": "肾功能适应性调整不足导致药物蓄积"},
            {"from": "adverse_drug_reaction_risk", "to": "adr_incidence_rate", "weight": 0.90,
             "description": "药物不良反应风险升高导致ADR发生率升高"},
            {"from": "overdose_risk", "to": "adr_incidence_rate", "weight": 0.85,
             "description": "过量风险升高导致ADR发生率升高"},
        ]
    }
    _register_template("drug_reaction", drug_reaction_template)

    # ========== 模板5: 器械使用安全因果DAG ==========
    medical_device_template = {
        "name": "医疗器械使用安全因果追溯DAG",
        "description": "医疗器械相关不良事件根因追溯因果模型",
        "nodes": [
            {"id": "device_maintenance_compliance", "type": "root_cause",
             "description": "设备维护保养合规率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "医学工程部"}},
            {"id": "operator_training_rate", "type": "root_cause",
             "description": "操作人员培训覆盖率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "98-100", "dept_impact": "医学工程部/临床科室"}},
            {"id": "device_calibration_status", "type": "root_cause",
             "description": "设备校准状态合格率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "99-100", "dept_impact": "医学工程部"}},
            {"id": "usage_protocol_adherence", "type": "root_cause",
             "description": "使用操作规程依从率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "90-100", "dept_impact": "临床科室"}},
            {"id": "incident_reporting_compliance", "type": "root_cause",
             "description": "不良事件上报及时率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "医务部/质控部"}},
            {"id": "device_malfunction_risk", "type": "intermediate",
             "description": "设备故障风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-15"}},
            {"id": "operator_error_risk", "type": "intermediate",
             "description": "操作失误风险指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "risk_score", "typical_range": "0-15"}},
            {"id": "medical_device_adr_rate", "type": "observable",
             "description": "医疗器械相关不良事件发生率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "‰", "typical_range": "1-8", "reportable": True}},
        ],
        "edges": [
            {"from": "device_maintenance_compliance", "to": "device_malfunction_risk", "weight": 0.85,
             "description": "维护不到位增加设备故障风险"},
            {"from": "operator_training_rate", "to": "operator_error_risk", "weight": 0.80,
             "description": "培训不足增加操作失误风险"},
            {"from": "device_calibration_status", "to": "device_malfunction_risk", "weight": 0.75,
             "description": "校准不合格增加设备故障风险"},
            {"from": "usage_protocol_adherence", "to": "operator_error_risk", "weight": 0.85,
             "description": "操作规程依从性差增加操作失误"},
            {"from": "incident_reporting_compliance", "to": "device_malfunction_risk", "weight": 0.50,
             "description": "上报不及时导致同类问题重复发生"},
            {"from": "incident_reporting_compliance", "to": "operator_error_risk", "weight": 0.50,
             "description": "上报不及时导致同类失误重复发生"},
            {"from": "device_malfunction_risk", "to": "medical_device_adr_rate", "weight": 0.85,
             "description": "设备故障风险升高导致不良事件率升高"},
            {"from": "operator_error_risk", "to": "medical_device_adr_rate", "weight": 0.80,
             "description": "操作失误风险升高导致不良事件率升高"},
        ]
    }
    _register_template("medical_device", medical_device_template)

    # ========== 模板6: 病历质量因果DAG ==========
    medical_record_template = {
        "name": "病历质量因果追溯DAG",
        "description": "病历书写质量根因追溯因果模型",
        "nodes": [
            {"id": "documentation_training_rate", "type": "root_cause",
             "description": "病历书写培训覆盖率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "医务部/病案室"}},
            {"id": "template_usage_compliance", "type": "root_cause",
             "description": "病历模板使用规范度", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "compliance_score", "typical_range": "80-100", "dept_impact": "临床科室"}},
            {"id": "quality_review_frequency", "type": "root_cause",
             "description": "病历质量审查频次", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "times/month", "typical_range": "2-10", "dept_impact": "病案室/质控部"}},
            {"id": "attending_physician_oversight", "type": "root_cause",
             "description": "主诊医师审核到位率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "90-100", "dept_impact": "临床科室"}},
            {"id": "timely_completion_rate", "type": "root_cause",
             "description": "病历时效完成率", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "%", "typical_range": "95-100", "dept_impact": "临床科室/医务部"}},
            {"id": "completeness_deficiency", "type": "intermediate",
             "description": "完整性缺陷指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "defect_score", "typical_range": "0-20"}},
            {"id": "accuracy_deficiency", "type": "intermediate",
             "description": "准确性缺陷指数", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "defect_score", "typical_range": "0-15"}},
            {"id": "medical_record_quality_score", "type": "observable",
             "description": "病历质量评分", "states": ["HIGH", "NORMAL", "LOW"],
             "metadata": {"unit": "score", "typical_range": "90-100", "reportable": True}},
        ],
        "edges": [
            {"from": "documentation_training_rate", "to": "completeness_deficiency", "weight": 0.70,
             "description": "培训不足导致书写项目遗漏"},
            {"from": "template_usage_compliance", "to": "completeness_deficiency", "weight": 0.75,
             "description": "模板使用不规范导致必填项遗漏"},
            {"from": "quality_review_frequency", "to": "accuracy_deficiency", "weight": 0.65,
             "description": "审查频次不足导致错误发现延迟"},
            {"from": "attending_physician_oversight", "to": "accuracy_deficiency", "weight": 0.80,
             "description": "主诊审核不到位导致错误未纠正"},
            {"from": "timely_completion_rate", "to": "completeness_deficiency", "weight": 0.60,
             "description": "时效完成率低导致记录不完整"},
            {"from": "completeness_deficiency", "to": "medical_record_quality_score", "weight": 0.85,
             "description": "完整性缺陷增多导致质量评分下降"},
            {"from": "accuracy_deficiency", "to": "medical_record_quality_score", "weight": 0.80,
             "description": "准确性缺陷增多导致质量评分下降"},
        ]
    }
    _register_template("medical_record", medical_record_template)


# 初始化所有模板
_init_templates()


def list_templates() -> list:
    """
    列出所有可用的模板名称

    Returns:
        可用模板名称列表
    """
    return list(_TEMPLATES.keys())


def get_template(template_name: str) -> QCIndicatorDAG:
    """
    获取指定名称的DAG模板

    Args:
        template_name: 模板名称

    Returns:
        QCIndicatorDAG对象

    Raises:
        ValueError: 模板不存在
    """
    if template_name not in _TEMPLATES:
        available = ", ".join(list_templates())
        raise ValueError(f"未知模板: {template_name}，可用模板: {available}")

    template_def = _TEMPLATES[template_name]
    dag = QCIndicatorDAG()

    # 添加所有节点
    for node_def in template_def["nodes"]:
        node_type = NodeType(node_def["type"])
        dag.add_node(
            node_id=node_def["id"],
            node_type=node_type,
            description=node_def.get("description", ""),
            states=node_def.get("states"),
            **(node_def.get("metadata") or {})
        )

    # 添加所有边
    for edge_def in template_def["edges"]:
        dag.add_edge(
            from_node=edge_def["from"],
            to_node=edge_def["to"],
            weight=edge_def.get("weight", 1.0),
            description=edge_def.get("description", ""),
            **(edge_def.get("metadata") or {})
        )

    # 验证DAG
    is_valid, errors = dag.validate()
    if not is_valid:
        raise ValueError(f"模板 {template_name} 验证失败: {errors}")

    return dag


def get_template_info(template_name: str) -> Dict[str, Any]:
    """
    获取模板信息（不构建DAG）

    Args:
        template_name: 模板名称

    Returns:
        模板基本信息字典
    """
    if template_name not in _TEMPLATES:
        available = ", ".join(list_templates())
        raise ValueError(f"未知模板: {template_name}，可用模板: {available}")

    template_def = _TEMPLATES[template_name]
    nodes = template_def.get("nodes", [])
    root_causes = [n for n in nodes if n["type"] == "root_cause"]
    intermediates = [n for n in nodes if n["type"] == "intermediate"]
    observables = [n for n in nodes if n["type"] == "observable"]

    return {
        "name": template_def.get("name", template_name),
        "description": template_def.get("description", ""),
        "root_causes": [n["id"] for n in root_causes],
        "intermediates": [n["id"] for n in intermediates],
        "observables": [n["id"] for n in observables],
        "total_nodes": len(nodes),
        "total_edges": len(template_def.get("edges", []))
    }