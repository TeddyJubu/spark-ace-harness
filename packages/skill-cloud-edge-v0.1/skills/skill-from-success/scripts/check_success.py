"""Check declared completed-task evidence before extracting a reusable Skill.

This checks record consistency, not model identity, provenance authenticity or output quality.
No resource contents are automatically transmitted to a model service.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re


def required_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError('Missing nonempty text: ' + name)
    return value


def load_success(record_path):
    record_path = Path(record_path).resolve()
    record = json.loads(record_path.read_text(encoding='utf-8-sig'))
    if record.get('schema_version') != '1.0':
        raise ValueError('Unsupported success-record schema')
    if record.get('status') != 'completed' or record.get('execution_kind') != 'cloud_model_task':
        raise ValueError('Cloud task must be completed before Skill extraction; requests and toolchain fixtures are not completed cloud tasks')
    required_text(record.get('task_id'), 'task_id')
    model = record.get('cloud_model', {})
    for key in ['name', 'version']:
        required_text(model.get(key), 'cloud_model.' + key)
    task = record.get('task', {})
    for key in ['objective', 'input_contract', 'reuse_scope']:
        required_text(task.get(key), 'task.' + key)
    if not isinstance(task.get('exclusions'), list) or not task['exclusions']:
        raise ValueError('State at least one task exclusion')
    for item in task['exclusions']: required_text(item, 'task.exclusions')
    resources = record.get('resources')
    if not isinstance(resources, list) or not resources:
        raise ValueError('Missing completed-task resources')
    roles, paths = set(), {}
    for item in resources:
        name = required_text(item.get('path'), 'resource.path')
        if '\\' in name or ':' in name or Path(name).is_absolute() or '..' in name.split('/'):
            raise ValueError('Resource path must be relative to success record')
        path = (record_path.parent / name).resolve()
        if not path.is_relative_to(record_path.parent) or not path.is_file():
            raise ValueError('Missing or external resource: ' + name)
        if name.casefold() in paths:
            raise ValueError('Duplicate resource: ' + name)
        role = required_text(item.get('role'), 'resource.role')
        digest = item.get('sha256', '')
        if not re.fullmatch(r'[0-9a-f]{64}', digest) or hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError('Resource SHA256 mismatch: ' + name)
        roles.add(role); paths[name.casefold()] = role
    if not {'artifact', 'validated_code', 'execution_record', 'validation'} <= roles:
        raise ValueError('Success evidence requires artifact, validated_code, execution_record and validation')
    checks = record.get('acceptance')
    if not isinstance(checks, list) or not checks:
        raise ValueError('Missing task acceptance criteria')
    seen = set()
    for check in checks:
        cid = required_text(check.get('id'), 'acceptance.id')
        required_text(check.get('rule'), 'acceptance.rule')
        if cid in seen or check.get('result') != 'passed':
            raise ValueError('Duplicate or unpassed acceptance criterion')
        seen.add(cid)
        evidence = required_text(check.get('evidence'), 'acceptance.evidence')
        if paths.get(evidence.casefold()) != 'validation':
            raise ValueError('Acceptance must reference a listed validation resource')
    context = record.get('generation_context', {})
    if context.get('approved_for_generation') is not True:
        raise ValueError('Review the generation context before passing it to the generator')
    summary = required_text(context.get('summary'), 'generation_context.summary')
    if len(summary) > 60000:
        raise ValueError('Curated generation context exceeds 60000 characters')
    return record


def generation_context(record):
    # Only an explicit reviewed projection; never raw local files, tool logs or hidden reasoning.
    return json.dumps({'task_id': record['task_id'], 'cloud_model': record['cloud_model'],
                       'task': {key: record['task'][key] for key in ['objective', 'input_contract', 'reuse_scope', 'exclusions']},
                       'acceptance': [{'id': c['id'], 'rule': c['rule']} for c in record['acceptance']],
                       'transfer_contract': record.get('transfer_contract'),
                       'handoff': record.get('handoff'),
                       'reusable_resources': [r for r in record['resources'] if r.get('reuse_allowed') is True and r['role'] in {'validated_code','validated_template'}],
                       'completed_task_summary': record['generation_context']['summary']}, ensure_ascii=False, indent=2)


def contract_gaps(contract):
    """Check declarations only. No data loading, program repair or task execution."""
    gaps=[]
    def gap(code, detail): gaps.append({'code':code,'detail':detail,'owner':'cloud_execution'})
    if not isinstance(contract,dict):
        gap('missing_contract','Missing handoff contract'); return gaps
    boundary=contract.get('data_boundary',{})
    if not isinstance(boundary,dict): boundary={}
    if boundary.get('cloud_input_kind') not in {'desensitized','public_representative','synthetic'}:
        gap('cloud_data_scope','This profile uses desensitized, public representative or synthetic cloud inputs')
    if boundary.get('edge_input_kind')!='real_local':gap('edge_data_scope','Declare real_local endpoint data; no implicit upload')
    for key in ['invariants','limitations']:
        value=boundary.get(key)
        if not isinstance(value,list) or not value or not all(isinstance(x,str) and x.strip() for x in value):
            gap('data_'+key,'Declare data boundary '+key)
    for key in ['required_resources','recompute_outputs']:
        value=contract.get(key)
        if not isinstance(value,list) or not value or not all(isinstance(x,str) and x.strip() for x in value):
            gap('missing_'+key,'Declare '+key)
    role=contract.get('endpoint_role')
    if role not in {'executor','bounded_filler'}:gap('endpoint_role','Endpoint role must be executor or bounded_filler')
    slots=contract.get('model_slots')
    if not isinstance(slots,list) or (role=='executor' and slots) or (role=='bounded_filler' and not slots):
        gap('model_slots','Declare no model slots for executor, or explicit bounded slots for bounded_filler')
    elif slots:
        seen=set()
        for slot in slots:
            if not isinstance(slot,dict) or any(not isinstance(slot.get(k),str) or not slot[k].strip() for k in ['id','input','output','constraints']):
                gap('model_slot_contract','Each model slot needs id/input/output/constraints');continue
            if slot['id'] in seen:gap('model_slot_contract','Duplicate model slot id')
            seen.add(slot['id'])
    transfer=contract.get('transfer_contract',{})
    if not isinstance(transfer,dict) or not isinstance(transfer.get('inputs'),dict) or not transfer['inputs']:
        gap('transfer_inputs','Declare input role/suffix mapping')
    for key in ['outputs','required_steps']:
        value=transfer.get(key) if isinstance(transfer,dict) else None
        if not isinstance(value,list) or not value or not all(isinstance(x,str) and x.strip() for x in value):
            gap('transfer_'+key,'Declare transfer_contract.'+key)
    return gaps


def assess_readiness(record_path):
    """Return actionable gaps without silently completing the originating business task."""
    base={'automatic_repair':False,'rerun_original_task':False,'verification':'declared_evidence_and_contract_only',
          'edge_effect':'not_evaluated'}
    try:
        record=load_success(record_path)
    except (OSError,ValueError,KeyError,TypeError) as exc:
        integrity='SHA256 mismatch' in str(exc)
        return {**base,'status':'blocked' if integrity else 'transfer_gaps',
                'error':str(exc),'gaps':[{'code':'evidence_integrity' if integrity else 'incomplete_success_evidence',
                                       'detail':str(exc),'owner':'cloud_execution'}]}
    handoff=record.get('handoff');gaps=contract_gaps(handoff)
    if isinstance(handoff,dict):
        resources={r['path']:r for r in record['resources']}
        required=handoff.get('required_resources',[])
        if isinstance(required,list):
            for name in required:
                if not isinstance(name,str):continue
                item=resources.get(name,{})
                if item.get('role') not in {'validated_code','validated_template'} or item.get('reuse_allowed') is not True:
                    gaps.append({'code':'unavailable_reusable_resource','detail':'Missing validated reusable resource: '+name,'owner':'cloud_execution'})
        preparation=handoff.get('preparation')
        if preparation not in {'legacy_not_recorded','recorded_before_execution'}:
            gaps.append({'code':'preparation_provenance','detail':'Record preparation honestly, including legacy_not_recorded where applicable','owner':'cloud_execution'})
        if handoff.get('transfer_contract')!=record.get('transfer_contract'):
            gaps.append({'code':'contract_mismatch','detail':'handoff and success record transfer_contract differ','owner':'cloud_execution'})
        if preparation=='recorded_before_execution':
            item=resources.get(handoff.get('execution_packet'),{})
            try:
                if item.get('role')!='execution_contract':raise ValueError('Missing listed execution_contract packet')
                packet=json.loads((Path(record_path).resolve().parent/item['path']).read_text(encoding='utf-8-sig'))
                expected={k:handoff[k] for k in ['data_boundary','required_resources','endpoint_role','model_slots','recompute_outputs','transfer_contract']}
                if packet.get('contract')!=expected or not packet.get('execution_instructions'):
                    raise ValueError('Prepared packet does not match the declared handoff contract')
            except (ValueError,OSError,KeyError,TypeError) as exc:
                gaps.append({'code':'preparation_provenance','detail':str(exc),'owner':'cloud_execution'})
    return {**base,'status':'transfer_gaps' if gaps else 'ready_for_packaging','task_id':record['task_id'],
            'preparation':handoff.get('preparation') if isinstance(handoff,dict) else None,'gaps':gaps}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('record')
    parser.add_argument('--readiness',action='store_true',help='Report transfer gaps without running or repairing the cloud task')
    args = parser.parse_args()
    if args.readiness:
        result=assess_readiness(args.record)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return 0 if result['status']=='ready_for_packaging' else 2
    try:
        record = load_success(args.record)
        print(json.dumps({'status':'ready_for_extraction', 'task_id':record['task_id'],
                          'resource_count':len(record['resources']), 'verification':'declared_success_and_file_integrity_only',
                          'edge_effect':'not_evaluated'},ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'status':'blocked', 'error':str(exc)},ensure_ascii=False))
        return 2


if __name__ == '__main__': raise SystemExit(main())
