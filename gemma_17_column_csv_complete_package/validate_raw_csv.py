"""Verify the final raw CSV against source JSON, not just its own arithmetic."""
import collections
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def main():
    matrix=json.loads((ROOT/'raw_records_matrix.json').read_text())
    provenance=json.loads((ROOT/'row_provenance.json').read_text())
    workload=json.loads((ROOT/'evaluation_inputs.json').read_text())
    source={(r['cluster_id'],r['prompt_id']):r for r in workload}
    teacher={(r['cluster_id'],r['prompt_id']):r for r in
             [json.loads(l) for l in (ROOT/'teacher_requests.jsonl').read_text().splitlines() if l.strip()]}
    student={}
    for variant in ['unsloth_baseline','unsloth_finetuned']:
        for size in [1,2,4,8,16]:
            requests=[json.loads(l) for l in (ROOT/f'measurements/{variant}/b{size}/requests.jsonl').read_text().splitlines() if l.strip()]
            keyed={(r['cluster_id'],r['prompt_id']):r for r in requests}
            assert len(requests)==len(keyed)==500
            assert not any(r['empty'] or r['truncated'] for r in requests)
            student[(variant,size)]=keyed
    recovered=[json.loads(l) for l in (ROOT/'source/sleep_recovery/finetuned_b4_saved_before_resume.jsonl').read_text().splitlines() if l.strip()]
    assert len(recovered)==464
    for original in recovered:
        assert student[('unsloth_finetuned',4)][(original['cluster_id'],original['prompt_id'])]==original
    file=ROOT/'gemma3_4b_raw_100clusters_17columns.csv'
    with file.open(newline='',encoding='utf-8') as f:
        reader=csv.reader(f);header=next(reader);rows=list(reader)
    assert header==matrix[0] and len(header)==17
    assert len(rows)==len(provenance)==len(matrix)-1==5500
    assert len(source)==500 and len({r['cluster_id'] for r in workload})==100
    groups=collections.defaultdict(list)
    batches=collections.defaultdict(list)
    for line,(row,mapping,expected) in enumerate(zip(rows,provenance,matrix[1:]),2):
        assert len(row)==17 and mapping['csv_row']==line
        key=(mapping['cluster_id'],mapping['prompt_id']);item=source[key]
        assert row[2]==key[1] and json.loads(row[4])==item['tickets']
        assert row[5]==expected[5] and json.loads(row[3])==json.loads(expected[3])
        assert row[1]=='Ancheng Li'
        numbers={i:float(row[i]) for i in [6,8,9,10,11,12,13,14,15,16]}
        assert all(math.isfinite(x) for x in numbers.values())
        for i in numbers:assert math.isclose(numbers[i],expected[i],rel_tol=1e-12,abs_tol=1e-12)
        assert all(numbers[i].is_integer() and 1<=numbers[i]<=5 for i in [9,10,11])
        assert math.isclose(numbers[12],(numbers[9]+numbers[10]+numbers[11])/3,abs_tol=1e-12)
        actual=mapping['actual_batch_size'];assert numbers[8]==actual
        assert row[7]==('YES' if actual>1 else 'NO')
        assert math.isclose(numbers[6],mapping['full_batch_response_s']/actual,rel_tol=1e-12)
        assert numbers[6]>0 and numbers[16]>=0
        assert -1.000001<=numbers[13]<=1.000001 and 0<=numbers[14]<=1.000001
        assert -1.000001<=numbers[15]<=1.000001
        if mapping['model_key']=='teacher':
            request=teacher[key];usage=request['raw_response']['usage']
            cost=(usage['input_tokens']+5*usage['output_tokens'])/1e6
            assert row[5]==request['label']
            assert all(abs(numbers[i]-1)<1e-5 for i in [13,14,15])
        else:
            request=student[(mapping['model_key'],mapping['nominal_batch_size'])][key]
            assert row[5]==request['label']
            assert actual==request['actual_batch_size']
            assert mapping['batch_index']==request['batch_index']
            assert mapping['full_batch_response_s']==request['response_s']
            cost=numbers[6]*.526/3600
            bkey=(mapping['model_key'],mapping['nominal_batch_size'],mapping['batch_index'])
            batches[bkey].append((actual,numbers[6],mapping['full_batch_response_s']))
        assert math.isclose(numbers[16],cost,rel_tol=1e-12,abs_tol=1e-14)
        groups[(mapping['model_key'],mapping['nominal_batch_size'])].append(key)
    assert len(groups)==11
    assert all(len(v)==len(set(v))==500 and set(v)==set(source) for v in groups.values())
    for values in batches.values():
        actual=values[0][0];assert len(values)==actual
        assert all(v[0]==actual and v[2]==values[0][2] for v in values)
        assert math.isclose(sum(v[1] for v in values),values[0][2],rel_tol=1e-12)
    result={'status':'passed','records':len(rows),'columns':len(header),'clusters':100,
            'prompt_variants':5,'serving_configurations':len(groups),'teacher_rows':500,
            'student_rows':5000,'all_17_fields_populated':all(all(v!='' for v in r) for r in rows),
            'checked_composite_latency_cost_and_source_alignment':True,
            'pre_interruption_rows_preserved_exactly':464,
            'csv_sha256':hashlib.sha256(file.read_bytes()).hexdigest()}
    assert result['all_17_fields_populated']
    (ROOT/'CSV_VALIDATION.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
