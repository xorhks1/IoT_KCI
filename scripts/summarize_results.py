"""Write a comparison only for complete, non-smoke category runs."""
import csv
import json
from pathlib import Path

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
EXPECTED={'mvtec':15,'visa':12,'ksdd2':1}


def summarize():
    protocol=json.loads((ROOT/'reports/reproduction_protocol.json').read_text())
    groups={}
    rows=[]
    resource_variants=[]
    for p in sorted((ROOT/'runs').glob('icpr2024_seed*/*/*/complete.json')):
        data=json.loads(p.read_text())
        if not data.get('comparison_eligible'):
            if not data.get('smoke_only'):
                resource_variants.append({'path':str(p.parent),**data})
            continue
        cfg=json.loads((p.parent/'config.json').read_text())['config']
        key=(cfg['dataset'],cfg['seed'])
        groups.setdefault(key,[]).append(data['metrics'])
        rows.append({'dataset':cfg['dataset'],'category':cfg['category'],'seed':cfg['seed'],**data['metrics']})
    summaries=[]
    for (dataset,seed),items in groups.items():
        means={key:sum(item[key] for item in items)/len(items)*100 for key in items[0]}
        complete=len(items)==EXPECTED[dataset]
        record=dict(dataset=dataset,seed=seed,categories_completed=len(items),
                    categories_required=EXPECTED[dataset],full_dataset_complete=complete,
                    observed_mean_percent=means)
        if complete:
            targets=protocol['primary_metrics'][dataset]
            record.update(paper_five_seed_mean_percent=targets,
                delta_percentage_points={key:means[key]-value for key,value in targets.items()},
                comparison_note='One local seed versus published five-run mean; not statistical equivalence.')
        summaries.append(record)
    (ROOT/'reports/results_summary.json').write_text(json.dumps(summaries,indent=2))
    (ROOT/'reports/resource_variant_results.json').write_text(json.dumps(resource_variants,indent=2))
    if rows:
        with (ROOT/'reports/category_results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)


if __name__=='__main__': summarize()
