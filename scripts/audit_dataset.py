"""Validate original splits and file presence without reading model predictions."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT=Path((__import__('os').environ['IOT_KCI_ROOT'] + ''))
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ.setdefault('MPLBACKEND','Agg')
sys.path.insert(0,str(ROOT/'upstream/SuperSimpleNet'))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('dataset',choices=['mvtec','visa','ksdd2'])
    args=parser.parse_args()
    import train as upstream
    from queue_reproduction import MVT,VISA
    import torch
    torch.set_num_threads(4)
    categories=MVT if args.dataset=='mvtec' else VISA if args.dataset=='visa' else ['ksdd2']
    reports=[]
    for category in categories:
        if args.dataset=='ksdd2':
            dm=upstream.KSDD2(root=ROOT/'datasets/KolektorSDD2',
                image_size=upstream.ksdd2.get_default_resolution(),num_workers=0,
                num_segmented=upstream.NumSegmented.N246,flips=True,seed=456654)
        else:
            cls=upstream.MVTec if args.dataset=='mvtec' else upstream.Visa
            dm=cls(root=ROOT/'datasets'/args.dataset,category=category,
                image_size=(256,256),num_workers=0,seed=42)
        dm.setup()
        record=dict(category=category)
        paths={}
        for split,data in [('train',dm.train_data),('test',dm.test_data)]:
            normal,anomalous=data.samples
            # Unsupervised loaders represent the absent training anomaly class
            # as an empty DataFrame without columns.
            frames=[frame for frame in [normal,anomalous] if len(frame)]
            # MVTec/VisA keep all test rows in the first table; class identity
            # is label_index, not the name of the internal container.
            labels=[int(v) for frame in frames for v in frame.label_index]
            images=[Path(v) for frame in frames for v in frame.image_path]
            masks=[Path(v) for frame in frames for v in frame.mask_path if str(v)]
            missing=[str(p) for p in images+masks if not p.is_file()]
            if missing: raise RuntimeError(f'{category} {split} missing: {missing[:5]}')
            paths[split]=set(str(p.resolve()) for p in images)
            record[split]=dict(normal=labels.count(0),anomalous=labels.count(1),
                source_images=len(images),effective_epoch_samples=len(data))
        if paths['train'] & paths['test']: raise RuntimeError(f'{category}: train/test overlap')
        if not record['test']['normal'] or not record['test']['anomalous']:
            raise RuntimeError(f'{category}: test class missing')
        if args.dataset!='ksdd2' and record['train']['anomalous']:
            raise RuntimeError(f'{category}: unexpected training anomalies')
        record['train_test_paths_disjoint']=True
        reports.append(record)
    result=dict(dataset=args.dataset,categories=reports,valid=True,
        note='Original train/test splits; effective samples can differ from source images for supervised balancing/flips.')
    dest=ROOT/'reports'/f'audit_{args.dataset}.json'
    dest.write_text(json.dumps(result,indent=2))
    print('DATASET_AUDIT_OK',args.dataset,len(reports),flush=True)


if __name__=='__main__': main()
