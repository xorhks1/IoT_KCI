"""CPU-only dataset, checkpoint, split, adapter, and dependency-guard audit."""
import ast
import gc
import json
import tempfile
import torch
from visa_config import *
import benchmark as run


def guard_tests():
    with tempfile.TemporaryDirectory(prefix='visa_queue_guard_') as temporary:
        root=Path(temporary)
        assert not predecessor_ready(root)[0]
        old.save(root/'queue_status.json',dict(state='training'))
        assert not predecessor_ready(root)[0]
        old.save(root/'queue_status.json',dict(state='complete'))
        assert not predecessor_ready(root)[0]
        for c in mvtec_config.CATEGORIES:
            for m in METHODS:
                old.save(root/'mvtec'/c/m/'complete.json',dict(epochs=100,updates=600,batch=32))
            old.save(root/'mvtec'/c/'accuracy_complete.json',{})
        old.save(root/'mvtec/carpet/profile_complete.json',{})
        old.save(root/'results_summary.json',dict(completed_categories=mvtec_config.CATEGORIES))
        assert predecessor_ready(root)[0]
        path=root/'mvtec/wood/defect/complete.json'
        old.save(path,dict(epochs=100,updates=600,batch=16))
        assert not predecessor_ready(root)[0]
    return dict(rejects_running=True,rejects_incomplete_receipts=True,rejects_wrong_batch=True,accepts_complete=True)


def main():
    torch.set_num_threads(2)
    guards=guard_tests()
    # Selection and recovery implementations stay identical to already tested code.
    expected=json.loads((MVT_OUT/'experiment.json').read_text())['manifest']['source_sha256']
    for name,digest in expected.items():
        if old.digest(MVT_CODE/name)!=digest:raise RuntimeError('MVTec source modified')
    previous=json.loads((MVT_OUT/'cpu_tests.json').read_text())
    assert previous['passed']
    left=ast.parse((MVT_CODE/'benchmark.py').read_text())
    right=ast.parse((HERE/'benchmark.py').read_text())
    def tree(module,name):
        return ast.dump(next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name==name),include_attributes=False)
    for name in ['train','build_student','assert_frozen','inference_model']:
        assert tree(left,name)==tree(right,name),name+' differs from MVTec'
    rows=[]
    for category in CATEGORIES:
        dest,source,base,record,config,dm=setup(category,cuda=False)
        split=split_for(dest,dm,source,category)
        assert len(split['fit'])==192 and len(split['threshold'])==32
        assert set(split['head_fit'])<=set(split['fit'])
        assert not set(split['head_fit'])&set(split['threshold'])
        assert dm.train_dataloader().batch_size==32 and dm.test_dataloader().batch_size==32
        meta=torch.load(source/'predictions/metadata.pt',map_location='cpu',weights_only=False)
        frame,_=dm.test_data.samples
        assert [str(p) for p in frame.image_path.tolist()]==meta['paths']
        assert len(meta['paths'])==record['original_counts']['test']
        original,teacher,head_path=run.make_anchor(config,base,source)
        choices=run.indices_from_scores(teacher.extractor,run.magnitude_scores(teacher.extractor),.75)
        student=run.build_student(teacher,choices)
        assert sum(p.numel() for p in student.parameters())==16431553
        if category=='pcb1':
            batch=next(iter(run.normal_loader(dm,split['fit'])))
            run.normal_batch(batch)
            with torch.inference_mode():
                x=batch['image'][:1]
                amap,score=teacher(x)
                expected_map=original.anomaly_map_generator(teacher.head(original.feature_extractor(x)))
                torch.testing.assert_close(amap,expected_map,atol=2e-5,rtol=2e-5)
                assert amap.shape==(1,1,256,256) and score.shape==(1,)
                assert bool(torch.isfinite(amap).all())
            adapter=dict(agrees_with_original_feature_pipeline=True,map_shape=list(amap.shape))
        rows.append(dict(category=category,counts=record['original_counts'],fit=192,threshold=32,head_fit=128,
            parameters=16431553,head_sha256=old.digest(head_path),split_sha256=old.digest(dest/'split_manifest.json'),
            teacher_sha256=old.digest(base/'checkpoint/weights.pt'),test_in_fit=False))
        print('CHECKED',category,flush=True)
        del original,teacher,student,meta,dm;gc.collect()
    if torch.cuda.is_initialized():raise RuntimeError('CPU validation unexpectedly initialized CUDA')
    result=dict(passed=True,completed_utc=old.now(),categories=rows,dependency_guard=guards,
        recovery_ast_identical=True,unchanged_selection_tests=old.digest(MVT_OUT/'cpu_tests.json'),
        adapter=adapter,gpu_used=False,notes='No GPU execution and no test inference. GPU preflight runs only after MVTec finishes.')
    old.save(OUT/'cpu_tests.json',result)
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
