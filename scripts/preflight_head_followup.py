"""One real batch-32 update to validate resource and gradient correctness."""
import argparse
import datetime
import json
import os
from pathlib import Path
import tempfile

from head_variants import (ROOT, FOLLOWUP_VARIANTS, KD_VARIANT, VARIANT,
    build_model, parameter_counts, conv_linear_macs, load_checkpoint)
from run_one import write_json

os.environ.setdefault('TORCH_HOME', str(ROOT/'cache/torch'))
os.environ.setdefault('MPLBACKEND','Agg')


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--variant',choices=FOLLOWUP_VARIANTS,required=True)
    args=parser.parse_args()
    import torch
    import torch.nn.functional as F
    import train as upstream
    from resource_sharing import apply_memory_limit,install_training_duty_cycle
    from head_distillation import OriginalTeacher,bernoulli_kl
    torch.set_num_threads(4)
    policy=json.loads((ROOT/'reports/resource_policy.json').read_text())
    apply_memory_limit(torch,policy['allocator_limit_gib'])
    upstream.seed_everything(42,workers=True)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False
    base=ROOT/'runs/icpr2024_seed42/mvtec/screw'
    config=json.loads((base/'config.json').read_text())['config']
    assert config['batch']==32
    model=build_model(config,args.variant)
    install_training_duty_cycle(model,torch,policy['training_duty_cycle'])
    dm=upstream.MVTec(root=ROOT/'datasets/mvtec',category='screw',image_size=(256,256),
                     train_batch_size=32,eval_batch_size=8,num_workers=config['num_workers'],seed=42)
    dm.setup()
    teacher=None
    original_keys=set(model.state_dict())
    if args.variant==KD_VARIANT:
        teacher=OriginalTeacher(model,base/'checkpoint/weights.pt').to('cuda').attach()
        assert not any(p.requires_grad for p in teacher.parts.parameters())
        assert not {id(p) for p in model.parameters()} & {id(p) for p in teacher.parts.parameters()}
        assert set(model.state_dict())==original_keys
    model.to('cuda').train()
    opt,sched=model.get_optimizers()
    loader=dm.train_dataloader()
    batch=next(iter(loader))
    assert batch['image'].shape[0]==32 and loader.batch_size==32
    opt.zero_grad()
    image=batch['image'].to('cuda')
    mask=F.interpolate(batch['mask'].to('cuda').float().unsqueeze(1),size=(model.fh,model.fw),mode='bilinear',align_corners=False)
    mask=torch.where(mask<.5,torch.zeros_like(mask),torch.ones_like(mask))
    label=batch['label'].to('cuda').float()
    amap,score,mask,label=model(image,mask,label)
    assert score.shape==(64,) and amap.shape==(64,1,64,64)
    good=torch.clip(amap[mask==0]+.5,min=0)
    bad=torch.clip(-amap[mask>0]+.5,min=0)
    task_loss=(good.mean() if len(good) else 0)+(bad.mean() if len(bad) else 0)
    task_loss=task_loss+upstream.focal_loss(torch.sigmoid(amap),mask)+upstream.focal_loss(torch.sigmoid(score),label)
    kd_loss=teacher.loss(score) if teacher else torch.zeros((),device='cuda')
    loss=task_loss+kd_loss
    assert torch.isfinite(loss)
    loss.backward()
    grads=[p.grad for p in model.discriminator.dec_head.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads)>0
    if teacher:
        assert all(p.grad is None for p in teacher.parts.parameters())
    opt.step()
    peak=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
    assert reserved<=policy['allocator_limit_gib']*1024**3
    kd_details=teacher.epoch_report() if teacher else None
    values={'task_loss':float(task_loss.detach()),'kd_loss':float(kd_loss.detach()),'total_loss':float(loss.detach())}
    del image,mask,label,amap,score,good,bad,task_loss,kd_loss,loss,grads,opt,sched,loader,batch
    if teacher:
        teacher.close();teacher.parts.to('cpu')
    torch.cuda.empty_cache()
    model.eval()
    with torch.no_grad():
        x=torch.zeros(1,3,256,256,device='cuda');before=model(x)
        assert all(torch.isfinite(v).all() for v in before)
        macs=conv_linear_macs(model,x)
        with tempfile.TemporaryDirectory(dir=ROOT/'reports') as tmp:
            model.save_model(Path(tmp));load_checkpoint(model,Path(tmp)/'weights.pt');after=model(x)
            assert all(torch.equal(a,b) for a,b in zip(before,after))
    result={'state':'passed','variant':args.variant,'train_batch':32,'augmented_feature_batch':64,
            'one_update_only':True,'not_an_accuracy_experiment':True,
            'peak_training_allocated_gib':peak/1024**3,'peak_training_reserved_gib':reserved/1024**3,
            'losses':values,'kd_details':kd_details,'parameters':parameter_counts(model),'macs':macs,
            'checks':['finite loss and gradients','head optimizer update','batch 32 retained',
                      'teacher frozen and excluded from deployment','checkpoint roundtrip'],
            'updated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()}
    write_json(ROOT/'reports/head_followup'/args.variant/'preflight.json',result)
    print(json.dumps(result),flush=True)


if __name__=='__main__':
    main()
