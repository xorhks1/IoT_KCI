"""Fixed operating-point and connected-defect metrics, no parameter selection."""
import numpy as np
from scipy.ndimage import label
from sklearn.metrics import average_precision_score,roc_auc_score


def threshold_at_recall(positive_scores,target=.95):
    p=np.asarray(positive_scores).reshape(-1)
    if not len(p) or not np.isfinite(p).all():raise ValueError('No finite positive scores')
    required=int(np.ceil(target*len(p)))
    rank=len(p)-required
    return float(np.partition(p,rank)[rank])


def mask3d(value):
    x=np.asarray(value)
    if x.ndim==4 and x.shape[1]==1:x=x[:,0]
    if x.ndim!=3:raise ValueError('Expected N,H,W masks/maps')
    return x


def component_statistics(prediction,truth,small_fraction=.01,hit_coverage=.5):
    rows=[]
    for image,(alarm,gt) in enumerate(zip(prediction,truth)):
        lab,count=label(gt,structure=np.ones((3,3),dtype=int))
        area=np.bincount(lab.ravel(),minlength=count+1)[1:]
        hits=np.bincount(lab[alarm].ravel(),minlength=count+1)[1:]
        for j,(a,h) in enumerate(zip(area,hits)):
            coverage=float(h/a)
            rows.append(dict(image_index=image,component=j+1,area_pixels=int(a),
                small=bool(a<=small_fraction*gt.size),coverage=coverage,detected=bool(coverage>=hit_coverage)))
    small=[x for x in rows if x['small']]
    return dict(total_regions=len(rows),small_regions=len(small),
        mean_region_coverage=float(np.mean([x['coverage'] for x in rows])) if rows else None,
        small_region_mean_coverage=float(np.mean([x['coverage'] for x in small])) if small else None,
        small_region_hit_rate=float(np.mean([x['detected'] for x in small])) if small else None,
        definition='8-connected region <=1% image area; hit requires >=50% pixel coverage',regions=rows)


def at_threshold(maps,gt,normal_images,threshold,components=False):
    alarm=maps>=threshold
    image_rows=[]
    for i in range(len(maps)):
        bg=~gt[i];pos=gt[i]
        image_rows.append(dict(image_index=i,background_pixels=int(bg.sum()),false_pixels=int(alarm[i][bg].sum()),
            defect_pixels=int(pos.sum()),true_defect_pixels=int(alarm[i][pos].sum()),normal_image=bool(normal_images[i])))
    value=dict(threshold=float(threshold),defect_pixel_recall=float(alarm[gt].mean()),
        background_pixel_FPR=float(alarm[~gt].mean()),normal_image_pixel_FPR=float(alarm[normal_images].mean()),
        per_image_counts=image_rows)
    if components:value['component_metrics']=component_statistics(alarm,gt)
    return value


def evaluate(maps,masks,labels,normal_calibration_maps,recall=.95):
    maps=mask3d(maps);gt=mask3d(masks)>0;labels=np.asarray(labels).reshape(-1)
    if maps.shape!=gt.shape or not np.isfinite(maps).all():raise ValueError('Invalid aligned prediction')
    normal=labels==0
    threshold=threshold_at_recall(maps[gt],recall)
    primary=at_threshold(maps,gt,normal,threshold,components=True)
    if primary['defect_pixel_recall']+1e-12<recall:raise AssertionError('Target recall not achieved')
    # Normal calibration images are disjoint from model fitting and selection.
    operating=float(np.quantile(np.asarray(normal_calibration_maps),.99))
    scores=maps.reshape(len(maps),-1).max(1)
    return dict(primary=primary,normal_calibrated_operating_point=at_threshold(maps,gt,normal,operating),
        metrics_percent={'AP-loc':100*average_precision_score(gt.ravel(),maps.ravel()),
          'P-AUROC':100*roc_auc_score(gt.ravel(),maps.ravel()),
          'I-AUROC':100*roc_auc_score(labels,scores),'AP-det':100*average_precision_score(labels,scores)},
        threshold_caveat='Primary uses test positives only to locate a common-recall ROC point, not a deployable or model-selection threshold. The separate operating point uses only32 normal training images.')
