import json
import time
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_recall_fscore_support,
                            f1_score, roc_auc_score, confusion_matrix, roc_curve, auc)
import matplotlib.pyplot as plt
from utils import save_json, save_figure


def metrics(y, probabilities, classes):
    pred=probabilities.argmax(1)
    precision,recall,f1,support=precision_recall_fscore_support(y,pred,labels=list(range(len(classes))),zero_division=0)
    result=dict(accuracy=accuracy_score(y,pred),balanced_accuracy=balanced_accuracy_score(y,pred),
                macro_precision=float(precision.mean()),macro_recall=float(recall.mean()),macro_f1=float(f1.mean()),
                weighted_f1=f1_score(y,pred,average='weighted',zero_division=0))
    try:
        if len(np.unique(y)) != len(classes):
            raise ValueError('ROC-AUC undefined: one or more classes absent from evaluation partition')
        result['roc_auc']=roc_auc_score(y,probabilities,labels=list(range(len(classes))),multi_class='ovr',average='macro')
        result['roc_auc_reason']=''
    except ValueError as exc:
        result.update(roc_auc=None,roc_auc_reason=str(exc))
    classwise=[dict(class_name=name,precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i,name in enumerate(classes)]
    return result,classwise


def sync(device):
    if device.type=='cuda':
        torch.cuda.synchronize()


def benchmark(model, size, device):
    model.eval()
    x=torch.zeros(1,3,size,size,device=device)
    with torch.inference_mode():
        for _ in range(10): model(x)
        sync(device)
        start=time.perf_counter()
        for _ in range(50): model(x)
        sync(device)
    return (time.perf_counter()-start)*1000/50


def prediction_plots(y, probabilities, classes, root, name):
    pred=probabilities.argmax(1)
    cm=confusion_matrix(y,pred,labels=range(len(classes)))
    fig,ax=plt.subplots(figsize=(7,6))
    im=ax.imshow(cm,cmap='Blues'); fig.colorbar(im,ax=ax)
    ax.set(xticks=range(len(classes)),yticks=range(len(classes)),xticklabels=classes,yticklabels=classes,
           xlabel='Predicted class',ylabel='True class',title=f'{name}: out-of-fold confusion matrix')
    plt.setp(ax.get_xticklabels(),rotation=30,ha='right')
    for i in range(len(classes)):
        for j in range(len(classes)): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black')
    save_figure(fig,root/'confusion_matrices'/name)
    fig,ax=plt.subplots(figsize=(7,6))
    for i,c in enumerate(classes):
        if len(np.unique(np.asarray(y)==i))<2: continue
        fpr,tpr,_=roc_curve(np.asarray(y)==i,probabilities[:,i])
        ax.plot(fpr,tpr,label=f'{c} (AUC={auc(fpr,tpr):.3f})')
    ax.plot([0,1],[0,1],'k--');ax.legend()
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title=f'{name}: OOF one-vs-rest ROC')
    save_figure(fig,root/'roc_curves'/name)


def learning_plots(log, root, name):
    for metric in ['loss','accuracy']:
        fig,ax=plt.subplots(figsize=(7,5))
        ax.plot(log.epoch,log['train_'+metric],label='Training')
        ax.plot(log.epoch,log['val_'+metric],label='Inner validation')
        ax.set(xlabel='Epoch',ylabel=metric.title(),title=f'{name}: {metric}')
        ax.legend();save_figure(fig,root/'comparison_graphs'/f'{name}_{metric}')


def summarize(root, classes, expected_models, expected_folds, fingerprint, config):
    fold_rows=[]; oof=[]; class_rows=[]
    for path in sorted((root/'checkpoints').glob('*/fold_*/metrics.json')):
        fold_dir=path.parent
        row=json.loads(path.read_text())
        if row['split_fingerprint'] != fingerprint:
            raise ValueError('Mismatched fold distributions in results')
        fold_rows.append(row)
        oof.append(pd.read_csv(fold_dir/'predictions.csv'))
        class_rows.extend(json.loads((fold_dir/'classwise.json').read_text()))
    if not fold_rows: return
    folds=pd.DataFrame(fold_rows);folds.to_csv(root/'fold_results.csv',index=False)
    pd.DataFrame(class_rows).to_csv(root/'classwise_metrics.csv',index=False)
    predictions=pd.concat(oof,ignore_index=True);predictions.to_csv(root/'oof_predictions.csv',index=False)
    comparison=[]
    numeric=['accuracy','balanced_accuracy','macro_precision','macro_recall','macro_f1','weighted_f1','roc_auc',
             'params_m','model_size_mb','inference_ms']
    for model,data in folds.groupby('model'):
        row=dict(model=model,completed_folds=len(data),complete=len(data)==expected_folds)
        for field in numeric:
            values=pd.to_numeric(data[field],errors='coerce')
            row[field+'_mean']=values.mean();row[field+'_sd']=values.std(ddof=1)
        comparison.append(row)
        subset=predictions[predictions.model==model]
        prob=subset[[f'p_{i}' for i in range(len(classes))]].to_numpy()
        prediction_plots(subset.label.to_numpy(),prob,classes,root,model)
        _,cw=metrics(subset.label.to_numpy(),prob,classes)
        fig,ax=plt.subplots(figsize=(9,5))
        pd.DataFrame(cw).set_index('class_name')[['precision','recall','f1']].plot.bar(ax=ax)
        ax.set(xlabel='Class',ylabel='Score',ylim=(0,1),title=f'{model}: OOF classwise scores')
        save_figure(fig,root/'comparison_graphs'/f'{model}_classwise')
    table=pd.DataFrame(comparison).sort_values('macro_f1_mean',ascending=False)
    table.to_csv(root/'model_comparison.csv',index=False)
    display=['| Model | Folds | Accuracy (%) | Macro F1 (%) | Weighted F1 (%) | ROC-AUC | Params (M) | Inference (ms) |',
             '|---|---|---|---|---|---|---|---|']
    for _,r in table.iterrows():
        def fmt(key,scale=1):return f'{r[key+"_mean"]*scale:.3f} ± {r[key+"_sd"]*scale:.3f}'
        display.append(f'| {r.model} | {r.completed_folds}/{expected_folds} | {fmt("accuracy",100)} | {fmt("macro_f1",100)} | {fmt("weighted_f1",100)} | {fmt("roc_auc")} | {r.params_m_mean:.2f} | {fmt("inference_ms")} |')
    (root/'model_comparison.md').write_text('\n'.join(display),encoding='utf-8')
    fig,ax=plt.subplots(figsize=(11,5));ax.bar(table.model,table.macro_f1_mean,yerr=table.macro_f1_sd.fillna(0),capsize=3)
    ax.set(xlabel='Model',ylabel='Macro F1',title='Outer-fold Macro F1 (mean ± descriptive SD)');plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    save_figure(fig,root/'comparison_graphs'/'macro_f1_comparison')
    fig,ax=plt.subplots(figsize=(11,5))
    ax.boxplot([folds[folds.model==m].macro_f1 for m in table.model],tick_labels=list(table.model))
    ax.set(xlabel='Model',ylabel='Macro F1',title='Outer-fold score distribution');plt.setp(ax.get_xticklabels(),rotation=35,ha='right')
    save_figure(fig,root/'comparison_graphs'/'fold_boxplot')
    for x,y,title in [('inference_ms_mean','accuracy_mean','Accuracy versus inference time'),('model_size_mb_mean','macro_f1_mean','Model size versus Macro F1')]:
        fig,ax=plt.subplots(figsize=(9,6));ax.scatter(table[x],table[y])
        for _,r in table.iterrows():ax.annotate(r.model,(r[x],r[y]),fontsize=8)
        ax.set(xlabel='Inference time (ms/image)' if x.startswith('inference') else 'Serialized weights size (MB)',
               ylabel='Accuracy' if y.startswith('accuracy') else 'Macro F1',title=title)
        save_figure(fig,root/'comparison_graphs'/x)
    stats=[]
    for a,b in combinations(table.model,2):
        pa=predictions[predictions.model==a].set_index('filename')
        pb=predictions[predictions.model==b].set_index('filename')
        common=pa.index.intersection(pb.index)
        stats.append(dict(model_a=a,model_b=b,paired_samples=len(common),
                          macro_f1_difference=float(table.set_index('model').loc[a,'macro_f1_mean']-table.set_index('model').loc[b,'macro_f1_mean']),
                          p_value=None,holm_p_value=None,status='not_tested',
                          reason='Overlapping CV training sets and unverified fish independence: fold t-tests and sample-level significance tests are not justified. Holm requires valid input p-values. No inferential claim made.'))
    pd.DataFrame(stats,columns=['model_a','model_b','paired_samples','macro_f1_difference','p_value','holm_p_value','status','reason']).to_csv(root/'statistical_comparison.csv',index=False)
    complete=set(table[table.complete].model)==set(expected_models)
    save_json(root/'experiment_summary.json',dict(status='complete' if complete else 'partial',completed_model_folds=len(folds),
              expected_model_folds=len(expected_models)*expected_folds,best_model_descriptive=table.iloc[0].model,
              split_fingerprint=fingerprint,fish_identity_available=bool(config.get('group_csv')),
              caution='Outer folds estimate fixed per-model protocols. Selecting the best architecture on these scores introduces selection optimism; confirm on independent fish. SD is descriptive, not standard error. No justified significance test available.'))
