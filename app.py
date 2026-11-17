"""Command line training, evaluation, and offline HTML report."""
from __future__ import annotations

import argparse
import csv
import html
import json
from pathlib import Path
import numpy as np
from thermal import generate_dataset, load_dataset, analyze


def heatmap(values, vmin, vmax, title):
    h,w = values.shape; rects=[]
    for y in range(h):
        for x in range(w):
            a=float(np.clip((values[y,x]-vmin)/max(vmax-vmin,1e-9),0,1))
            stops=[(18,32,64),(16,137,150),(251,202,85),(236,83,76)]
            p=a*(len(stops)-1); i=min(int(p),len(stops)-2); mix=p-i
            color=tuple(round(stops[i][k]*(1-mix)+stops[i+1][k]*mix) for k in range(3))
            rects.append(f'<rect x="{x*7}" y="{y*7}" width="7.1" height="7.1" fill="rgb{color}"/>')
    return f'<figure><figcaption>{html.escape(title)}</figcaption><svg role="img" aria-label="{html.escape(title)}" viewBox="0 0 {w*7} {h*7}">'+''.join(rects)+f'</svg><small>{vmin:.2f}–{vmax:.2f} °C</small></figure>'


def score_plot(scores, labels, threshold):
    maximum=max(float(max(scores))*1.1, threshold*1.2, 1e-9)
    width,height=920,250
    circles=[]
    for i,(v,y) in enumerate(zip(scores,labels)):
        x=50+i*830/max(len(scores)-1,1); sy=205-float(v)*170/maximum
        circles.append(f'<circle cx="{x:.2f}" cy="{sy:.2f}" r="3.4" fill="{"#ef6a5b" if y else "#0d9488"}"><title>Frame {i}: {float(v):.4f} °C; label {y}</title></circle>')
    line=205-threshold*170/maximum
    return f'<svg role="img" aria-label="PCA residual scores" viewBox="0 0 {width} {height}"><path d="M50 25 V205 H890" stroke="#c1c8d2" fill="none"/><line x1="50" x2="890" y1="{line}" y2="{line}" stroke="#8863bf" stroke-dasharray="6 5"/><text x="55" y="20">Residual RMSE (°C), teal=normal (0) / coral=anomaly (1)</text><text x="680" y="242">Independent test frame index</text><text x="58" y="{max(42,line-7)}">Threshold {threshold:.4f} °C</text>'+''.join(circles)+'</svg>'


def write_report(out, metrics, frames, model, scores, source):
    pred=[float(s)>metrics['pca']['threshold'] for s in scores]
    rows=[]
    for key,label in [('max_temperature','Maximum temperature baseline'),('pca','Normal-only PCA reconstruction')]:
        m=metrics[key]; auc='N/A' if m['auroc'] is None else f"{m['auroc']:.3f}"
        rows.append(f'<tr><td>{label}</td><td>{m["precision"]:.3f}</td><td>{m["recall"]:.3f}</td><td>{m["f1"]:.3f}</td><td>{auc}</td><td>{m["tp"]}/{m["fp"]}/{m["tn"]}/{m["fn"]}</td></tr>')
    chosen=[i for i,f in enumerate(frames) if not f.label][:2]+[i for i,f in enumerate(frames) if f.label][:4]
    cards=[]
    reconstructed={i:model.reconstruct(frames[i].values.reshape(1,-1)).reshape(frames[i].values.shape) for i in chosen}
    display_min=min(min(float(frames[i].values.min()),float(reconstructed[i].min())) for i in chosen)
    display_max=max(max(float(frames[i].values.max()),float(reconstructed[i].max())) for i in chosen)
    residuals={i:np.abs(frames[i].values-reconstructed[i]) for i in chosen}
    error_max=max(float(e.max()) for e in residuals.values())
    for i in chosen:
        f=frames[i]; recon=reconstructed[i]
        cards.append(f'<article><h3>{html.escape(f.name)}</h3><p>Truth: {f.label} · predicted: {int(pred[i])} · residual: {scores[i]:.4f} °C</p><div class="maps">'+heatmap(f.values,display_min,display_max,'Input temperature')+heatmap(recon,display_min,display_max,'PCA reconstruction')+heatmap(residuals[i],0,error_max,'Absolute residual')+'</div></article>')
    counts=metrics['counts']; m=metrics['pca']
    content=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Thermal Weld | Anomaly Lab</title>
<style>*{{box-sizing:border-box}}body{{margin:0;background:#f3f6fa;color:#17253d;font:15px/1.65 system-ui,'Malgun Gothic',sans-serif}}header{{background:#10233e;color:white;padding:48px max(5%,calc((100% - 1120px)/2))}}header span{{color:#72e2d5;letter-spacing:2px;font-size:12px}}h1{{font-size:36px;line-height:1.2;margin:14px 0}}header p{{max-width:900px;color:#d2ddeb}}main{{max-width:1180px;margin:auto;padding:30px}}.metrics,.maps{{display:grid;grid-template-columns:repeat(3,1fr);gap:16px}}.metric,section,article{{background:white;border:1px solid #dfe5ee;border-radius:14px;padding:24px;margin-bottom:22px}}.metric strong{{display:block;font-size:30px;color:#087b75}}section h2{{margin-top:0}}svg{{width:100%;display:block}}svg text{{font-family:system-ui;font-size:12px;fill:#526176}}table{{width:100%;border-collapse:collapse;font-size:14px}}td,th{{padding:12px;border-bottom:1px solid #e2e8f0;text-align:left}}th{{color:#51647b}}figure{{margin:0}}figcaption{{font-weight:600;font-size:13px;margin-bottom:8px}}small{{color:#607086}}.note{{border-left:4px solid #d89a35;padding-left:16px}}footer{{padding:20px;color:#6b7c91}}@media(max-width:700px){{.metrics{{grid-template-columns:1fr}}main{{padding:14px}}.maps{{gap:8px}}article{{padding:14px}}h1{{font-size:28px}}.table{{overflow:auto}}}}</style>
<header><span>ENGINEERING PORTFOLIO / 08</span><h1>Thermal Weld Anomaly Lab</h1><p>정상 온도 분포를 학습한 PCA 재구성과 최대 온도 기준선을 비교합니다. 이 보고서는 {html.escape(source)} 데이터의 계산 결과입니다.</p></header>
<main><div class="metrics"><div class="metric">Train / Calibration / Test<strong>{counts['train']} / {counts['calibration']} / {counts['test']}</strong>실험 그룹별로 분리한 입력</div><div class="metric">PCA components<strong>{metrics['components']}</strong>테스트 결과를 사용하지 않고 지정</div><div class="metric">Calibrated threshold<strong>{m['threshold']:.4f} °C</strong>정상 보정 샘플의 {metrics['calibration_quantile']*100:.0f} 백분위</div></div>
<section><h2>01 / Independent evaluation</h2><p class="note">데모는 합성 온도행렬입니다. 합성 데이터의 높은 점수는 실제 용접 불량 검출률이나 화재 예측 성능을 뜻하지 않습니다. 최대 온도가 낮은 국부 이상을 포함하도록 만든 예제이므로 두 방법의 일반적인 우열을 판단할 수 없습니다.</p><div class="table"><table><thead><tr><th>Method</th><th>Precision</th><th>Recall</th><th>F1</th><th>AUROC</th><th>TP/FP/TN/FN</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>
<section><h2>02 / Residual scores</h2>{score_plot(scores,[f.label for f in frames],m['threshold'])}</section>
<section><h2>03 / Reconstruction & residual maps</h2><p>입력/재구성의 색 범위는 동일합니다. 잔차 지도는 선택한 사례 사이에 공통 범위를 사용합니다. 잔차는 픽셀별 복원 오차이며, 결함 위치 정답으로 검증한 분할 결과가 아닙니다.</p></section>{''.join(cards)}
<section><h2>04 / Reproduce</h2><p><code>python app.py --demo --output output</code></p><p>결과: metrics.json, predictions.csv, pca_model.npz. 실제 온도행렬을 사용하는 경우 manifest의 실험 run_id를 기준으로 분리하고 계측 단위를 확인해야 합니다. JPEG 색상만으로 절대 온도를 추정하지 않습니다.</p></section><footer>Portfolio prototype · PCA is a linear unsupervised model · All assets generated locally</footer></main></html>'''
    (out/'report.html').write_text(content,encoding='utf-8')


def main():
    parser=argparse.ArgumentParser(description='Normal-only PCA thermal anomaly demonstration')
    parser.add_argument('--demo',action='store_true',help='Generate deterministic synthetic temperature matrices')
    parser.add_argument('--input',type=Path,help='Manifest CSV with file,split,label,run_id columns')
    parser.add_argument('--output',type=Path,default=Path('output'))
    parser.add_argument('--components',type=int,default=5)
    parser.add_argument('--quantile',type=float,default=.98)
    args=parser.parse_args()
    if args.demo and args.input:
        parser.error('--demo and --input are mutually exclusive')
    args.output.mkdir(parents=True,exist_ok=True)
    try:
        manifest=args.input or generate_dataset(args.output/'synthetic_data')
        frames=load_dataset(manifest)
        model,metrics,test,scores,baseline=analyze(frames,args.components,args.quantile)
    except (ValueError,OSError) as error:
        parser.error(str(error))
    metrics['data_origin']='external manifest (provenance provided by user)' if args.input else 'synthetic demonstration, not measured'
    (args.output/'metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    np.savez(args.output/'pca_model.npz',mean=model.mean,basis=model.basis,threshold=metrics['pca']['threshold'],shape=test[0].values.shape)
    with (args.output/'predictions.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.writer(f); writer.writerow(['frame','run_id','label','pca_score_c','pca_prediction','max_temp_c','max_temp_prediction'])
        for frame,s,b in zip(test,scores,baseline):
            writer.writerow([frame.name,frame.run_id,frame.label,float(s),int(s>metrics['pca']['threshold']),float(b),int(b>metrics['max_temperature']['threshold'])])
    write_report(args.output,metrics,test,model,scores,'외부 제공' if args.input else '합성 데모')
    print(json.dumps({'report':str((args.output/'report.html').resolve()),'pca_metrics':metrics['pca']},ensure_ascii=False,indent=2))


if __name__ == '__main__':
    main()
