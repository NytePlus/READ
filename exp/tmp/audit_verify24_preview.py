# 实验目的：用已冻结的每档预测生成可离线切换权重、核对出处和逐段代价的预览。
# Number | Targets | Paths | Weights
#     24 |      25 |     5 |       9
"""Write a static local audit page. No API calls or external scripts."""

import csv
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(sys.argv[1])


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def records():
    data = {k: read("web24-" + k + ".csv") for k in ("positions", "sentences", "decisions", "systems")}
    data["weights"] = read("word/sweep.csv")
    data["locations"] = read("word/sweep_positions.csv")
    data["pred"] = list(map(json.loads, (ROOT / "word/predictions.jsonl").read_text().splitlines()))
    assert len(data["positions"]) == 25 and len(data["sentences"]) == len(data["pred"]) == 24
    assert len(data["decisions"]) == 87 * 5 and len(data["locations"]) == 25 * 9
    for row in data["sentences"]:
        proof = ROOT.parent / "word24/requests" / row["id"] / "proof.json"
        docs = json.loads(proof.read_text())["evidence"]
        row["citations"] = [d for d in docs if d["url"] and d["url"] in row["source"].split(" | ")]
        for d in row["citations"]:
            d.pop("snippet", None)
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")


PAGE = r"""<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>READ · Table 2 五路复选</title>
<style>
:root{--ink:#152d37;--teal:#00695b;--light:#e6f4ef;--red:#a5422b;--line:#d9e1df}
*{box-sizing:border-box}body{margin:0;background:#f5f7f6;color:var(--ink);font:15px/1.56 system-ui,sans-serif}
main{max-width:1270px;margin:auto;padding:32px 4vw 70px}h1,h2,p{margin:0 0 12px}h1{font-size:clamp(26px,4.4vw,42px);letter-spacing:-.03em}h2{font-size:19px;margin-top:20px}
small,.muted{color:#53686c}a{color:var(--teal)}section{background:white;border:1px solid var(--line);padding:20px;border-radius:15px;margin-top:18px}
button,select,input{font:inherit;color:inherit;border-radius:8px;padding:6px 11px;border:1px solid #b7c8c9;background:white;cursor:pointer}button:hover,.on{background:var(--teal);color:white}
.top{font:600 12px/2 ui-monospace,monospace;color:var(--teal);letter-spacing:1.8px}
.row,.pills{display:flex;flex-wrap:wrap;align-items:center;gap:8px}.row{justify-content:space-between}strong{color:var(--teal)}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}.stat{padding:16px;border-radius:10px;background:#f1f5f4}.stat:last-child{background:var(--light)}.stat b{display:block;font-size:28px;font-variant-numeric:tabular-nums}
.scroll{overflow:auto;max-height:520px;margin-top:12px}table{width:100%;border-collapse:collapse;white-space:nowrap;text-align:left;font-size:14px;font-variant-numeric:tabular-nums}
td,th{padding:8px;border-bottom:1px solid var(--line)}th{position:sticky;top:0;background:#edf2f1;font-weight:600}
.good{color:var(--teal);font-weight:600}.bad{color:var(--red)}tr[data-i]{cursor:pointer}tr.active,tr[data-i]:hover{background:#def1ed}
code{font:14px ui-monospace,monospace;overflow-wrap:anywhere}article{display:grid;grid-template-columns:148px 1fr;padding:9px 0;border-bottom:1px solid #eef0ef;overflow-wrap:anywhere}article b{color:#3b555b;font-size:14px}
.feature{background:var(--light);padding:10px;border-radius:8px}.winner{background:#e4f4ef}
@media(max-width:730px){main{padding:18px 10px}.grid{grid-template-columns:repeat(2,1fr)}section{padding:12px}article{display:block}article b{display:block}.stat{padding:10px}}
</style>
<main><div class="top">READ &nbsp; / &nbsp; TABLE 2 &nbsp; / &nbsp; DEEPSEEK FLASH</div>
<h1>从第五路候选到最终转写</h1>
<p>24 句 · 13 个词项 · 25 个位置 · 全文 643 词。第 21 句有两个位置。目标词按参考位置对齐计分。</p>
<section><div class="grid" id="stats"></div>
<h2>切换拼写加分 β</h2><div class="pills" id="weights"></div>
<p id="changes" style="margin:12px 0 0"></p>
<small>β 为 0 时使用原 REFLECT。每个修正词在同段只计一次，所有写出相同修正的路径同分受益。β 在这 24 句上选择，结果仅用于开发分析。</small></section>
<section><div class="row"><b>逐词对照</b><div class="pills">
<select id="filter" aria-label="筛选"><option value="all">所有位置</option><option value="missing">原四路均未命中</option><option value="changed">复选由错变对</option><option value="miss">当前仍错</option></select>
<select id="term" aria-label="目标词"><option value="">所有词项</option></select></div></div>
<small>点选行可查看原句、检索过程及 5 路代价。绿色为命中，棕色为未命中。</small>
<div id="list" class="scroll"></div></section>
<section id="detail"></section>
<section><b>方法与边界</b><p>用数据集此前最多 20 句和四路融合转写生成初稿，再用公开关键词与稳定短语查出处。过滤数据集镜像以及同当前句或初稿连续重合四词的检索片段。Flash 只核对有近似拼写证据的疑词，未通过核验的改动不采纳。</p>
<p>原四路输出 32 错，直接纠错稿 21 错，检索校稿 11 错。只留出目标词来选权重时命中 24/25，漏掉 zemstvos。检索策略与提示词均在本组开发，尚未做独立泛化测试。</p>
<small>只读快照。网页不请求网络，外链由你点击后打开。参考文本与目标词只在离线评估中使用。</small></section></main>
<script>
const D=DATASET, $=id=>document.getElementById(id), esc=s=>String(s??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
let beta='16',idx=18;
const th=xs=>'<thead><tr>'+xs.map(t=>'<th>'+esc(t)+'</th>').join('')+'</tr></thead>';
const cell=(v,ok)=>'<td class="'+(+ok?'good':'bad')+'">'+esc(v)+'</td>';
const line=(k,v,hi='')=>'<article class="'+hi+'"><b>'+esc(k)+'</b><div>'+v+'</div></article>';
const rate=n=>(100*n/643).toFixed(2)+'%';
function draw(){
 const cfg=D.weights.find(x=>x.weight===beta), loc=D.locations.filter(x=>x.weight===beta);
 const winners=D.pred.flatMap(p=>p.runs[beta].path);
 $('stats').innerHTML=[['四路覆盖','19 / 25'],['五路覆盖','25 / 25'],['最终命中',cfg.hits+' / 25'],['全文 WER',rate(cfg.errors)]].map(([label,value])=>'<div class="stat">'+label+'<b>'+value+'</b></div>').join('');
 $('changes').innerHTML='全文错词 <strong>'+cfg.errors+'</strong> / 643 &nbsp; · &nbsp; 第五路胜出 '+winners.filter(x=>x===4).length+' / '+winners.length+' 段 &nbsp; · &nbsp; '+(+cfg.hits===25?'全部目标命中':'未命中句子编号 '+cfg.missed);
 $('weights').innerHTML=D.weights.map(x=>'<button data-beta="'+x.weight+'" class="'+(x.weight===beta?'on':'')+'">'+x.weight+'</button>').join('');
 const shown=D.positions.map((p,i)=>i).filter(i=>{
 const p=D.positions[i],f=$('filter').value;
 return (!$('term').value||p.target===$('term').value)&&(f==='all'||(f==='missing'&&!+p.any4)||(f==='changed'&&!+p.unmodified_hit&&+loc[i].hit)||(f==='miss'&&!+loc[i].hit));
 });
 if(!shown.includes(idx))idx=shown[0];
 $('list').innerHTML=shown.length?'<table>'+th(['编号','参考词','四路覆盖','四路输出','直接修正','检索校稿','原 REFLECT','当前复选','原最小差'])+'<tbody>'+shown.map(i=>{
 const r=D.positions[i];return '<tr tabindex="0" data-i="'+i+'" class="'+(i===idx?'active':'')+'"><td>'+r.number+'</td><td>'+esc(r.target)+'</td>'+cell(+r.any4?'是':'否',r.any4)+['four','direct','extra','unmodified'].map(k=>cell(r[k],r[k+'_hit'])).join('')+cell(loc[i].selected,loc[i].hit)+'<td>'+esc(r.min_original_gap)+'</td></tr>'
 }).join('')+'</tbody></table>':'当前筛选下没有位置。';
 if(!shown.length){$('detail').hidden=true;return}
 $('detail').hidden=false;
 const r=D.positions[idx],s=D.sentences[+r.number-1],pred=D.pred[+r.number-1];
 let t='<div class="top">UTTERANCE '+r.number+' / '+esc(r.id)+'</div><h2>'+esc(r.target)+' · β = '+beta+'</h2>';
 t+=line('原四路', ['large-v3','medium','nemo','omni'].map(k=>esc(k)+' · '+esc(r[k])).join('　'));
 t+=line('四路融合输入',esc(s.four))+line('Flash 直接修正',esc(s.direct))+line('模型检索',s.query?esc(s.query):'工具参数未通过校验，使用独立短语检索')+line('短语检索',esc(s.phrase));
 const sources=s.citations.filter(d=>/^https?:\/\//.test(d.url)).map(d=>'<a href="'+esc(d.url)+'" target="_blank" rel="noreferrer noopener">'+esc(d.title)+'</a>').join('<br>');
 t+=line('核验依据',sources||'没有进入逐词核验的来源，沿用直接修正稿。')+line('核验通过',esc(s.verified||'无额外替换'))+line('第五路',esc(s.extra))+line('原 REFLECT',esc(s.unmodified))+line('当前输出',esc(pred.runs[beta].text),'feature')+line('参考 · 仅评分',esc(s.reference));
 t+='<h2>片段代价 · 越低越好</h2><small>加分拼写为 '+esc(pred.edits.join('、')||'无')+'。原代价包含声学项、加权语言项和长度项。绿色行是当前胜者。</small>';
 t+='<div class="scroll"><table>'+th(['段','系统','声学代价','语言 NLL','原代价','减去','当前代价','片段'])+'<tbody>';
 for(let e of D.decisions.filter(e=>e.number===r.number)){
 const benefit=e.credit*beta/16,price=Number(e.original_cost);
 const k=['large-v3','medium','nemo','omni','Flash'].indexOf(e.system);
 t+='<tr class="'+(pred.runs[beta].path[+e.segment]===k?'winner':'')+'">'+[+e.segment+1,e.system,(+e.acoustic).toFixed(3),(+e.nll).toFixed(3),price.toFixed(3),benefit,(price-benefit).toFixed(3),e.text||'∅'].map(x=>'<td>'+esc(x)+'</td>').join('')+'</tr>'
 }
 $('detail').innerHTML=t+'</tbody></table></div>';
}
for(let word of [...new Set(D.positions.map(r=>r.target))].sort())$('term').append(new Option(word,word));
$('filter').onchange=$('term').onchange=draw;
$('weights').onclick=e=>{if(e.target.dataset.beta){beta=e.target.dataset.beta;draw()}};
function choose(e){const row=e.target.closest('[data-i]');if(row){idx=+row.dataset.i;draw();$('detail').scrollIntoView({block:'start'})}}
$('list').onclick=choose;$('list').onkeydown=e=>{if(e.key==='Enter')choose(e)};
draw();
</script></html>"""

page = ROOT / "web24.html"
page.write_text(PAGE.replace("DATASET", records()))
with zipfile.ZipFile(ROOT / "web24.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for path in sorted(ROOT.glob("web24-*.csv")) + [
        page,
        ROOT / "scorer_input.jsonl",
        ROOT / "word/predictions.jsonl",
        ROOT / "word/sweep_positions.csv",
    ]:
        z.write(path, path.name)
    z.write(Path(__file__).resolve().parents[2] / "eval" / "lexical.py", "rescore.py")
    z.writestr(
        "README.txt",
        "Python 3.10+, standard library only.\n"
        "python rescore.py --spelling-weight 16 < scorer_input.jsonl > output.jsonl\n"
        "Use weight 0 for the original costs. Compare with predictions.jsonl. "
        "Path indices: 0 large-v3, 1 medium, 2 NeMo, 3 Omni, 4 Flash.\n"
        "Open web24.html for the interactive Chinese review. This is a development set.\n",
    )
