from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor as C
import re,pathlib
for f,n in [('S','segoeui'),('B','segoeuib')]:fm.registerFont(TTFont(f,'C:/Windows/Fonts/'+n+'.ttf'))
fm.registerFontFamily('S',normal='S',bold='B')
raw=pathlib.Path('MiniLM-report.md').read_text(encoding='utf-8-sig').splitlines()
p=[l for l in raw if l and not l.startswith('|')]
tables=re.findall(r'(?:^\|.*\n)+','\n'.join(raw),re.M)
c=Canvas('MiniLM-report.pdf',pagesize=(600,842));c.setTitle('MiniLM | Retrieval, performance and readiness')
N='#132E44';T='#007767';R='#BB462D';G='#50697B';L='#EAF1F4';W='#FFFFFF';A='#97E8CD'
def box(x,y,w,h,col):
 c.setFillColor(C(col));c.rect(x,842-y-h,w,h,fill=1,stroke=0)
def txt(x,y,s,size=10,col=N,b=False,right=False):
 f='B' if b else 'S';c.setFont(f,size);c.setFillColor(C(col))
 if fm.stringWidth(s,f,size)>(x-37 if right else 566-x):print('wide',s)
 (c.drawRightString if right else c.drawString)(x,842-y,s)
def para(s,size=10.6):
 global y
 if isinstance(s,int):s=p[s]
 s=re.sub(r'\*\*(.*?)\*\*',r'<b>\1</b>',s)
 q=Paragraph(s,ParagraphStyle('body',fontName='S',fontSize=size,leading=size*1.42,textColor=C(N)))
 h=q.wrap(516,800)[1];q.drawOn(c,42,842-y-h);y+=h+11
def page(k,title,sub):
 global y
 if c.getPageNumber()>1:pass
 box(0,0,600,6,T);txt(42,39,'MINILM    /    RESEARCH REVIEW',9,T,True);txt(558,39,k,9,G,True,True)
 txt(42,85,title,24,N,True);y=101;para(sub,11.5)
 c.bookmarkPage(k);c.addOutlineEntry(title,k)
def end(src):
 print(c.getPageNumber(),round(y))
 box(42,793,516,1,L);txt(42,811,src,8.3,G);txt(558,811,'%02d   /   14'%c.getPageNumber(),9,T,True,True);c.showPage()
def label(s):
 global y
 y+=15;txt(42,y,s,12,T,True);y+=10
def bars(title,rows,m,unit='',target=None):
 global y
 label(title);h=len(rows)*25+20;box(42,y,516,h,'#F3F7F8')
 for i,(s,v,col) in enumerate(rows):
  z=y+12+i*25;txt(53,z+10,s,9.6,N,True);box(216,z,249,12,'#DFE9ED');box(216,z,float(v)/m*249,12,col);txt(545,z+10,str(v)+unit,10,col,True,True)
 if target:box(216+249*target/m,y+5,1.3,h-10,N)
 y+=h+13
def table(i,widths,ht=22,sz=9):
 global y
 for j,line in enumerate(tables[i].strip().splitlines()):
  if j==1:continue
  box(42,y,516,ht,N if not j else L if j%2==0 else '#F7F9FA');x=42
  for a,w in zip(line.strip('|').split('|'),widths):
   a=a.strip().replace('**','').replace('rejected for this recipe','rejected')
   if fm.stringWidth(a,'B',sz)>w-9:print('cell',a)
   txt(x+5,y+ht*.66,a,sz,W if not j else N,not j);x+=w
  y+=ht
 y+=10
def body(*ids):
 for i in ids:para(i)
def flow(rows):
 global y
 for j,(a,b,d) in enumerate(rows):
  x=42+174*j;box(x,y,168,76,L);txt(x+10,y+18,a,8.5,G,True);txt(x+10,y+44,b,16,T,True);txt(x+10,y+62,d,9,N)
 y+=92
box(0,0,600,310,N);txt(42,46,'RESEARCH REVIEW     /     21 DECEMBER 2026',10,A,True)
txt(42,116,'MiniLM',48,W,True);txt(42,157,'From retrieval loss to recovery',26,W,True)
txt(42,196,'What failed, what improved and what remains untested',13,A)
for j,(a,b) in enumerate([('−6.41 pp','JEPA vs. pretrained'),('+1.46 pp','Contrastive vs. pretrained'),('−83.2%','CPU p95 latency')]):
 txt(42+j*175,256,a,23,W,True);txt(42+j*175,278,b,9.5,A)
y=330
bars('First-result accuracy on the original caption gallery',[('Pretrained MiniLM','45.79',G),('JEPA, three epochs','39.38',R),('Contrastive training','47.25',T)],50,'%')
body(4);label('Recommendation');body(3)
label('Reading guide');para('02  Milestone register     /     03–07  Training and GPU results     /     08–09  CPU benchmarks<br/>10  Memory correction     /     11  Integration and editor pilot     /     12  Release and evidence     /     13  Local AI tests     /     14  Snapdragon results')
end('COCO caption retrieval    /    13 milestones    /    Saved experiment results')
page('OVERVIEW','Project milestones','All eight original experiments are complete. The outcomes below distinguish a finished test from a passed target.')
table(0,[164,139,213],25,8.6);label('Evaluation design');body(8,9);end('Sources 01–09    /    Evidence index on page 12')
page('01    /    HYPOTHESIS','More training deepened the loss','Three epochs of predictive training reduced first-result accuracy by 6.41 percentage points against pretrained MiniLM.')
body(11);bars('R@1   /   Original gallery, higher is better',[('Pretrained','45.79',G),('Matched, one epoch','39.94',R),('Mismatched, one epoch','42.16',G),('Matched, three epochs','39.38',R),('Mismatched, three epochs','40.17',G)],50,'%')
body(12,13,14,15);end('Sources 01–02    /    2,000 images and 10,001 captions')
page('02    /    RECOVERY','Contrastive training recovered accuracy','R@1 rose 7.87 points from the failed run. The matched comparison found no measurable benefit from adding JEPA back.')
bars('R@5   /   Recovery against the original baseline',[('Pretrained','68.78',G),('Three-epoch JEPA','60.86',R),('Contrastive','69.42',T)],75,'%');table(1,[265,80,80,91]);label('How the training signal changed');body(17,18,19,20);end('Source 03    /    Paired bootstrap over image groups')
page('03–04    /    REPLICATION','Stable results missed the target','The mean gain missed the threshold by 0.046 percentage points. The fresh gallery also gave Qwen a small lead at rank one.')
bars('R@1 gain over pretrained   /   Vertical line marks +1.00 pp',[('Seed 42, rounded','0.94',T),('Seed 123, rounded','0.96',T),('Seed 456, rounded','0.97',T),('Mean, unrounded inputs','0.954',R)],1.1,' pp',1)
body(22,23);label('04   /   Qwen and MiniLM on the same gallery');table(3,[260,85,85,86]);body(25,26,27);end('Source 04    /    2,000 fresh images and 9,997 captions')
page('05    /    GPU','MiniLM cut GPU search time','On the same T4 GPU, the p95 time for full-width Qwen was 4.73 times the MiniLM result.')
bars('Single-query p95   /   Lower is better',[('Qwen, 1,024 dimensions','106.07',G),('Qwen, 384 dimensions','107.56',G),('MiniLM, 384 dimensions','22.42',T)],115,' ms')
table(4,[127,92,92,92,113],24,8.6);body(29,30,31,32);end('Source 05    /    T4 GPU, FP16, 600 queries and 5,000 documents')
page('06    /    RANKING','Keyword fusion weakened retrieval','BM25 keyword search and MiniLM each returned 100 candidates. Combining their rankings pushed relevant captions down the list.')
bars('Seed 42   /   Accuracy before and after fusion',[('Dense R@1','47.01',T),('Fused R@1','42.38',R),('Dense R@5','69.89',T),('Fused R@5','65.82',R)],75,'%')
body(34,35,36);end('Source 06    /    Exploratory reuse of the confirmation gallery')
page('07–08    /    CPU','ONNX brought p95 below 100 ms','The 95th percentile fell by 119.09 ms. First-place and top-five recall matched the fine-tuned PyTorch model at reported precision.')
bars('CPU p95   /   Vertical line marks the 100 ms target',[('Pretrained PyTorch','145.06',R),('Fine-tuned PyTorch','143.17',R),('ONNX FP32','24.08',T)],155,' ms',100)
body(38,39,40);label('08   /   Same weights, different runtime');body(42,43);end('Source 07    /    Four CPU threads, batch one, 1,000 measured calls')
page('09    /    QUANTIZATION','INT8 traded recall for speed','Lower precision saved 6.10 ms at p95. The throughput improvement fell short of the proposed 1.5× minimum.')
bars('Queries per second   /   Vertical line marks 88.95 queries per second',[('Fine-tuned PyTorch','10.6',G),('ONNX FP32','59.3',T),('ONNX INT8','78.7',T)],95,'',88.95)
label('CPU comparison   /   Latency, memory and retrieval');table(5,[144,59,59,70,64,60,60],26,8.6)
body(45,46,47);label('How to interpret the trade-off');para('R@5 fell from 69.88% to 69.11%. For a five-result interface, inspect the queries where every usable result disappeared. A lower average response time cannot recover a missing clip.')
end('Source 07    /    Quality uses 9,997 captions, independently of the timing pool')
page('10    /    MEASUREMENT','The memory alarm was misleading','The first measurement reflected a parent process. Repeating the measurement per worker changed the conclusion for every configuration.')
bars('Peak resident memory   /   Vertical line marks 2 GiB',[('Invalid inherited reading','2.509',R),('Pretrained PyTorch','1.005',G),('Fine-tuned PyTorch','1.061',G),('ONNX FP32','0.987',T),('ONNX INT8','0.935',T)],2.7,' GiB',2)
body(49,50);label('Fresh-gallery reference scores');table(2,[245,54,54,54,50,59],21,8)
end('Sources 04 and 07    /    The reference scores are independent of the memory correction')
page('11–12    /    VALIDATION','From prototype to editor testing','Seven service tests passed. Three API tests were skipped. Neither result establishes how often an editor finds usable footage.')
box(42,y,361,27,T);box(403,y,155,27,G);txt(53,y+18,'7 passed',10,W,True);txt(416,y+18,'3 skipped',10,W,True);y+=43
body(52,53);label('12   /   Proposed pilot design');flow([('PARTICIPANTS','2 editors','Two project families'),('SEARCH COLLECTION','500','Descriptions'),('PILOT QUERIES','50','Human judgments planned')]);body(55,56,57);end('Sources 08–09    /    Pilot counts are planned, with no measured outcomes yet')
page('13    /    RELEASE','What remains before rollout','The next decision depends on API verification, target-device performance and editor judgments. Production outcomes remain unmeasured.')
flow([('01   /   INTEGRATION','Partial','Run the real model'),('02   /   PILOT','Pending','Obtain written approval'),('03   /   ROLLOUT','Pending','Validate and rehearse rollback')])
body(59,60,61,62);label('Evidence index   /   Local research archive')
para('Entries 01–07 refer to the extracted summary.md files under artifacts. The last two entries are the prototype test record and pilot plan. This review uses saved measurements.',9.6)
for j,s in enumerate(p[-9:]):
 txt(42,y+10,'%02d'%(j+1),9,T,True);txt(74,y+10,s.split('[')[1].split(']')[0] if j<7 else s.split('](')[-1][:-1],9.4,N);y+=16
end('MiniLM    /    Research and engineering review');page('PROPOSED TESTS    /    LOCAL AI','From search to conversation','Could a local assistant match ChatGPT on a specific editing task? The answer depends on how well it retrieves evidence, writes replies and handles follow-ups.')
body(64)
flow([('MEASURED','Retrieve','MiniLM ranks text'),('PROPOSED','Generate','Local model cites evidence'),('PROPOSED','Compare','Blind review by editors')])
body(65,66,67,68,69)
end('Proposed evaluation    /    Only retrieval has been benchmarked')
import json
local=json.loads(pathlib.Path('../artifacts/snapdragon/comparison.json').read_text())
page('LOCAL CPU    /    SNAPDRAGON X','Faster search, identical top five','The trained seed-42 model returned the same five captions in the same order on all 9,997 evaluation queries. Native ONNX handled 3.87 times as many queries per second as PyTorch x64.')
for metric,title,maximum,unit,digits in [('p95','Single-query p95   /   Lower is better',24,' ms',2),('qps','Queries per second   /   Higher is better',220,'',1),('peak_mib','Peak working set   /   Lower is better',620,' MiB',1)]:
 rows=[(name,f'{local[key][metric]:.{digits}f}',color) for key,name,color in [('torch','PyTorch x64',G),('ort','ONNX FP32 x64','#32649D'),('native','ONNX FP32 ARM64',T)]]
 bars(title,rows,maximum,unit)
para('<b>What changed.</b> Both x64 runtimes used Windows emulation. Switching to ONNX within x64 reduced p95 by 64.6%. Native ARM64 also changed runtime version. Compared with PyTorch x64, peak memory fell 55.2%. At p99, x64 ONNX was slightly faster than native ONNX (9.31 vs. 9.88 ms).',10)
para('<b>Quality.</b> All three CPU runs scored 46.9975% R@1, 69.8792% R@5 and 0.576040 MRR on 2,000 image groups. The full T4 training run reproduced the archived seed-42 scores. CPU and GPU scores differ slightly.',10)
para('<b>Method.</b> Each backend ran in a fresh process with four inference threads. After 20 warm-ups, 1,000 individual queries searched 5,000 indexed captions. Timing included tokenization and ranking. Peak memory included loading and indexing. This single laptop run excludes startup from latency and cannot predict production load.',10)
end('Sources    /    artifacts/snapdragon/comparison.json    +    artifacts/full-t4/metrics.json')
c.save()
