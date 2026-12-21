"""Render the README figures with Pillow. Run from the repo root."""
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path
out = Path(__file__).parent
navy, mint, grey, white, red = '#10283F','#69E6BE','#BCCDDC','#F5FAFF','#FFA48B'
def start(h):
    global im, d
    im = Image.new('RGB',(2160,h*2),navy)
    d = ImageDraw.Draw(im)
def text(x,y,line,size=22,color=white,bold=False,limit=1030):
    font = ImageFont.truetype('segoeuib.ttf' if bold else 'segoeui.ttf',size*2)
    assert x+d.textlength(line,font=font)/2<=limit, line
    d.text((x*2,y*2),line,font=font,fill=color,anchor='lt')
def rect(x,y,w,h,color):
    d.rounded_rectangle((2*x,2*y,2*(x+w),2*(y+h)),radius=min(16,h),fill=color)
def save(name): im.save(out/(name+'.png'))
start(445)
text(42,34,'01   /   ONE QUERY, THREE APPROACHES',18,mint,True)
text(42,84,'“Find a child running by the sea.”',44,white,True)
for j,(a,b,c,e) in enumerate([
('Keyword search','Looks for shared words','child • running • sea','Returns matching text'),
('MiniLM','Compares meanings','“A kid jogs on a beach.”','Returns a ranked caption'),
('Generative AI','Writes a response','“Try the beach scene.”','Needs access to your clips')]):
    x=42+338*j
    rect(x,171,320,194,'#16474E' if j==1 else '#203D55')
    text(x+16,195,a,25,mint if j==1 else white,True,x+314)
    for y,s in [(242,b),(285,c),(326,e)]:text(x+16,y,s,20,white if y==285 else grey,False,x+315)
text(42,395,'Illustration only   /   A caption index connects these words to actual footage.',20,grey)
save('compare')
start(552)
text(42,34,'02   /   MEASURED RESULTS',18,mint,True)
for i,(title,rows,m,unit) in enumerate([
('First match correct   ·   Original gallery   ↑',[('Pretrained','45.79',grey),('JEPA, three epochs','39.38',red),('Contrastive','47.25',mint)],50,'%'),
('CPU search latency   ·   Batch one, p95   ↓',[('PyTorch FP32','143.17',red),('ONNX FP32','24.08',mint),('ONNX INT8','17.98',grey)],150,' ms')]):
    y=80+i*230
    text(42,y,title,27,white,True)
    for j,(a,b,col) in enumerate(rows):
        h=y+56+j*46
        text(42,h,a,21);rect(278,h,590,19,'#223E54');rect(278,h,int(float(b)/m*590),19,col)
        text(884,h,b+unit,21,col,True)
save('results')
start(370)
text(42,32,'03   /   PROPOSED LOCAL ASSISTANT',18,mint,True)
text(42,80,'Where MiniLM fits',37,white,True)
for j,(a,b,e) in enumerate([('01   /   INPUT','Ask','Local query'),('02   /   TESTED','Retrieve','Rank captions'),('03   /   PLANNED','Generate','Draft with sources'),('04   /   PLANNED','Verify','Check citations')]):
    x=42+j*255
    rect(x,150,230,130,'#16474E' if j==1 else '#203D55')
    text(x+14,167,a,16,mint,True,x+225);text(x+14,201,b,26,white,True,x+225);text(x+14,244,e,20,grey,False,x+225)
text(42,312,'CPU and GPU retrieval were benchmarked. Local answer generation remains untested.',21,grey)
save('roadmap')

# Local CPU comparison. Read every plotted value from the recorded benchmark.
import json
bench=json.loads((out.parents[1]/'artifacts/snapdragon/comparison.json').read_text())
start(860)
text(42,35,'LOCAL CPU    /    SNAPDRAGON X    /    FOUR THREADS',18,mint,True)
text(42,82,'Same top five on all 9,997 queries',40,white,True)
for j,(metric,title,unit,limit,prec) in enumerate([
 ('p95','Search latency at p95   ·   lower is better',' ms',24,2),
 ('qps','Queries per second   ·   higher is better','',220,1),
 ('peak_mib','Peak working set   ·   lower is better',' MiB',620,1)]):
 y=166+j*208
 text(42,y,title,25,white,True)
 for i,(k,name,color) in enumerate([('torch','PyTorch x64',grey),('ort','ONNX x64','#80B9F3'),('native','ONNX ARM64',mint)]):
    h=y+52+43*i
    v=bench[k][metric]
    text(42,h,name,21)
    rect(249,h,590,19,'#253E55')
    rect(249,h,round(v/limit*590),19,color)
    text(861,h,f'{v:.{prec}f}'+unit,21,color,True)
text(42,796,'1,000 timed searches   /   5,000 indexed captions   /   x64 runs used Windows emulation',20,grey)
save('snapdragon')
