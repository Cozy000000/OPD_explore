"""Offline controls for the exact continuous directional communication formula."""
from .analysis import read


def panel(root):
    if not (root/"directional.json").is_file():
        return ""
    record=next(z for z in read(root/"directional.json")["examples"] if z["n"]==z["m"]==512)
    n=record["n"]
    direct=n*4096
    q=record["Q"]
    up=record["P"]
    assert direct>q and up+q>direct
    def select(name,helper,options,value):
        labels="".join('<option value="'+str(i)+'"'+(' selected' if i==value else '')+'>'+str(x)+'</option>'
                       for i,x in options)
        return (f'<label>{helper}<select name="{name}" oninput="directionShow(this)" '
                f'aria-controls="reply-readout">{labels}</select></label>')
    controls="".join([
        select("teacher","教师宽度",[(i,f"{i:,}") for i in (4096,5120)],4096),
        select("sync","教师端要求",[(0,"无副本"),(1,"同步头梯度")],0),
        select("width","学生宽度",[(i,f"{i:,}") for i in (1024,2048,2560,4096)],1024),
        select("n","监督位置",[(i,f"{i:,}") for i in (128,394,395,512,592,1024,4096,8192,16384)],n),
        select("head","所需头梯度",list(zip(("frozen","A","B","both","dense"),
                 ("冻结","只求 A","只求 B","A 与 B","稠密头"))),"both"),
        select("rank","LoRA 秩",[(i,i) for i in (1,4,8,16,32,64,128)],8)])
    def line(name,label,amount):
        return (f'<div class="prob"><span>{label}</span><div class="track"><i data-fill="{name}" '
                f'style="width:{100*amount/(up+q):.6f}%"></i></div><b data-count="{name}">{amount:,}</b></div>')
    bars="".join([line("direct","传教师状态组",direct),line("q","最少回传",q),
                  line("up","为此向教师发送",up),line("total","此时双向合计",up+q)])
    return f"""<section class="policy direction" id="direction-panel">
<h3>给学生设置发送上限，看教师最少要回传多少</h3>
<p>词表 151,936。按单次精确反向 KL 的实数坐标计费，始终返回隐层梯度，省略可选损失标量。条件是当前头公开、一般位置、连续通信，输入可在联合开集内变化。</p>
<div class="choices">{controls}</div>
<label class="adjust">发送上限（状态份数）<input type="range" name="cap" min="0" max="{n}" value="{n}"
    aria-controls="reply-readout" oninput="directionShow(this)"><output data-cap>{n} / {n}</output></label>
<div id="reply-readout" aria-live="polite">{bars}
<p data-note>回传量最少时，回传节省 {(1-q/direct)*100:.2f}%，双向合计变化 {((up+q)/direct-1)*100:+.2f}%。</p></div>
<label class="adjust">学生发出单价<input type="range" name="price" min="0" max="3" value="1" step="0.01"
    aria-controls="price-decision" oninput="directionShow(this)"><output data-price>1.00</output></label>
<p id="price-decision" aria-live="polite">回传单价为 1。按当前价格和上限，最省的做法是只传教师状态。</p>
<p>每份等于一个学生隐状态的坐标数。同步选项要求教师也恢复相同的头梯度，首条基准计入这份成本。单价指每个实数坐标的相对价格。通信量与时延需分别评估。实际位宽、同步和计算重叠见下文。<a href="directional.md">方向预算的证明与反例</a> · <a href="mirrored.md">双端同步推导</a></p>
</section>"""


STYLE="""
.direction .choices{display:flex;flex-wrap:wrap;gap:8px 16px;margin:12px 0 18px}
.direction select{display:block;min-width:110px;padding:.5em;border:1px solid #9ab5bc;border-radius:4px;background:#fff;color:#173747}
.direction .adjust{display:flex;align-items:center;gap:10px;flex-wrap:wrap;font-weight:600;margin:16px 0}
.direction .adjust input{padding:0;flex:1;min-width:90px}
.direction .prob{grid-template-columns:108px minmax(22px,1fr) 100px;min-height:1.9em}
.direction .track i{height:100%;display:block;background:#217a70}
.direction .track i[data-fill=direct]{background:#788797}
.direction .track i[data-fill=up]{background:#bf6816}
.direction .track i[data-fill=total]{background:#315b88}
.direction b{text-align:right;font-weight:600}
.direction output{font-variant-numeric:tabular-nums;color:#074e5e}
.direction p[aria-live]{font-weight:600;color:#174857}
@media(max-width:480px){.direction{padding:12px}.direction .prob{grid-template-columns:98px minmax(20px,1fr) 81px;font-size:13px;gap:5px}}
"""


SCRIPT="""
function directionLaw(n,d,rank,head,cap,price,sync=false,t=4096) {
 const M=151935,u=M-d,units=Math.max(0,Math.min(n,Math.floor(cap)))
 const limit=units*d
 const dim=sync?{frozen:0,A:rank*d,B:rank*M,both:rank*(M+d-rank),dense:M*d}[head]:0
 const fee=Math.min(n*d,dim),direct=n*t,base=direct+fee,baseCost=direct+price*fee
 if(limit<fee) return {valid:false,fee,direct,base,units,q:null,up:null,total:null,priceCost:null}
 const m=units===n?n:Math.floor((limit-fee)/d)
 const k=Math.min(m,d),b=Math.min(m,rank),c=Math.min(u,rank)
 const extra={frozen:0,A:c*k,B:b*u,both:b*u+c*(k-b),dense:u*k}[head]
 const remote=(n-m)*t+m*d+extra
 const q=Math.min(direct,remote),up=q<direct?Math.min(n*d,m*d+fee):fee
 const cheap=price*up+q<baseCost
 return {valid:true,fee,direct,base,baseCost,q,up,total:q+up,cheap,priceCost:Math.min(baseCost,price*up+q),units,m}
}
function directionShow(input) {
 const box=input.closest('section')
 const field=name=>box.querySelector('[name="'+name+'"]')
 const num=name=>Number(field(name).value)
 const n=num('n'),cap=field('cap'),price=num('price'),head=field('head').value
 if(input.name==='n') {cap.max=String(n);cap.value=String(n)}
 field('rank').disabled=(head==='dense'||head==='frozen')
 field('sync').disabled=head==='frozen'
 const a=directionLaw(n,num('width'),num('rank'),head,num('cap'),price,num('sync')===1,num('teacher')||4096)
 const fmt=v=>v.toLocaleString('en-US')
 const write=(sel,v)=>{box.querySelector(sel).textContent=v}
 write('[data-cap]',fmt(a.units)+' / '+fmt(n))
 write('[data-price]',price.toFixed(2))
 for(const k of ['direct','q','up','total']) {
   const v=k==='direct'?a.base:a[k]
   write('[data-count="'+k+'"]',v===null?'—':fmt(v))
   box.querySelector('[data-fill="'+k+'"]').style.width=(100*(v||0)/Math.max(a.total||0,a.base)).toFixed(6)+'%'
 }
 if(!a.valid) {
   write('[data-note]','无法完成同步。学生至少需要发出 '+fmt(a.fee)+' 个坐标，当前上限为 '+fmt(a.units*num('width'))+'。')
   write('#price-decision','可提高限额，或取消对教师端输出头副本的要求。')
   return
 }
 const delta=100*(a.total/a.base-1)
 const note=a.fee?'基准包含学生发出的 '+fmt(a.fee)+' 个同步坐标。':''
 write('[data-note]',note+'回传量最少时，回传节省 '+(100*(1-a.q/a.direct)).toFixed(2)+'%，双向合计变化 '+
   (delta>0?'+':'')+delta.toFixed(2)+'%。')
 write('#price-decision','回传单价为 1。按当前价格和上限，'+(a.cheap?
   '交给教师 '+fmt(a.m)+' 个位置可节省 '+(100*(1-a.priceCost/a.baseCost)).toFixed(2)+'% 的加权成本。':
   (a.fee?'传教师状态并同步可达到最低加权成本。':'只传教师状态即可达到最低加权成本。')))
}
"""
