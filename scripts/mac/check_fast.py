"""fast_qwen4 검증: 같은 토큰열을 원래 경로와 빠른 경로에 넣어 logit 차이와 속도를 비교한다.

  python scripts/mac/check_fast.py work/models/qwen4-8bit [long] [q4] [adapter=work/adapters/langleak_lpfchan]

NOISE FLOOR는 원래 코드끼리 디코딩 경로와 전체 입력 경로를 비교한 값이다. 빠른 경로의 KL이 이와 비슷해야 한다.
"""
import sys,time; sys.path.insert(0, "scripts/mac")
import fast_qwen4 as F, mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
model,tok=load(sys.argv[1],adapter_path=next((x[8:] for x in sys.argv if x.startswith('adapter=')),None)); q4="q4" in sys.argv
if q4: F.quantize_experts(model,4)
ids=tok.apply_chat_template([{"role":"user","content":"한국의 사계절을 계절별 날씨, 대표 음식, 즐길 거리로 나누어 자세히 설명해줘."}],add_generation_prompt=True,return_dict=False,enable_thinking=False)
if "long" in sys.argv:
    para="제{n}조(점검) 설비 담당자는 매일 작업 시작 전에 압력계, 온도계, 유량계의 지시값을 확인하고 기준 범위를 벗어나면 즉시 운전을 멈춘 뒤 관리자에게 보고한다. 점검 결과는 점검표에 기록하며, 이상이 반복되면 원인 분석 보고서를 작성해 다음 주 정기 회의에서 공유한다.\n"
    ids=tok.apply_chat_template([{"role":"user","content":"".join(para.format(n=i) for i in range(1,45))+"핵심을 항목별로 정리하고 개선 방안을 제시해줘."}],add_generation_prompt=True,return_dict=False,enable_thinking=False)
print("prompt",len(ids))
S=mx.new_stream(mx.gpu)
def run(name,force=None,n=200,reps=3):
    ts=[]
    for k in range(reps+1):
        c=make_prompt_cache(model); out=[]; lg=[]
        with mx.stream(S):
            y=mx.argmax(model(mx.array(ids)[None],cache=c)[:,-1],-1); mx.eval(y); t=time.perf_counter()
            for i in range(n):
                l=model((y if force is None else mx.array([force[i]]))[None],cache=c)[:,-1]; ny=mx.argmax(l,-1); mx.async_eval(ny)
                out.append(y.item()); y=ny
                if force is not None: lg.append(l.astype(mx.float32)); mx.async_eval(lg[-1])
            mx.eval(y); 
            if k: ts.append((time.perf_counter()-t)/n*1e3)
        if force is not None: return mx.concatenate(lg)
    ts.sort(); print(f"{name:30s} {ts[1]:.2f} ms {1000/ts[1]:.1f} tok/s [{1000/ts[-1]:.1f}-{1000/ts[0]:.1f}]",flush=True); return out
a=run("orig path + env"); la=run("",a)
full=model(mx.array(ids+a)[None])[0,len(ids):].astype(mx.float32); mx.eval(full)
F.apply(model); b=run("fast"); lb=run("",a)
p=lambda l:l-mx.logsumexp(l,-1,keepdims=True)
kl=(mx.exp(p(la))*(p(la)-p(lb))).sum(-1)
kn=(mx.exp(p(la))*(p(la)-p(full))).sum(-1); print("NOISE FLOOR orig decode vs orig full-forward: agree",(la.argmax(-1)==full.argmax(-1)).mean().item(),"KL",kn.mean().item(),kn.max().item())
print("same prefix",next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),200),"/200; teacher-forced argmax agree",(la.argmax(-1)==lb.argmax(-1)).mean().item(),"KL mean/max",kl.mean().item(),kl.max().item(), "active GB",mx.get_active_memory()/1e9)
