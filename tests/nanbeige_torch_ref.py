# Independent PyTorch float32 reference of NanbeigeForCausalLM (modeling_nanbeige.py semantics, per-pass K/V as in a full recompute)
import json, os, torch, glob, sys
from safetensors import safe_open
P=os.environ['TQLLM_NANBEIGE_HF']  # the HF folder (Nanbeige/Nanbeige4.3-3B)
c=json.load(open(P+'/config.json'))
W={}
for f in sorted(glob.glob(P+'/*.safetensors')):
    with safe_open(f,'pt') as s:
        for k in s.keys(): W[k]=s.get_tensor(k).float()
L,H,NH,NKV,HD=c['num_hidden_layers'],c['hidden_size'],c['num_attention_heads'],c['num_key_value_heads'],c['head_dim']
eps=c['rms_norm_eps']; loops=c['num_loops']; theta=c['rope_theta']
def rms(x,w): return w*(x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+eps))
inv=1.0/(theta**(torch.arange(0,HD,2).float()/HD))
def rot(x,pos):  # x [T,heads,HD], NeoX rotate_half
    f=torch.outer(pos.float(),inv); emb=torch.cat([f,f],-1); cos,sin=emb.cos()[:,None],emb.sin()[:,None]
    h=HD//2; r=torch.cat([-x[...,h:],x[...,:h]],-1); return x*cos+r*sin
def forward(ids):
    T=len(ids); pos=torch.arange(T); x=W['model.embed_tokens.weight'][ids]
    mask=torch.triu(torch.full((T,T),float('-inf')),1)
    for _ in range(loops):
        for l in range(L):
            p=f'model.layers.{l}.'
            h=rms(x,W[p+'input_layernorm.weight'])
            q=(h@W[p+'self_attn.q_proj.weight'].T).view(T,NH,HD); k=(h@W[p+'self_attn.k_proj.weight'].T).view(T,NKV,HD); v=(h@W[p+'self_attn.v_proj.weight'].T).view(T,NKV,HD)
            q,k=rot(q,pos),rot(k,pos); k=k.repeat_interleave(NH//NKV,1); v=v.repeat_interleave(NH//NKV,1)
            a=torch.einsum('qhd,khd->hqk',q,k)/HD**0.5+mask; a=a.softmax(-1)
            o=torch.einsum('hqk,khd->qhd',a,v).reshape(T,NH*HD)
            x=x+o@W[p+'self_attn.o_proj.weight'].T
            h=rms(x,W[p+'post_attention_layernorm.weight'])
            x=x+(torch.nn.functional.silu(h@W[p+'mlp.gate_proj.weight'].T)*(h@W[p+'mlp.up_proj.weight'].T))@W[p+'mlp.down_proj.weight'].T
        x=rms(x,W['model.norm.weight'])
    return x@W['lm_head.weight'].T
ids=json.load(open(os.environ['TQLLM_NANBEIGE_PROMPT_JSON']  # {"ids": [...]}))['ids']
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(P)
out={"ids":ids,"positions":[]}; cur=list(ids)
with torch.no_grad():
    for step in range(9):
        lg=forward(cur)[-1]; top=torch.topk(lg,8)
        out["positions"].append({"n":len(cur),"top_ids":top.indices.tolist(),"top_logits":[round(x,5) for x in top.values.tolist()]})
        nxt=int(lg.argmax()); cur.append(nxt); print(step,nxt,repr(tok.decode([nxt])),flush=True)
        if step==0: lg.numpy().astype('float32').tofile(os.environ.get('TQLLM_NANBEIGE_OUT','/tmp')+'/logits_last.f32')
out["greedy"]=cur[len(ids):]
json.dump(out,open(os.environ.get('TQLLM_NANBEIGE_OUT','/tmp')+'/torch_ref.json','w')); print("done")
