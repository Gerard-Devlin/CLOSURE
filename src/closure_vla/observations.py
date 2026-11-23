import hashlib
import json
import numpy as np
import torch

SUITES = ('libero_spatial','libero_object','libero_goal','libero_10')


def fingerprint(x):
    return hashlib.sha256(x.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def read_frame(r):
    fields=('rgb','wrist','state','metadata_json')
    with np.load(r['frame'],allow_pickle=False) as z:
        if 'layout_json' in z:
            layout=json.loads(str(z['layout_json']))
            blob=z['blob']
            data={k:np.frombuffer(blob[v['offset']:v['offset']+v['bytes']],np.dtype(v['dtype']))
                       .reshape(v['shape']).copy() for k,v in layout.items() if k in fields}
        else:
            data={k:z[k] for k in fields}
    language=json.loads(str(data['metadata_json'].reshape(-1)[0]))['language']
    obs=dict(full_image=data['rgb'],wrist_image=data['wrist'],state=data['state'])
    for k,x in obs.items():
        assert hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==r['input_sha256'][k]
    assert hashlib.sha256(language.encode()).hexdigest()==r['language_sha256']
    return language,obs


def capture_dense(rt,cfg,model,head,proprio,noise,processor,r):
    language,obs=read_frame(r)
    core=model.language_model.model
    captures=[]

    def collect(_, args, kw):
        assert not args and kw.get('past_key_values') is None and not kw.get('use_cache')
        captures.append((kw['inputs_embeds'].detach(),kw.get('attention_mask')))

    with core.register_forward_pre_hook(collect,with_kwargs=True):
        action=rt.get_action(cfg,model,dict(obs,state=obs['state'].copy()),language,processor=processor,
                            action_head=head,proprio_projector=proprio,noisy_action_projector=noise,use_film=False)
    assert len(captures)==1
    h,mask=captures[0]
    act=np.asarray(action,dtype=np.float64)
    assert act.shape==(8,7) and np.isfinite(act).all()
    return h,mask,act


def actions(core,model,head,h,slots,unnorm):
    chosen=core.norm(h).index_select(1,slots)
    assert chosen.shape[1]==56
    pred=head.predict_action(chosen).reshape(8,7).float().cpu().numpy()
    return np.asarray(model._unnormalize_actions(pred,unnorm),dtype=np.float64)


def metrics(rt,cfg,pred,dense):
    d=pred-dense
    gripper=lambda x: np.array([rt._process_action(row.copy(),cfg.model_family)[6] for row in x])
    return dict(mae=float(np.abs(d).mean()),max_abs=float(np.abs(d).max()),
                peak_xyz=float(np.linalg.norm(d[:,:3].cumsum(0),axis=-1).max()),
                gripper_flips=int(np.count_nonzero(gripper(pred)!=gripper(dense))))

