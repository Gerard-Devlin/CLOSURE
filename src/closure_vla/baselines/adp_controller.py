"""Compile the pinned author's controller verbatim, with native action windows."""
import ast
import hashlib
from pathlib import Path
from types import SimpleNamespace
import numpy as np

CONFIG=dict(qk_keep_enabled=True,qk_layer=0,qk_debug=False,qk_log_topk=16,
    use_dynamic_visual_strategy=True,decision_method='adjacent',adjacent_variant='extrema',
    adjacent_extrema_window=3,adjacent_lookback=2,adjacent_last_state=False,initial_state=0,
    delta_method='net',L_eff=.15,min_delta_pos=0.,min_delta_rot=0.,hysteresis_up=0.,hysteresis_down=0.,tol_equal=0.,
    limit_consecutive_pruned_enabled=True,limit_max_consecutive_pruned=3)

def _pinned(path, digest, encoding):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f"Use the pinned VLA-ADP checkout for {path.name}")
    return payload.decode(encoding)


def create_controller(adp_source):
    root=Path(adp_source).resolve()
    source=root/'experiments/robot/libero/run_libero_eval_prune_v2.py'
    tree=ast.parse(_pinned(source, '1040d1c010a45c05c02b92c11d8dc021c351b176392acc1c3352f14748b1fe6b', 'utf-8-sig'))
    fn=next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='_run_one_episode')
    cls=next(x for x in fn.body if isinstance(x,ast.ClassDef) and x.name=='_OnlineStrategyController')
    # Quaternion conversion is used for stored rotation observations even
    # though the released net-motion gate uses translation alone.
    util=root/'experiments/robot/libero/libero_utils.py'
    helper_source = _pinned(util, 'a62861c87589a4553963c86d34aca3a4167c3ea95bcd800dced2a1e4fa3c5eeb', 'utf-8')
    helper=next(x for x in ast.parse(helper_source).body if isinstance(x,ast.FunctionDef) and x.name=='quat2axisangle')
    namespace={'np':np,'cfg':SimpleNamespace(**CONFIG)}
    import math
    namespace['math']=math
    exec(compile(ast.fix_missing_locations(ast.Module(body=[helper,cls],type_ignores=[])),str(source),'exec'),namespace)
    result=namespace['_OnlineStrategyController']()
    result.source_sha256=hashlib.sha256(source.read_bytes()).hexdigest()
    return result
