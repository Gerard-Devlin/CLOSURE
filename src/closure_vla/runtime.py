"""Portable I/O and pinned OFT runtime setup; no numerical method changes."""
import ast,hashlib,importlib,json,os,shutil,sys
from pathlib import Path

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()

def make_checkpoint_view(source,output):
    source=Path(source).resolve();dest=Path(output)/'model-view'/source.name
    dest.mkdir(parents=True,exist_ok=False)
    for p in source.iterdir():
        if not p.is_file() or '.back.' in p.name or p.name.startswith('.'):continue
        q=dest/p.name
        if p.suffix in ['.safetensors','.bin','.pt','.pth']:
            try:os.link(p.resolve(),q)
            except OSError:q.symlink_to(p.resolve())
        else:shutil.copyfile(p,q)
    if not (dest/'config.json').is_file():raise ValueError('Checkpoint has no config.json')
    return dest

def configure_libero(source,output,assets=None):
    root=Path(source).resolve()/'libero/libero'
    paths=dict(benchmark_root=root,bddl_files=root/'bddl_files',init_states=root/'init_files',assets=Path(assets).resolve() if assets else root/'assets',datasets=Path(output)/'unused-training-data')
    for name in ['bddl_files','init_states','assets']:
        if not paths[name].is_dir():raise FileNotFoundError('Missing LIBERO '+name+': '+str(paths[name]))
    dest=Path(output)/'libero-config';dest.mkdir()
    import yaml
    (dest/'config.yaml').write_text(yaml.safe_dump({k:str(v) for k,v in paths.items()}))
    os.environ['LIBERO_CONFIG_PATH']=str(dest)

def runtime_environment(output):
    os.environ.update(HF_MODULES_CACHE=str(output/'hf-modules'), HF_HOME=str(output/'cache/huggingface'),
        TRITON_CACHE_DIR=os.environ.get('TRITON_CACHE_DIR',str(output/'cache/triton')),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_DISABLE_IMPLICIT_TOKEN='1',
        MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',TOKENIZERS_PARALLELISM='false',TF_CPP_MIN_LOG_LEVEL='2',
        XDG_CACHE_HOME=str(output/'cache'),MPLCONFIGDIR=str(output/'cache/matplotlib'))

def load_runtime(runtime_root,libero_root,output,source_lock,assets=None):
    runtime_root=Path(runtime_root).resolve();libero_root=Path(libero_root).resolve();output=Path(output).resolve()
    lock=json.loads(Path(source_lock).read_text())
    for name,digest in lock['backbone']['critical_files'].items():
        if sha256(runtime_root/name)!=digest:raise RuntimeError('Pinned OFT runtime differs: '+name)
    for name,functions in lock['backbone'].get('critical_functions',{}).items():
        source=(runtime_root/name).read_text();nodes={n.name:n for n in ast.parse(source).body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        for function,digest in functions.items():
            if hashlib.sha256(ast.get_source_segment(source,nodes[function]).encode()).hexdigest()!=digest:
                raise RuntimeError('Pinned native evaluation function differs: '+function)
    runtime_environment(output)
    configure_libero(libero_root,output,assets)
    sys.path[:0]=[str(runtime_root),str(libero_root)];os.chdir(runtime_root)
    importlib.invalidate_caches()
    import tensorflow as tf
    tf.config.set_visible_devices([],'GPU')
    import torch,transformers
    from transformers.models.llama import modeling_llama
    if transformers.__version__!='4.40.1' or sha256(modeling_llama.__file__)!=lock['transformers']['critical_files']['src/transformers/models/llama/modeling_llama.py']:
        raise RuntimeError('Install the pinned bidirectional OFT Transformers fork')
    if not str(torch.__version__).startswith('2.2.0'):raise RuntimeError('The tested release requires torch2.2.0')
    from experiments.robot.libero import run_libero_eval_prune_v2 as native
    from prismatic.extern.hf import modeling_prismatic
    from libero.libero import benchmark
    if Path(modeling_prismatic.__file__).resolve()!=runtime_root/'prismatic/extern/hf/modeling_prismatic.py':
        raise RuntimeError('A different prismatic package shadowed the selected runtime')
    if not Path(benchmark.__file__).resolve().is_relative_to(libero_root):
        raise RuntimeError('A different LIBERO package shadowed the selected source tree')
    return native

