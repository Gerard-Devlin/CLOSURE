"""Materialize every demonstration frame in the existing episode split."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np


def main():
    p=argparse.ArgumentParser()
    p.add_argument('split',type=Path)
    p.add_argument('output',type=Path)
    a=p.parse_args()
    import tensorflow as tf
    import tensorflow_datasets as tfds

    source=json.loads(a.split.read_text())
    train={ep['id']:ep for ep in source['partitions']['train']}
    dev={ep['id']:ep for ep in source['partitions']['dev']}
    expected={'libero_spatial':(389,43),'libero_object':(411,43),'libero_goal':(384,44),'libero_10':(341,38)}[source['suite']]
    assert (len(train),len(dev))==expected and not train.keys() & dev.keys()
    tf.config.set_visible_devices([], 'GPU')
    tf.config.threading.set_intra_op_parallelism_threads(2)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    dataset=tfds.builder_from_directory(source['dataset']).as_dataset(
        split='train', shuffle_files=False, read_config=tfds.ReadConfig(add_tfds_id=True),
        decoders={'steps':tfds.decode.SkipDecoding()})
    opts=tf.data.Options()
    opts.threading.private_threadpool_size=4
    root=a.output.resolve()
    root.mkdir(parents=True,exist_ok=False)
    manifest=[]
    counts=Counter()
    seen=set()

    def decode(jpeg):
        return tf.io.decode_jpeg(jpeg,channels=3).numpy()

    with ThreadPoolExecutor(max_workers=8) as pool:
        for item in dataset.with_options(opts).as_numpy_iterator():
            key=item['tfds_id'].decode()
            assert key not in seen and key in train.keys() | dev.keys()
            seen.add(key)
            if key in dev:
                continue
            reference=train[key]
            steps=item['steps']
            assert set(steps['language_instruction'])=={reference['language'].encode()}
            observation=steps['observation']
            count=len(observation['state'])
            assert count==reference['length'] and count>0
            state=observation['state']
            assert state.shape==(count,8) and np.isfinite(state).all()
            path=root/f"episode-{reference['episode_index']:04d}"
            path.mkdir()
            for source_key,file in (('image','rgb.npy'),('wrist_image','wrist.npy')):
                array=np.lib.format.open_memmap(path/file,mode='w+',dtype=np.uint8,shape=(count,256,256,3))
                for i,frame in enumerate(pool.map(decode,observation[source_key])):
                    assert frame.shape==(256,256,3)
                    array[i]=frame
                array.flush()
                del array
            np.save(path/'state.npy',state,allow_pickle=False)
            manifest.append(dict(id=key, directory=str(path), length=count, language=reference['language']))
            counts[reference['language']]+=count
            if len(manifest)%25==0:
                print('EXPORT',len(manifest),len(train),'frames',sum(counts.values()),flush=True)
    assert seen==train.keys() | dev.keys() and {e['id'] for e in manifest}==train.keys()
    with (root/'manifest.json').open('x') as fd:
        json.dump(dict(suite=source['suite'], train=manifest, dev=list(dev.values()),
                       train_frames=sum(counts.values()), train_frames_by_task=dict(counts)),fd,indent=2)
    (root/'COMPLETE').touch()
    print('EXPORT COMPLETE',len(manifest),sum(counts.values()),len(dev),flush=True)


if __name__=='__main__':
    main()
