# Third-party notices

CLOSURE-VLA uses OpenVLA-OFT through the pinned
[VLA-ADP OFT runtime](https://github.com/chen7086/VLA-ADP). OpenVLA and
[OpenVLA-OFT](https://github.com/moojink/openvla-oft) distribute their source
under their respective MIT licenses. The runtime, official OFT checkpoints,
Transformers fork, LIBERO and its assets and datasets are obtained
separately under their upstream terms.
See the source and checkpoint lock files for revisions. This repository
does not redistribute those projects or their model weights.

The flow-policy implementation uses
[OpenPI](https://github.com/Physical-Intelligence/openpi) under Apache-2.0
and reads the official checkpoints from external paths. The OFT pruning
adapters use external author sources for
[FastV](https://github.com/pkunlp-icler/FastV),
[DivPrune](https://github.com/vbdi/divprune), and
[SpecPrune-VLA](https://github.com/alexwhz-sjtu/SpecPrune-VLA).
The published source files are staged from the user's checkouts under their
respective upstream terms. See
[the source lock](src/closure_vla/baselines/oft/upstreams.lock.json) for
the exact revisions and file hashes.
