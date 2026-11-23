"""Budget-capped SpecPrune port for the shorter OpenPI decoder."""

from collections import deque

import numpy as np
import torch


def attention_prob(query, key, allowed):
    group = torch.arange(query.shape[1], device=query.device) // (query.shape[1] // key.shape[1])
    logits = query[0].float() @ key[0, group].float().transpose(-1, -2)
    return (logits * query.shape[-1]**-.5).masked_fill(~allowed, -torch.inf).softmax(-1).mean(0)


class SpecState:
    def __init__(self, layers):
        self.previous = None
        self.images = deque(maxlen=6)
        self.motion = np.zeros(3)
        self.precise = False
        self.confidence = {}
        self.prune_layers = {round(layer * layers / 32) for layer in (10, 15, 20, 25)}

    def observe(self, data):
        self.images.append(data[:2])

    def executed(self, action):
        self.motion += action[:3]
        v, xy, z, rotation = (np.linalg.norm(action[:3]), np.linalg.norm(action[:2]),
                               action[2], np.linalg.norm(action[3:6]))
        if self.precise:
            self.precise = not (z > .2 or rotation > .3)
        else:
            self.precise = bool(v < .35 or (xy < .1 and z < .1 and rotation < .2))

    def quotas(self):
        return (15, 12) if self.precise else (24, 19)

    def start_query(self):
        current = self.images[-1]
        lag = min(int(-16 / 3 * np.linalg.norm(self.motion) / 6 + 22 / 3) + 3, 6)
        earlier = self.images[-max(lag, 1)] if len(self.images) >= lag else current
        self.motion[:] = 0
        self.scores = None
        stable = np.zeros(512, dtype=bool)
        caps = (240, 236) if self.precise else (236, 230)
        for view, (a, b, cap, threshold) in enumerate(zip(current, earlier, caps, (.986, .98))):
            x, y = (np.asarray(im).reshape(16, 14, 16, 14, 3).transpose(0, 2, 1, 3, 4)
                    .reshape(256, -1).astype(np.float32) for im in (a, b))
            similarity = (x*y).sum(-1) / (np.linalg.norm(x, axis=-1)*np.linalg.norm(y, axis=-1)+1e-8)
            candidates = np.flatnonzero(similarity >= threshold)
            indices = candidates[np.argsort(-similarity[candidates], kind="stable")[:cap]]
            stable[view*256+indices] = True
        return stable

    def early(self, score, stable, budget):
        prefer = ~torch.as_tensor(stable, device=score.device)
        for view, quota in enumerate(self.quotas()):
            offset = view * 256
            prefer[score[offset:offset+256].topk(2*quota).indices+offset] = True
        if self.previous is not None:
            prefer[self.previous] = True
        order = score.argsort(descending=True, stable=True)
        return torch.cat((order[prefer[order]], order[~prefer[order]]))[:budget].sort().values

    def refine(self, layer, mass):
        """Apply the native smooth rank update one block before each prune."""
        n = mass.shape[-1]
        if layer + 1 not in self.prune_layers:
            return
        order = mass.mean(0).argsort(descending=True)
        rank = torch.empty_like(order)
        rank[order] = torch.arange(n, device=order.device)
        omega = torch.sigmoid(-rank.float())
        omega /= omega.sum().clamp_min(1e-8)
        if layer not in self.confidence:
            p = mass + 1e-8
            p = p / p.sum(dim=-1, keepdim=True)
            self.confidence[layer] = 1 / (-(p*p.log()).sum(-1).mean()/np.log(max(n, 2)) + 1e-8)
        previous = torch.zeros_like(omega) if self.scores is None else self.scores
        self.scores = .8 * previous + .2 * omega * self.confidence[layer]

    def shrink(self, layer, n, nonvisual):
        # SpecPrune's 60-token minimum plus 58-token safety margin.
        if layer not in self.prune_layers or self.scores is None:
            return None
        keep = min(n, max(118, int(.9*(n+nonvisual))-nonvisual))
        selected = self.scores.argsort(descending=True)[:keep].sort().values
        self.scores = self.scores[selected]
        return selected

    def remember(self, old_ids, score):
        keep = []
        for view, quota in enumerate(self.quotas()):
            in_view = old_ids // 256 == view
            ids, weights = old_ids[in_view], score[in_view]
            keep.append(ids[weights.topk(min(len(ids), quota//2)).indices])
        self.previous = torch.cat(keep)
