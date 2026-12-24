"""Episode-safe windows and deterministic replay of optimizer state."""

from collections import defaultdict
import math
import time

import numpy as np
import torch

from .model import WorldModel, health, sketches


class Windows:
    def __init__(self, episodes):
        self.episodes = episodes
        self.indices = np.asarray([(i, t) for i, e in enumerate(episodes)
                                   for t in range(len(e["dt"]) - 2)], dtype=np.int64).reshape(-1, 2)
        offsets = np.r_[0, np.cumsum([len(e["dt"]) for e in episodes])]
        self.interval_keys = (offsets[self.indices[:, 0]] + self.indices[:, 1])[:, None] + np.arange(3)
        self.interval_count = int(offsets[-1])
        if not len(self.indices):
            raise ValueError("no usable contiguous four-frame windows")

    def __len__(self):
        return len(self.indices)

    def batch(self, indices, device):
        windows = self.indices[np.asarray(indices)]
        groups = defaultdict(list)
        for k, (i, t) in enumerate(windows):
            groups[i].append((k, t))
        rgb = np.empty((len(windows), 4, *self.episodes[0]["rgb"].shape[1:]), dtype=np.uint8)
        actions = np.empty((len(windows), 3, 4), dtype=np.float32)
        dt = np.empty((len(windows), 3), dtype=np.float32)
        for i, idx in groups.items():
            e = self.episodes[i]
            for k, t in idx:
                rgb[k] = e["rgb"][t:t + 4]
                actions[k] = e["action"][t:t + 3]
                dt[k] = e["dt"][t:t + 3]
        return tuple(torch.from_numpy(x).to(device) for x in (rgb, actions, dt))


def fresh_model(width, conditioned, seed, device):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = WorldModel(width, conditioned)
    return model.to(device, memory_format=torch.channels_last)


def restore_model(state, device):
    model = fresh_model(state["width"], state["conditioned"], 0, device)
    model.load_state_dict(state["model"])
    return model.eval()


def _indices(state, generator, length, size):
    parts = []
    while size:
        if state["permutation"] is None or state["cursor"] == length:
            state["permutation"] = torch.randperm(length, generator=generator)
            state["cursor"] = 0
        take = min(size, length - state["cursor"])
        parts.append(state["permutation"][state["cursor"]:state["cursor"] + take])
        state["cursor"] += take
        size -= take
    return torch.cat(parts)


@torch.inference_mode()
def diagnostics(model, dev, device, check=None):
    # Fixed evenly spread development windows, independent of training order.
    ids = np.linspace(0, len(dev) - 1, min(256, len(dev)), dtype=int)
    z, errors, shuffled = [], [], []
    for group in np.array_split(ids, math.ceil(len(ids) / 32)):
        if check:
            check()
        rgb, action, dt = dev.batch(group, device)
        latent = model.encode(rgb)
        target = latent[:, 3]
        z.append(latent.cpu())
        errors.extend((model.predict(latent[:, :3], action, dt) - target).square().sum(-1).tolist())
        changed = model.predict(latent[:, :3], action.roll(1, 0), dt)
        shuffled.extend((changed - target).square().sum(-1).tolist())
    return {**health(torch.cat(z)), "dev_prediction": float(np.mean(errors)),
            "dev_shuffled_prediction": float(np.mean(shuffled))}


def fit(store, train, dev, *, width, conditioned, weight, batch_size, steps, device,
        init_seed, shuffle_seed, sketch_seed, projections=1024, group_size=64, check):
    model = fresh_model(width, conditioned, init_seed, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    order = torch.Generator().manual_seed(shuffle_seed)
    projection = torch.Generator().manual_seed(sketch_seed)
    dtype = torch.bfloat16
    cuda = torch.device(device).type == "cuda"
    state = store.load_checkpoint(trusted=True)
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        order.set_state(state["order"])
        projection.set_state(state["projection"])
    else:
        state = {"step": 0, "permutation": None, "cursor": 0, "history": [], "seconds": 0.,
                 "seen_intervals": torch.zeros(train.interval_count, dtype=torch.bool)}
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    for start in range(state["step"], steps, group_size):
        check()
        end = min(steps, start + group_size)
        loss_values = torch.zeros(2, device=device)
        tick = time.monotonic()
        for _ in range(start, end):
            ids = _indices(state, order, len(train), batch_size)
            state["seen_intervals"].numpy()[train.interval_keys[ids.numpy()]] = True
            rgb, action, dt = train.batch(ids, device)
            d = sketches(width, projections, projection, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(torch.device(device).type, dtype=dtype, enabled=cuda):
                loss, pred, reg = model.objective(rgb, action, dt, d, weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 20., error_if_nonfinite=True)
            optimizer.step()
            loss_values += torch.stack((pred.detach(), reg.detach()))
        prediction, regularization = (loss_values / (end - start)).tolist()
        state["seconds"] += time.monotonic() - tick
        next_report = end == steps or start == 0 or end // 256 != start // 256
        if next_report:
            row = {"step": end, "train_prediction": prediction, "train_sigreg": regularization,
                   "distinct_experience": int(state["seen_intervals"].sum()),
                   **diagnostics(model, dev, device)}
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise FloatingPointError("nonfinite JEPA diagnostic")
            state["history"].append(row)
        state.update(step=end, model=model.state_dict(), optimizer=optimizer.state_dict(),
                     order=order.get_state(), projection=projection.get_state(),
                     conditioned=conditioned, width=width)
        store.checkpoint(state, progress={"step": end, "total": steps,
                                         "latest": state["history"][-1]})
        check()
    return {"history": state["history"], "steps": steps, "batch_size": batch_size,
            "seconds": state["seconds"], "parameters": sum(p.numel() for p in model.parameters()),
            "windows": len(train), "width": width, "lambda": weight,
            "peak_vram_bytes": int(torch.cuda.max_memory_allocated()) if cuda else 0}
