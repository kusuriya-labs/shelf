import math

import torch
from torch.nn import functional as F


BF = torch.bfloat16
ROOT = "model.llm."
QKVO = ("wq_du", "wk_dv", "wv_dv", "wo_ud")


def expert_weight(tensors, name, expert, device):
    w = tensors.get_slice(name)[expert].to(device)
    scales = tensors.get_slice(name + "_scale")[expert].to(device)
    if w.dtype == torch.uint8 and scales.dtype == torch.float8_e4m3fn:
        outer = tensors.get_tensor(name + "_amax")[expert] / tensors.get_tensor(
            name + "_outer_scale_denominator").item()
        lut = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6],
                           device=device)
        codes = torch.stack((w & 15, w >> 4), -1).long().reshape(*scales.shape, 16)
        values = lut[codes] * scales.float().unsqueeze(-1) * outer.item()
    elif w.dtype == torch.float8_e4m3fn and scales.dtype == torch.uint8:
        factors = torch.ldexp(torch.ones_like(scales, dtype=torch.float32), scales.int() - 127)
        values = w.reshape(*scales.shape, 32).float() * factors.masked_fill(scales == 255, math.nan).unsqueeze(-1)
    else:
        raise ValueError(f"不正な expert 形式: {name}")
    return values.flatten(-2).to(BF)


def unit(x, eps=1e-6):
    x = x.float()
    return x * (x.square().mean(-1, keepdim=True) + eps).rsqrt()


def norm(x, weight):
    return (unit(x) * weight).to(BF)


def mix(stack, query):
    rows = unit(torch.stack(stack))
    scores = (rows @ query.float()) / math.sqrt(query.numel())
    return (rows * scores.softmax(0).unsqueeze(-1)).sum(0)


def conv(x, w, dynamic=None):
    if dynamic is None:
        taps = w[:, 0].T.flip(0)
    else:
        taps = w
    y = x.float().clone()
    for lag, tap in enumerate(taps):
        if lag >= x.size(1):
            break
        coeff = tap if dynamic is None else tap + dynamic[:, lag:, :, lag].repeat_interleave(
            x.size(-1) // dynamic.size(2), -1).float()
        y[:, lag:] += x[:, :x.size(1) - lag].float() * coeff
    return (y / math.sqrt(1 + len(taps) * (1 if dynamic is None else 2))).to(BF)


def clip(x, threshold):
    return x * (threshold / (x.norm(dim=-1, keepdim=True) + 1e-6)).clamp_max(1)


def attention(w, xs, local, cfg):
    xq, xk, xv = xs
    b, t, d = xq.shape
    proj = lambda x, n: F.linear(x, w["attn." + n + ".weight"])
    p = "swa_" if local else ""
    dim, heads, kv = (cfg[p + k] for k in ("head_dim", "num_attention_heads", "num_key_value_heads"))
    q = proj(xq, "wq_du").view(b, t, heads, dim)
    r = proj(xq, "wr_du").view(b, t, heads, -1)
    gate = proj(xq, "gate_attn").reshape_as(q)
    sink = proj(xq, "attn_sink_proj").transpose(1, 2)
    pos = torch.arange(t, device=q.device)
    tau = 1 if local else 1 + cfg["log_scaling_alpha"] * (
        ((pos + 1) / cfg["log_scaling_n_floor"]).clamp_min(1).log()).view(1, t, 1, 1)
    def scaled(z, prefix, threshold):
        y = clip(z.float() * w["attn." + prefix + "_l2_clip.scale"], threshold).to(BF)
        return (y.float() * tau).to(BF).transpose(1, 2)
    q = scaled(q, "q", cfg["qk_l2_clip_threshold"])
    r = scaled(r, "rel", cfg["rel_l2_clip_threshold"])
    def kv_conv(x, key):
        base = "attn." + key + "_sconv."
        y = proj(x, "w" + key + "_dv")
        if local:
            y = conv(y, w[base + "weight"])
        else:
            dynamic = F.linear(x, w[base + "weight_proj"]).view(b, t, kv, -1)
            y = conv(y, w[base + "static_w"], dynamic)
        y = y.view(b, t, kv, dim).float()
        y = clip(y, cfg["qk_l2_clip_threshold"]) if key == "k" else unit(y)
        return y.to(BF).transpose(1, 2).repeat_interleave(heads // kv, 1)
    k, v = kv_conv(xk, "k"), kv_conv(xv, "v")
    rel = r @ w["attn.rel_logits_proj.proj"]
    lag = pos[:, None] - pos
    bias = rel.gather(-1, lag.clamp(0, rel.size(-1) - 1).expand(b, heads, t, t))
    score = q.float() @ k.float().transpose(-2, -1) / math.sqrt(dim)
    score += bias.float().masked_fill(lag >= rel.size(-1), 0)
    mask = (lag < 0) | ((lag >= cfg["sliding_window_size"]) if local else False)
    prob = torch.cat((score.masked_fill(mask, -math.inf), sink.float().unsqueeze(-1)), -1).softmax(-1)
    y = (prob[..., :-1] @ v.float()).transpose(1, 2) * gate.float().sigmoid()
    return y.to(BF).reshape(b, t, -1)


def stream(w, dest, bank, query, name, gamma):
    if bank is not None:
        m = mix(bank, query)
        h = F.linear(torch.cat((unit(dest), unit(m)), -1).to(BF), w[f"controllers.{name}.down_weight"])
        gain, forget = (F.linear(h.float(), w[f"controllers.{name}.{p}_weight"].float()).tanh()
                        for p in ("gain", "forget"))
        dest = (1 - forget) * dest + gain * m
    return norm(dest, gamma)


def swiglu(gu, cfg, route):
    g, u = gu[:, 0::2].float(), gu[:, 1::2].float()
    gc, uc = cfg["mlp_gate_softcap"], cfg["mlp_up_softcap"]
    return ((gc * (g / gc).tanh()) * g.sigmoid() * (uc * (u / uc).tanh()) * route).to(BF)


def layer(tensors, w, stack, bank, cfg, layer_id, queries, device):
    local = layer_id in cfg["local_layer_ids"]
    def gamma(s):
        return w["attn_norm.weight" if local else s + "_input_norm.weight"]
    xs = []
    for j, s in enumerate(("q", "k", "v")):
        dest = stack[0] if layer_id == 0 else mix(stack, queries["attn"][0 if local else j])
        xs.append(stream(w, dest, bank, queries["cross"][j] if bank else None,
                         ("attn", "k", "v")[j], gamma(s)))
    y = attention(w, xs, local, cfg)
    a = conv(F.linear(y, w["attn.wo_ud.weight"]), w["attn_sconv.weight"])
    starts = layer_id % cfg["n_layers_per_attn_res_block"] == 0
    residual = torch.zeros_like(a) if starts else stack.pop()
    dest = mix(stack + [residual.float() + a.float()], queries["mlp"])
    x = stream(w, dest, bank, queries["cross"][3] if bank else None, "mlp", w["mlp_norm.weight"])
    flat = x.flatten(0, 1)
    logits = F.linear(flat.float(), w["mlp.gate.weight"].float())
    ids = (logits.sigmoid() + w["mlp.gate.bias"]).argsort(dim=-1, descending=True, stable=True)[:, :cfg["num_experts_per_tok"]]
    routes = F.logsigmoid(logits.gather(1, ids)).softmax(1) * cfg["route_scale"]
    mid = cfg["intermediate_size"]
    active = torch.empty((*ids.shape, mid), dtype=BF, device=device)
    outputs = torch.empty((*ids.shape, x.size(-1)), dtype=BF, device=device)
    prefix = ROOT + f"layers.{layer_id}.mlp.experts."
    for e in range(cfg["n_routed_experts"]):
        row, slot = torch.where(ids == e)
        if not row.numel():
            continue
        gu = F.linear(flat[row], expert_weight(tensors, prefix + "w13_weight", e, device))
        h = swiglu(gu, cfg, routes[row, slot, None])
        active[row, slot] = h
        outputs[row, slot] = F.linear(h, expert_weight(tensors, prefix + "w2_weight", e, device))
    m = outputs.float().sum(1).to(BF).reshape_as(x)
    stack.append((residual.float() + a.float() + conv(m, w["mlp_sconv.weight"]).float()).to(BF).float())
    return dict(zip(QKVO, [z.flatten(0, 1) for z in (*xs, y)]), x=flat, ids=ids, active=active)
