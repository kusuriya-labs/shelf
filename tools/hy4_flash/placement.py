import argparse
import json
import os
from pathlib import Path


EXPERT_BYTES = 3 * (1536 * 1536 // 2 + 2 * 1536 * 2)
EXPERT_BYTES_3BIT = 3 * (1536 * 1536 * 3 // 8 + 2 * 1536 * 2)
GIB = 1 << 30
GRAPH_HEADROOM = 256 << 20


def cache_bytes(tokens, slots=1):
    sliding = min(tokens, 518)
    def align(size):
        return (size + 255) & ~255

    return (30 * align(294 * slots * sliding) + 12 * align(294 * slots * tokens),
            12 * align(slots * (tokens // 4 + 12) * 256))


def routing_counts(work):
    layers = []
    for layer in range(1, 42):
        experts = work / f"layer-{layer:02d}/experts" if work else None
        if experts:
            counts = [json.loads((experts / f"expert-{i:04d}.json").read_bytes())["counts"]["routed_tokens"]
                      for i in range(512)]
        else:
            counts = [1] * 512
        layers.append(counts)
    return layers


def assign(capacity, speed, counts, base=None, expert_bytes=EXPERT_BYTES, balance_experts=False, rank0_weight=9):
    if not 1 <= len(capacity) <= 4 or min(capacity) < 0 or len(speed) != len(capacity) or min(speed) <= 0:
        raise ValueError("1〜4 rank の空き容量と帯域が必要です")
    base = base if base is not None else [0] * len(capacity)
    if len(base) != len(capacity) or min(base) < 0:
        raise ValueError("rank ごとの固定使用量が不正です")
    if isinstance(expert_bytes, int):
        slots = [value // expert_bytes for value in capacity]
        total = len(counts) * 512
        if sum(slots) < total:
            raise MemoryError(f"expert 用の枠が不足しています: {sum(slots)} / {total}")
        quota = [0] * len(capacity)
        quota_weights = [rank0_weight * speed[0], *(10 * value for value in speed[1:])]
        for _ in range(total):
            rank = min((r for r in range(len(capacity)) if quota[r] < slots[r]),
                       key=lambda r: (quota[r] + 1) / quota_weights[r] if balance_experts
                       else base[r] + (quota[r] + 1) * expert_bytes)
            quota[rank] += 1
        result = []
        for layer, histogram in enumerate(counts):
            left = len(counts) - layer
            limits = [q // left for q in quota]
            remainder_order = sorted(range(len(capacity)), key=lambda r: quota[r] % left, reverse=True)
            for r in remainder_order[:512-sum(limits)]:
                limits[r] += 1
            if len(histogram) != 512 or min(histogram) < 0 or sum(limits) != 512:
                raise ValueError("expert の頻度または層別の配置枠が不正です")
            assigned = [-1] * 512
            load = [0] * len(capacity)
            for expert in sorted(range(512), key=lambda i: -histogram[i]):
                cost = max(histogram[expert], 1)
                rank = min((r for r in range(len(capacity)) if limits[r]),
                           key=lambda r: (load[r] + cost) / speed[r])
                assigned[expert] = rank
                load[rank] += cost
                limits[rank] -= 1
                quota[rank] -= 1
            result.append(assigned)
        return result
    sizes = [list(row) for row in expert_bytes]
    if len(sizes) != len(counts) or any(len(row) != 512 or min(row) <= 0 for row in sizes):
        raise ValueError("expert ごとのサイズ表が不正です")
    total_bytes = sum(sum(row) for row in sizes)
    if sum(capacity) < total_bytes:
        raise MemoryError(f"expert 用の容量が不足しています: {sum(capacity)} / {total_bytes}")
    cap_left = list(capacity)
    used_bytes = [0] * len(capacity)
    used_counts = [0] * len(capacity)
    quota_weights = [rank0_weight * speed[0], *(10 * value for value in speed[1:])]
    limits = [{} for _ in range(len(counts))]
    items = sorted(((sizes[layer][expert], layer) for layer in range(len(counts)) for expert in range(512)),
                   key=lambda item: (-item[0], item[1]))
    for sz, layer in items:
        candidates = [r for r in range(len(capacity)) if cap_left[r] >= sz]
        if not candidates:
            raise MemoryError("expert 用の枠が不足しています")
        rank = min(candidates,
                   key=lambda r: ((used_counts[r] + 1) / quota_weights[r], base[r] + used_bytes[r] + sz)
                   if balance_experts else (base[r] + used_bytes[r] + sz))
        cap_left[rank] -= sz
        used_bytes[rank] += sz
        used_counts[rank] += 1
        bucket = limits[layer].setdefault(sz, [0] * len(capacity))
        bucket[rank] += 1
    result = []
    for layer, histogram in enumerate(counts):
        if len(histogram) != 512 or min(histogram) < 0:
            raise ValueError("expert の頻度または層別の配置枠が不正です")
        assigned = [-1] * 512
        load = [0] * len(capacity)
        layer_limits = limits[layer]
        for expert in sorted(range(512), key=lambda i: -histogram[i]):
            sz = sizes[layer][expert]
            cost = max(histogram[expert], 1)
            rank = min((r for r in range(len(capacity)) if layer_limits[sz][r]),
                       key=lambda r: (load[r] + cost) / speed[r])
            assigned[expert] = rank
            load[rank] += cost
            layer_limits[sz][rank] -= 1
        result.append(assigned)
    return result


def is_tp_split_tensor(name):
    base = name
    for suffix in (".suh", ".svh", ".trellis"):
        if base.endswith(suffix):
            base = base[:-len(suffix)]
            break
    if ".mlp.experts." in base or ".mlp.shared_experts." in base or base.endswith("mtp_fusion.eh_proj"):
        return False
    if (base.endswith(".self_attn.q_b_proj") or base.endswith(".self_attn.kv_b_proj") or
            base.endswith(".self_attn.linear_gate") or base.endswith(".self_attn.o_proj") or
            base.endswith(".gate_proj") or base.endswith(".up_proj") or base.endswith(".down_proj")):
        split_k = base.endswith((".self_attn.o_proj", ".down_proj"))
        return name.endswith(".trellis") or name.endswith(".suh" if split_k else ".svh")
    return False


def split_checkpoint_sizes(directory, tp):
    import struct

    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    index = json.loads(index_path.read_bytes())["weight_map"]
    sizes = [0] * tp
    for shard in set(index.values()):
        with (directory / shard).open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, spec in header.items():
            if name == "__metadata__" or index.get(name) != shard:
                continue
            if name.startswith("lm_head."):
                continue
            if name.endswith((".mul1", ".lookup_table", ".multi_head_embedding.embedding.weight",
                              ".multi_head_embedding.embedding.weight.scale")):
                continue
            if ".mlp.experts." in name:
                continue
            size = (spec["data_offsets"][1] - spec["data_offsets"][0] + 15) & ~15
            if ".mlp.shared_experts." in name:
                layer = int(name.split(".")[2])
                sizes[(layer - 1) % tp] += size
            else:
                if is_tp_split_tensor(name):
                    size = ((size // tp) + 15) & ~15
                for lane in range(tp):
                    sizes[lane] += size
    return sizes


def checkpoint_sizes(directory):
    import struct
    import re

    index = json.loads((directory / "model.safetensors.index.json").read_bytes())["weight_map"]
    fixed = 0
    experts = {}
    for shard in set(index.values()):
        with (directory / shard).open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, spec in header.items():
            if name == "__metadata__" or index.get(name) != shard:
                continue
            if name.endswith((".mul1", ".lookup_table", ".multi_head_embedding.embedding.weight",
                              ".multi_head_embedding.embedding.weight.scale")):
                continue
            size = spec["data_offsets"][1] - spec["data_offsets"][0]
            size = (size + 15) & ~15
            match = re.match(r"model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.", name)
            if match:
                key = (int(match.group(1)), int(match.group(2)))
                experts[key] = experts.get(key, 0) + size
            else:
                fixed += size
    return fixed, experts


def lm_head_size(directory):
    import struct

    index_path = directory / "model.safetensors.index.json"
    if not index_path.exists():
        return 0
    index = json.loads(index_path.read_bytes())["weight_map"]
    total = 0
    for shard in set(index.values()):
        with (directory / shard).open("rb") as f:
            header = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
        for name, spec in header.items():
            if name == "__metadata__" or index.get(name) != shard or not name.startswith("lm_head."):
                continue
            if name.endswith(".mul1"):
                continue
            size = spec["data_offsets"][1] - spec["data_offsets"][0]
            total += (size + 15) & ~15
    return total


def main():
    p = argparse.ArgumentParser(description="原本のヘッダーと校正頻度から EP 配置と容量を試算する")
    p.add_argument("model", type=Path)
    p.add_argument("--work", type=Path, help="校正頻度のディレクトリ")
    p.add_argument("--draft", type=Path, help="DFly checkpoint")
    p.add_argument("--capacity", type=float, nargs="+", default=[32,32,32])
    p.add_argument("--workspace", type=float, nargs="+", default=None)
    p.add_argument("--tokens", type=int, default=2097152)
    p.add_argument("--max-concurrent-requests", type=int, default=1)
    p.add_argument("--balance-experts", action=argparse.BooleanOptionalAction, default=None,
                   help="容量上限内で routed expert 数を均等側に寄せる（複数スロットで既定）")
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--safety-gib", type=float, default=0.5)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not 0 < args.tokens <= 2097152:
        raise ValueError("KV の予約長が範囲外です")
    if args.tensor_parallel not in (1, 2, 4):
        raise ValueError("TP の値が範囲外です")
    if args.tensor_parallel == 4 and len(args.capacity) != 4:
        raise ValueError("TP=4 では 4 GPU 分の容量指定が必要です")
    if args.tensor_parallel == 2 and len(args.capacity) * 2 > 4:
        raise ValueError("EP × TP が 4 を超えています")
    max_slots = 32 if args.tensor_parallel == 1 else 16
    if not 1 <= args.max_concurrent_requests <= max_slots:
        raise ValueError("スロット数は TP=1 で 1〜32、TP>1 で 1〜16 です")
    if args.workspace is None:
        args.workspace = [1] * len(args.capacity) if args.tensor_parallel > 1 else [2] + [0.5] * (len(args.capacity) - 1)
    if len(args.workspace) != len(args.capacity):
        raise ValueError("作業域と GPU の台数が一致しません")
    fixed, experts = checkpoint_sizes(args.model)
    if len(experts) != 41 * 512 or any(size not in (EXPERT_BYTES_3BIT, EXPERT_BYTES) for size in experts.values()):
        raise ValueError("3/4 bpw expert の数または tensor サイズが不正です")
    draft = checkpoint_sizes(args.draft)[0] if args.draft else 0
    kv, indexer = cache_bytes(args.tokens, args.max_concurrent_requests)
    if args.safety_gib < 0:
        raise ValueError("安全余裕が不正です")
    config = json.loads((args.model / "config.json").read_bytes())
    storage = config["quantization_config"]["linear_storage"]
    folded = sum(meta["original_shape"][1] * 512 * 2 for name, meta in storage.items()
                 if name.endswith(".self_attn.kv_b_proj.weight"))
    draft_folded = 0
    if args.draft and (args.draft / "conversion_report.json").is_file():
        shapes = json.loads((args.draft / "conversion_report.json").read_bytes())["linear_shapes"]
        draft_folded = sum(n * 512 * 2 for name, (_, n) in shapes.items() if name.endswith(".self_attn.kv_b_proj"))
    matrix_bytes = 41 * 512 * 3 * 40
    tp_div = 1 if args.tensor_parallel in (1, 4) else args.tensor_parallel
    unique_sizes = set(experts.values())
    expert_scale_bytes = 3 * 1536 if tp_div == 2 else 0
    if len(unique_sizes) == 1:
        expert_arg = next(iter(unique_sizes)) // tp_div + expert_scale_bytes
        per_layer_sizes = None
    else:
        per_layer_sizes = [[experts[(layer + 1, e)] // tp_div + expert_scale_bytes for e in range(512)] for layer in range(41)]
        expert_arg = per_layer_sizes
    graph_bytes = GRAPH_HEADROOM
    base = [int(w * GIB) + matrix_bytes + graph_bytes for w in args.workspace]
    routing_bytes = 41 * 512 * 4 + 256
    physical_ranks = len(args.capacity) * tp_div
    split_lm_head = (
        physical_ranks > 1
        and 120832 % (physical_ranks * 128) == 0
        and os.environ.get("SHELF_HY4_LM_HEAD_TP", "1") != "0"
    )
    lm_bytes = lm_head_size(args.model)
    lm_split_bytes = lm_bytes if split_lm_head and lm_bytes > 0 else 0
    lm_buf_bytes = (2 * 512 * 3072 * 2 + 2 * 4 * 512 * 8) if lm_split_bytes else 0
    lm_per_rank = lm_split_bytes // physical_ranks if lm_split_bytes else lm_bytes
    if lm_split_bytes and "lm_head.weight" in storage:
        head_k = storage["lm_head.weight"]["original_shape"][0]
        input_scale_bytes = ((head_k + 127) // 128) * 128 * 2
        lm_per_rank += input_scale_bytes - input_scale_bytes // physical_ranks
    fixed_body = fixed - lm_split_bytes
    if args.tensor_parallel > 1:
        tp = args.tensor_parallel
        body_sizes = split_checkpoint_sizes(args.model, tp)
        if body_sizes is None:
            body_sizes = [fixed_body // tp] * tp
        draft_sizes = split_checkpoint_sizes(args.draft, tp) if args.draft else None
        if draft_sizes is None:
            draft_sizes = [draft // tp] * tp
        rank0_draft = bool(args.draft) and os.environ.get("SHELF_HY4_DFLY_SINGLE_GPU") == "1"
        collective_bytes = 4096 * 3072 * 2 + (4096 * 1536 * 2 if args.tensor_parallel == 2 and len(args.capacity) > 1 else 0)
        local = routing_bytes + collective_bytes + kv + indexer + folded // tp
        if lm_split_bytes:
            local += lm_per_rank + lm_buf_bytes + 2 * (2 << 20)
        else:
            local += lm_bytes
        for group in range(len(base)):
            lanes = [group] if tp == 4 else range(tp)
            if rank0_draft:
                lane_draft = [draft + draft_folded if group == 0 and lane == 0 else 0 for lane in range(tp)]
            else:
                lane_draft = [size + draft_folded // tp for size in draft_sizes]
            base[group] += local + max(body_sizes[lane] + lane_draft[lane] for lane in lanes)
    else:
        base[0] += routing_bytes + fixed_body + draft + draft_folded + kv + indexer + folded
        if lm_split_bytes:
            for r in range(len(base)):
                base[r] += lm_per_rank + lm_buf_bytes + (2 * (2 << 20) if r == 0 else 0)
    capacities = [int(c * GIB) - used - int(args.safety_gib * GIB)
                  for c, used in zip(args.capacity, base)]
    balance = args.max_concurrent_requests > 1 if args.balance_experts is None else args.balance_experts
    rank0_weight = 10 if args.tensor_parallel == 4 else 9
    owners = assign(capacities, [1] * len(capacities), routing_counts(args.work), base, expert_arg, balance,
                    rank0_weight=rank0_weight)
    rank_experts = [sum(row.count(r) for row in owners) for r in range(len(capacities))]
    if per_layer_sizes is None:
        rank_expert_bytes = [count * expert_arg for count in rank_experts]
        avg_expert_bytes = expert_arg
    else:
        rank_expert_bytes = [
            sum(per_layer_sizes[layer][e] for layer, row in enumerate(owners) for e, r in enumerate(row) if r == rank)
            for rank in range(len(capacities))
        ]
        avg_expert_bytes = sum(rank_expert_bytes) // (41 * 512)
    print(json.dumps(dict(fixed_bytes=fixed, draft_bytes=draft, kv_bytes=kv, index_bytes=indexer,
                          folded_bytes=folded, routing_bytes=routing_bytes, matrix_bytes=matrix_bytes,
                          graph_bytes_per_rank=graph_bytes, safety_gib=args.safety_gib,
                          lm_head_bytes_per_rank=lm_per_rank,
                          rank_experts=rank_experts, rank_expert_bytes=rank_expert_bytes,
                          expert_bytes=avg_expert_bytes,
                          peak_estimate=[b+rb for b,rb in zip(base, rank_expert_bytes)],
                          free_after=[c-rb for c,rb in zip(capacities, rank_expert_bytes)])))
    if args.output:
        with args.output.open("x") as f:
            json.dump(owners, f)


if __name__ == "__main__":
    main()
