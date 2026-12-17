from __future__ import annotations
import math
import bisect
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Mapping, Sequence
import re

if __package__:
    from .sensitivity_alloc import (
        AllocTarget,
        AllocationResult,
        SUPPORTED_EXL3_RATES,
        solve_optimal_bit_allocation,
    )
else:
    _sa_name = f"{__name__}_sensitivity_alloc"
    _sa_mod = sys.modules.get(_sa_name)
    if _sa_mod is None:
        _sa_spec = importlib.util.spec_from_file_location(
            _sa_name, Path(__file__).with_name("sensitivity_alloc.py")
        )
        _sa_mod = importlib.util.module_from_spec(_sa_spec)
        sys.modules[_sa_name] = _sa_mod
        _sa_spec.loader.exec_module(_sa_mod)
    AllocTarget = _sa_mod.AllocTarget
    AllocationResult = _sa_mod.AllocationResult
    SUPPORTED_EXL3_RATES = _sa_mod.SUPPORTED_EXL3_RATES
    solve_optimal_bit_allocation = _sa_mod.solve_optimal_bit_allocation
if TYPE_CHECKING:
    from ..model import Model, Config

@dataclass
class QTarget:
    numel: int
    target_bpw: float
    min_bpw: float
    priority: int

    def total_bits(self):
        return self.numel * self.target_bpw

    def delta_1(self):
        delta = (min(8, self.target_bpw + 1) - self.target_bpw) * self.numel
        return delta

    def increase_1(self):
        self.target_bpw = min(8, self.target_bpw + 1)

    def clamp_min(self):
        self.target_bpw = max(self.target_bpw, self.min_bpw)
        if self.target_bpw > 4.5:
            self.target_bpw = math.ceil(self.target_bpw)


def allocate_expert_rates(targets, expert_heat):
    groups = {}
    for key, target in targets.items():
        match = re.fullmatch(r"(.+\.experts\.)(\d+)\.([^.]+)", key)
        if not match:
            continue
        expert = match[1] + match[2]
        if expert not in expert_heat:
            raise ValueError(f"expert の頻度がありません: {expert}")
        groups.setdefault((match[1], match[3]), []).append((expert_heat[expert], int(match[2]), target))
    if not groups:
        raise ValueError("頻度配分を適用できる expert がありません")
    for group in groups.values():
        ordered = sorted(group, key=lambda e: (e[0], e[1]))
        if len({(e.numel, e.target_bpw) for _, _, e in group}) != 1:
            raise ValueError("同じ射影の expert には共通の基準レートと形状が必要です")
        if ordered[0][0] == ordered[-1][0]:
            continue
        base = ordered[0][2].target_bpw
        delta = 0.5 if base in (2.5, 3, 3.5, 4, 4.5) else 1
        if base - delta < 1 or base + delta > 8:
            raise ValueError(f"expert の配分範囲が不正です: {base}")
        for i in range(len(ordered) // 2):
            ordered[i][2].target_bpw = base - delta
            ordered[-1-i][2].target_bpw = base + delta


PROJECTION_BPW_NAMES = (
    "gate",
    "up",
    "down",
    "attn_kvo",
    "attn_q",
    "attn",
    "shared_expert",
)

_GENERIC_PROJECTION_NAMES = frozenset({"gate", "up", "down"})
_SHARED_EXPERT_RE = re.compile(r"(?:^|\.)(?:mlp|ffn)\.shared_(?:experts?|mlp)\.[^.]+$")
_ATTN_CLASS_NAMES = frozenset({"Attention", "SlidingAttention", "MLAttention", "DSV4Attention"})
_ATTN_Q_TAILS = frozenset({"q_proj", "q_a_proj", "q_b_proj", "wq", "wq_a", "wq_b"})
_ATTN_KVO_TAILS = frozenset({"k_proj", "v_proj", "o_proj", "kv_a_proj_with_mqa", "kv_b_proj"})


def is_indexer_key(key: str) -> bool:
    path = f".{key}."
    return any(segment in path for segment in (".indexer.", ".compressed_indexer.", ".index_qk_proj."))


def is_gdn_key(key: str) -> bool:
    return ".linear_attn." in f".{key}."


def is_shared_expert_key(key: str) -> bool:
    return ".experts." not in key and _SHARED_EXPERT_RE.search(key) is not None


def is_attention_key(
    key: str,
    *,
    in_attn: bool = False,
    in_gdn: bool = False,
    in_indexer: bool = False,
) -> bool:
    if in_gdn or in_indexer or is_gdn_key(key) or is_indexer_key(key) or ".experts." in key:
        return False
    return in_attn or ".self_attn." in key


def is_attention_q_key(
    key: str,
    *,
    in_attn: bool = False,
    in_gdn: bool = False,
    in_indexer: bool = False,
) -> bool:
    if not is_attention_key(key, in_attn=in_attn, in_gdn=in_gdn, in_indexer=in_indexer):
        return False
    return key.rsplit(".", 1)[-1] in _ATTN_Q_TAILS


def is_attention_kvo_key(
    key: str,
    *,
    in_attn: bool = False,
    in_gdn: bool = False,
    in_indexer: bool = False,
) -> bool:
    if not is_attention_key(key, in_attn=in_attn, in_gdn=in_gdn, in_indexer=in_indexer):
        return False
    return key.rsplit(".", 1)[-1] in _ATTN_KVO_TAILS


def classify_target_roles(
    key: str,
    *,
    in_attn: bool = False,
    in_gdn: bool = False,
    in_indexer: bool = False,
    in_shared: bool = False,
) -> tuple[bool, bool, bool, bool]:
    is_attn = is_attention_key(key, in_attn=in_attn, in_gdn=in_gdn, in_indexer=in_indexer)
    is_attn_q = is_attn and key.rsplit(".", 1)[-1] in _ATTN_Q_TAILS
    is_attn_kvo = is_attn and key.rsplit(".", 1)[-1] in _ATTN_KVO_TAILS
    is_shared = (in_shared or is_shared_expert_key(key)) and not (
        in_gdn or in_indexer or is_gdn_key(key) or is_indexer_key(key) or ".experts." in key
    )
    return is_attn, is_attn_q, is_attn_kvo, is_shared


def is_dense_trunk_key(
    key: str,
    *,
    in_attn: bool = False,
    in_gdn: bool = False,
    in_indexer: bool = False,
    in_shared: bool = False,
) -> bool:
    if ".experts." in key or in_indexer or is_indexer_key(key):
        return False
    return (
        in_attn
        or in_gdn
        or in_shared
        or is_attention_key(key, in_attn=in_attn, in_gdn=in_gdn, in_indexer=in_indexer)
        or is_gdn_key(key)
        or is_shared_expert_key(key)
        or ".mlp." in f".{key}."
        or ".ffn." in f".{key}."
    )


def _lookup_sensitivity_for_key(key: str, sensitivities: Mapping[str, float], default_val: float | None) -> float | None:
    if key in sensitivities:
        return float(sensitivities[key])
    match = re.fullmatch(r"(.+\.experts\.\d+)\.[^.]+", key)
    if match and match.group(1) in sensitivities:
        return float(sensitivities[match.group(1)])
    proj = key.rsplit(".", 1)[-1]
    if proj in sensitivities:
        return float(sensitivities[proj])
    return default_val


def allocate_sensitivity_rates(
    targets: Mapping[str, QTarget],
    sensitivities: Mapping[str, float],
    target_avg_bpw: float,
    *,
    allowed_rates: Sequence[float] = SUPPORTED_EXL3_RATES,
    locked_keys: set[str] | frozenset[str] = frozenset(),
    mse_table: Mapping[float, float] | None = None,
    strict_budget: bool = True,
) -> AllocationResult:
    if not targets:
        raise ValueError("感度配分を適用できる対象がありません")
    vals = [float(v) for v in sensitivities.values() if v > 0]
    median_default = sorted(vals)[len(vals) // 2] if vals else 1.0
    allowed = tuple(sorted({float(r) for r in allowed_rates}))
    if not allowed:
        raise ValueError("許可レートが空です")
    specs = []
    for key, qt in targets.items():
        sens = _lookup_sensitivity_for_key(key, sensitivities, median_default)
        if key in locked_keys:
            specs.append(AllocTarget(key=key, numel=qt.numel, sensitivity=sens, fixed_rate=float(qt.target_bpw)))
        else:
            key_rates = tuple(r for r in allowed if r >= qt.min_bpw) if qt.min_bpw > 0 else allowed
            if not key_rates:
                raise ValueError(f"{key} の最小ビット幅 {qt.min_bpw} を満たすレートがありません")
            specs.append(AllocTarget(key=key, numel=qt.numel, sensitivity=sens, allowed_rates=key_rates))
    result = solve_optimal_bit_allocation(
        specs,
        target_avg_bpw,
        mse_table=mse_table,
        strict_budget=strict_budget,
    )
    for key, rate in result.rates.items():
        targets[key].target_bpw = int(rate) if rate == int(rate) else rate
    return result


def create_q_strategy(
    model: Model,
    mtp_model: Model,
    config: Config,
    bpw: float,
    head_bpw: int,
    mtp_bpw: int,
    hq: bool,
    vision_model: Model = None,
    vision_bpw: int = None,
    projection_bpw=None,
    expert_heat=None,
    min_attn_shared_5bit: bool = True,
    sensitivity_map: Mapping[str, float] | None = None,
    dense_w8: bool = False,
    alloc_mode: str = "legacy",
    allowed_rates: Sequence[float] | None = None,
    online_heat: bool = False,
) -> (dict, float):
    """
    Build the per-module quantization bitrate strategy for a converted model.

    Quantizable modules declare their quantization role in the model architecture, primarily through their qmap,
    qbits_key, qgroup, q_priority and select_hq_bits attributes. This function walks the module tree, aggregates
    all eligible Linear layers into qgroups, assigns an initial integer bitrate from the requested average bpw and
    then spends the remaining bit budget one bit at a time according to group priority. Auxiliary targets, such as
    output heads using head_bits, are collected alongside the main budgeted weights and merged into the returned
    strategy.
    """
    from ..modules.module import Module
    from ..modules.linear import Linear

    if getattr(config, "architecture", None) == "Mistral5ForCausalLM" and sensitivity_map is None and expert_heat is None and not online_heat:
        from ..architecture.mistral5 import build_mistral5_q_strategy, classify_mistral5_linear_role
        trunk_bpw = 8 if dense_w8 else 6
        strategy, avg_bpw = build_mistral5_q_strategy(
            model,
            mtp_model,
            config,
            bpw=bpw,
            trunk_bpw=trunk_bpw,
            protect_latent_dsa_bf16=True,
            head_bpw=head_bpw,
            mtp_bpw=None,
        )
        if projection_bpw:
            for key in list(strategy.keys()):
                role = classify_mistral5_linear_role(key)
                if role == "trunk_shared" and "shared_expert" in projection_bpw:
                    strategy[key] = projection_bpw["shared_expert"]
                elif role == "trunk_attn" and "attn" in projection_bpw:
                    strategy[key] = projection_bpw["attn"]
                elif role == "routed_w1" and "up" in projection_bpw:
                    strategy[key] = projection_bpw["up"]
                elif role == "routed_w2" and "down" in projection_bpw:
                    strategy[key] = projection_bpw["down"]
            # Recompute avg_bpw after explicit projection_bpw overrides
            total_numel = 0
            total_bits = 0.0
            for m in model.modules:
                for sm in m:
                    if isinstance(sm, Linear) and sm.qmap is not None and sm.key in strategy and sm.key != "output":
                        n = sm.weights_numel()
                        total_numel += n
                        total_bits += n * float(strategy[sm.key])
            avg_bpw = total_bits / total_numel if total_numel else 0.0
        return strategy, avg_bpw

    base_bpw = bpw if bpw in (2.5, 3.5, 4.5) else int(math.floor(bpw))
    sum_numel = 0
    sum_bits = 0
    targets = {}
    aux_targets = {}
    target_groups = {}
    target_roles = {}
    aux_is_mtp = {}

    def _add(
        module: Module,
        priority: int,
        fixed_bpw: int = None,
        in_attn: bool = False,
        in_gdn: bool = False,
        in_indexer: bool = False,
        in_shared: bool = False,
    ):
        priority = max(priority, module.q_priority)
        nonlocal sum_numel, sum_bits, targets, aux_targets
        mro_names = {c.__name__ for c in type(module).__mro__}
        cur_gdn = in_gdn or "GatedDeltaNet" in mro_names
        cur_indexer = in_indexer or "QSAIndexer" in mro_names
        cur_attn = (in_attn or bool(mro_names & _ATTN_CLASS_NAMES)) and not cur_gdn and not cur_indexer
        if isinstance(module, Linear) and module.qmap is not None:
            roles = classify_target_roles(
                module.key,
                in_attn=cur_attn,
                in_gdn=cur_gdn,
                in_indexer=cur_indexer,
                in_shared=in_shared,
            )
            target_roles[module.key] = (
                roles[0],
                roles[1],
                roles[2],
                roles[3],
                is_dense_trunk_key(
                    module.key,
                    in_attn=cur_attn,
                    in_gdn=cur_gdn,
                    in_indexer=cur_indexer,
                    in_shared=in_shared,
                ),
            )
            if fixed_bpw is not None:
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = fixed_bpw,
                    min_bpw = fixed_bpw,
                    priority = priority
                )
                aux_is_mtp[module.key] = False

            elif module.qbits_key == "bits":
                numel = module.weights_numel()
                sum_numel += numel
                sum_bits += numel * base_bpw
                qt = QTarget(
                    numel = numel,
                    target_bpw = base_bpw,
                    min_bpw = min(base_bpw + module.select_hq_bits, 8),
                    priority = priority
                )
                targets[module.key] = qt
                if module.qgroup not in target_groups:
                    target_groups[module.qgroup] = []
                target_groups[module.qgroup].append(qt)

            elif module.qbits_key == "head_bits":
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = head_bpw,
                    min_bpw = head_bpw,
                    priority = priority
                )
                aux_is_mtp[module.key] = False

            elif module.qbits_key == "mtp_bits":
                numel = module.weights_numel()
                aux_targets[module.key] = QTarget(
                    numel = numel,
                    target_bpw = mtp_bpw,
                    min_bpw = min(mtp_bpw + module.select_hq_bits, 8) if mtp_bpw <= 8 else mtp_bpw,
                    priority = priority
                )
                aux_is_mtp[module.key] = True

            else:
                raise ValueError("Logic error in create_q_strategy")
        shared_child = getattr(module, "shared_experts", None)
        for sm in module.modules:
            _add(
                sm,
                priority,
                fixed_bpw,
                in_attn=cur_attn,
                in_gdn=cur_gdn,
                in_indexer=cur_indexer,
                in_shared=in_shared or (shared_child is not None and sm is shared_child),
            )

    modules = model.modules
    if mtp_model:
        modules = modules + mtp_model.modules
    for m in modules:
        _add(m, 0)
    if vision_model:
        for m in vision_model.modules:
            _add(m, 0, fixed_bpw = vision_bpw)

    # Target
    max_bits = int(bpw * float(sum_numel))

    # Promotion order: group priority first, then distance to the nearer end of the forward pass.
    # End layers contribute disproportionately to end-to-end error
    stack_max = {}
    group_meta = []
    for idx, (gkey, tlist) in enumerate(target_groups.items()):
        m = re.search(r"\.(\d+)\.", gkey)
        stack, layer = (gkey[:m.start()], int(m.group(1))) if m else (None, -1)
        if stack is not None:
            stack_max[stack] = max(stack_max.get(stack, -1), layer)
        group_meta.append((tlist, stack, layer, idx))

    def group_order_key(meta):
        tlist, stack, layer, idx = meta
        dist = 0 if stack is None else min(layer, stack_max[stack] - layer)
        return (-max(t.priority for t in tlist), dist, layer, idx)

    order = [meta[0] for meta in sorted(group_meta, key = group_order_key)]

    # Bump with priorities target met
    while sum_bits < max_bits:
        updates = False
        for target_list in order:
            cost = sum(t.delta_1() for t in target_list)
            if cost > 0 and sum_bits + cost <= max_bits:
                for t in target_list:
                    t.increase_1()
                updates = True
                sum_bits += cost
        if not updates:
            break

    projection_bpw = {} if projection_bpw is None else projection_bpw
    if not isinstance(projection_bpw, dict) or any(
        name not in PROJECTION_BPW_NAMES or type(rate) not in (int, float)
        or rate not in (1, 2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8)
        for name, rate in projection_bpw.items()
    ):
        raise ValueError("射影レートの指定が不正です")
    matched = set()
    explicit_protected = set()
    explicit_generic = set()
    for key, target in targets.items():
        is_attn, is_attn_q, is_attn_kvo, is_shared, is_dense = target_roles[key]
        projection = key.rsplit(".", 1)[-1].removesuffix("_proj")
        if projection in _GENERIC_PROJECTION_NAMES and projection in projection_bpw:
            target.target_bpw = projection_bpw[projection]
            matched.add(projection)
            explicit_generic.add(key)
        if is_shared and "shared_expert" in projection_bpw:
            target.target_bpw = projection_bpw["shared_expert"]
            matched.add("shared_expert")
            explicit_protected.add(key)
        if is_attn and "attn" in projection_bpw:
            target.target_bpw = projection_bpw["attn"]
            matched.add("attn")
            explicit_protected.add(key)
        if is_attn_q and "attn_q" in projection_bpw:
            target.target_bpw = projection_bpw["attn_q"]
            matched.add("attn_q")
            explicit_protected.add(key)
        if is_attn_kvo and "attn_kvo" in projection_bpw:
            target.target_bpw = projection_bpw["attn_kvo"]
            matched.add("attn_kvo")
            explicit_protected.add(key)
    if matched != set(projection_bpw):
        raise ValueError(f"対象のない射影: {sorted(set(projection_bpw)-matched)}")
    if dense_w8:
        for key, target in targets.items():
            if key in explicit_protected or key in explicit_generic:
                continue
            _, _, _, _, is_dense = target_roles[key]
            if is_dense:
                target.target_bpw = 8
                explicit_protected.add(key)
    if min_attn_shared_5bit:
        for key, target in targets.items():
            if key in explicit_protected:
                continue
            is_attn, _, _, is_shared, _ = target_roles[key]
            if (is_attn or is_shared) and target.target_bpw < 5:
                target.target_bpw = 5
        for key, target in aux_targets.items():
            if not aux_is_mtp.get(key, False):
                continue
            is_attn, _, _, is_shared, _ = target_roles[key]
            if (is_attn or is_shared) and target.target_bpw <= 8 and target.target_bpw < 5:
                target.target_bpw = 5
    if alloc_mode not in ("legacy", "optimal"):
        raise ValueError(f"不正な alloc_mode です: {alloc_mode}")
    if sensitivity_map is not None or (alloc_mode == "optimal" and (expert_heat is not None or online_heat)):
        sens_src = sensitivity_map if sensitivity_map is not None else expert_heat
        locked = set(explicit_protected) | set(explicit_generic)
        if sensitivity_map is None:
            experts = {key.rsplit(".", 1)[0] for key in targets if ".experts." in key}
            if not experts or (not online_heat and not experts.issubset(expert_heat)):
                raise ValueError("対象となる expert または必要なルーティング頻度がありません")
            locked.update(key for key in targets if ".experts." not in key)
            if online_heat:
                sens_src = {key: 1.0 for key in experts}
        elif not any(_lookup_sensitivity_for_key(k, sensitivity_map, None) is not None for k in targets):
            raise ValueError("感度ファイルに対象のテンソルがありません")
        if hq:
            for key in locked:
                targets[key].clamp_min()
        rates_pool = SUPPORTED_EXL3_RATES if allowed_rates is None else tuple(allowed_rates)
        alloc_targets = {
            k: QTarget(
                t.numel,
                t.target_bpw,
                t.min_bpw if hq else 0,
                t.priority,
            )
            for k, t in targets.items()
        }
        if min_attn_shared_5bit:
            for key, qt in alloc_targets.items():
                is_attn, _, _, is_shared, _ = target_roles[key]
                if key not in locked and (is_attn or is_shared):
                    qt.min_bpw = max(5, qt.min_bpw)
        allocate_sensitivity_rates(
            alloc_targets,
            sens_src,
            bpw,
            allowed_rates=rates_pool,
            locked_keys=locked,
            strict_budget=True,
        )
        for key, qt in alloc_targets.items():
            targets[key].target_bpw = qt.target_bpw
    elif expert_heat is not None:
        allocate_expert_rates(targets, expert_heat)

    # Apply constraint from --hq:
    final_bits = 0
    for t in targets.values():
        if hq:
            t.clamp_min()
        final_bits += t.total_bits()

    # Aux targets sit outside the main budget; the only ones with min_bpw above their target
    # are MTP-head layers with select_hq_bits (head/vision targets clamp as a no-op)
    if hq:
        for t in aux_targets.values():
            t.clamp_min()

    # Combined with head layer
    targets.update(aux_targets)

    # Keep only bitrate
    f_targets = {k: v.target_bpw for k, v in targets.items()}

    return f_targets, float(final_bits) / sum_numel if sum_numel else 0


def create_q_strategy_from_recipe(
    model: Model,
    mtp_model: Model,
    config: Config,
    recipe_tensors: dict,
    head_bpw: int,
    mtp_bpw: int,
    vision_model: Model = None,
    vision_bpw: int = None,
) -> (dict, float):
    """
    Build the per-module quantization strategy from an explicit per-tensor recipe (e.g. produced
    by util/sc_optimize.py) instead of the budgeted allocation in create_q_strategy. recipe_tensors
    maps each budgeted ("bits") Linear's key to an integer bitrate (1-8, or 16 to store unquantized).
    The recipe must cover the budgeted tensors exactly.
    """
    from ..modules.linear import Linear

    targets = {}
    sum_numel = 0
    sum_bits = 0
    missing = []

    def _add(module, fixed_bpw = None):
        nonlocal sum_numel, sum_bits
        if isinstance(module, Linear) and module.qmap is not None:
            if fixed_bpw is not None:
                targets[module.key] = fixed_bpw
            elif module.qbits_key == "bits":
                bpw = recipe_tensors.get(module.key)
                if bpw is None:
                    missing.append(module.key)
                else:
                    targets[module.key] = bpw
                    if bpw <= 8:
                        sum_numel += module.weights_numel()
                        sum_bits += module.weights_numel() * bpw
            elif module.qbits_key == "head_bits":
                targets[module.key] = head_bpw
            elif module.qbits_key == "mtp_bits":
                targets[module.key] = mtp_bpw
            else:
                raise ValueError("Logic error in create_q_strategy_from_recipe")
        for sm in module.modules:
            _add(sm, fixed_bpw)

    modules = model.modules
    if mtp_model:
        modules = modules + mtp_model.modules
    for m in modules:
        _add(m)
    if vision_model:
        for m in vision_model.modules:
            _add(m, fixed_bpw = vision_bpw)

    if missing:
        raise ValueError(
            f"Recipe is missing bitrates for {len(missing)} quantizable tensor(s), "
            f"e.g.: {', '.join(missing[:5])}"
        )
    unknown = [k for k in recipe_tensors if k not in targets]
    if unknown:
        raise ValueError(
            f"Recipe contains {len(unknown)} key(s) not matching any budgeted tensor in the "
            f"model, e.g.: {', '.join(unknown[:5])}"
        )

    return targets, float(sum_bits) / sum_numel if sum_numel else 0


def print_strategy(
    strategy: dict
) -> str:
    pattern = re.compile(r'(?<=\.)\d+(?=\.)')
    output = {}
    max_length = 0
    for target_key, target_bpw in strategy.items():
        if target_bpw not in output:
            output[target_bpw] = {}
        mkey = pattern.sub("*", target_key)
        max_length = max(len(mkey), max_length)
        if mkey not in output[target_bpw]:
            output[target_bpw][mkey] = 0
        output[target_bpw][mkey] += 1

    r = ""
    for bpw, tensors in sorted(output.items()):
        r += f"     - {bpw} bpw:\n"
        for key, count in sorted(tensors.items()):
            r += f"        {key:{max_length}}   {count:8,} " + ("tensors\n" if count > 1 else "tensor\n")
    return r.rstrip()
