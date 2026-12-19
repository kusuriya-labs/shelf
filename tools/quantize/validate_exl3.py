import argparse
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys


MUL24 = 0x00DCD12D
SIZES = {'BOOL': 1, 'U8': 1, 'I8': 1, 'I16': 2, 'U16': 2, 'F16': 2, 'BF16': 2,
         'I32': 4, 'U32': 4, 'F32': 4, 'I64': 8, 'U64': 8, 'F64': 8,
         'F8_E4M3': 1, 'F8_E5M2': 1}


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'重複した JSON キー: {key}')
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=unique)


def safe_path(root, name):
    if not isinstance(name, str) or not name or Path(name).is_absolute() or '..' in Path(name).parts:
        raise ValueError(f'不正な shard パス: {name}')
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError(f'shard が存在しないか root 外です: {name}')
    return path


def shard_tensors(path):
    with path.open('rb') as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f'不正なヘッダー: {path}')
        size = struct.unpack('<Q', raw)[0]
        if size > min(path.stat().st_size - 8, 100_000_000):
            raise ValueError(f'不正なヘッダー長: {path}')
        header = json.loads(f.read(size), object_pairs_hook=unique)
        if not isinstance(header, dict):
            raise ValueError(f'不正なヘッダー: {path}')
        base = 8 + size
        spans = []
        result = {}
        for name, spec in header.items():
            if name == '__metadata__':
                continue
            if not isinstance(spec, dict):
                raise ValueError(f'不正な tensor: {name}')
            dtype, shape, offsets = spec.get('dtype'), spec.get('shape'), spec.get('data_offsets')
            if dtype not in SIZES or not isinstance(shape, list) or any(type(x) is not int or x < 0 for x in shape):
                raise ValueError(f'不正な dtype または shape: {name}')
            if not isinstance(offsets, list) or len(offsets) != 2 or any(type(x) is not int for x in offsets):
                raise ValueError(f'不正な offset: {name}')
            start, end = offsets
            if start < 0 or end < start or base + end > path.stat().st_size or end - start != math.prod(shape) * SIZES[dtype]:
                raise ValueError(f'不正な tensor 範囲: {name}')
            spans.append((start, end))
            result[name] = (dtype, shape, path, base + start)
        spans.sort()
        if any(a[1] > b[0] for a, b in zip(spans, spans[1:])):
            raise ValueError(f'tensor が重複しています: {path}')
        return result


def check_finite(name, spec):
    import numpy as np
    dtype, shape, path, pos = spec
    masks = {'BF16': ('<u2', 0x7f80), 'F16': ('<u2', 0x7c00), 'F32': ('<u4', 0x7f800000)}
    if dtype not in masks:
        return
    typ, mask = masks[dtype]
    with path.open('rb') as f:
        f.seek(pos)
        remaining = math.prod(shape)
        while remaining:
            n = min(remaining, 1 << 20)
            values = np.fromfile(f, dtype=typ, count=n)
            if len(values) != n or ((values & mask) == mask).any():
                raise ValueError(f'非有限値または短い tensor: {name}')
            remaining -= n


def check_int8_w32_scales(name, spec):
    import numpy as np
    dtype, shape, path, pos = spec
    if dtype != 'F16':
        raise ValueError(f'int8_w32_scales の dtype が F16 ではありません: {name}')
    with path.open('rb') as f:
        f.seek(pos)
        remaining = math.prod(shape)
        while remaining:
            n = min(remaining, 1 << 20)
            values = np.fromfile(f, dtype='<u2', count=n)
            if len(values) != n:
                raise ValueError(f'短い int8_w32_scales tensor: {name}')
            if ((values & 0x7c00) == 0x7c00).any():
                raise ValueError(f'非有限の int8_w32_scales 値: {name}')
            if (((values & 0x8000) != 0) & ((values & 0x7fff) != 0)).any():
                raise ValueError(f'負の int8_w32_scales 値: {name}')
            remaining -= n


def _is_embed_prefix(prefix):
    return (
        prefix in ('model.language_model.embed_tokens', 'model.embed_tokens', 'model.llm.embed', 'tok_embeddings')
        or prefix.endswith(('.embed_tokens', '.tok_embeddings'))
        or (prefix.endswith('.embed') and not prefix.endswith(('.patch_embed', '.pos_embed')))
    )


def _is_lm_head_prefix(prefix):
    return prefix in ('lm_head', 'output') or prefix.endswith('.lm_head')


def _is_dflash2_codebook_prefix(prefix):
    return prefix in (
        'candidate_selector.predecessor_codebook',
        'candidate_selector.successor_codebook',
    )


_INKLING2_GATE_ATTN_RE = re.compile(r'^model\.llm\.layers\.(\d+)\.attn\.gate_attn$')
_INKLING2_CTRL_RE = re.compile(
    r'^model\.llm\.layers\.(\d+)\.controllers\.(attn|k|v|mlp)\.(down|gain|forget)_weight$'
)
_QWEN4_HC_LAYER_RE = re.compile(
    r'^(?:model\.language_model|model)\.layers\.(\d+)\.(?:attn|mlp)_hyper_connection\.input_mix_weight_(down|up)$'
)
_QWEN4_HC_MIXER_RE = re.compile(
    r'^(?:model\.language_model|model)\.hyper_connection_mixer\.input_mix_weight_(down|up)$'
)


def _config_inkling2_dims(config):
    if config.get('model_type') != 'inkling2_loop':
        return None
    text = config.get('text_config')
    if not isinstance(text, dict):
        return None
    hidden = text.get('hidden_size')
    num_layers = text.get('num_hidden_layers')
    q_heads = text.get('num_attention_heads')
    q_dim = text.get('head_dim')
    swa_heads = text.get('swa_num_attention_heads')
    swa_dim = text.get('swa_head_dim')
    local_ids = text.get('local_layer_ids')
    loop = text.get('loop_config') if isinstance(text.get('loop_config'), dict) else {}
    core_start = loop.get('core_start')
    core_end = loop.get('core_end')
    gate_rank = loop.get('gate_rank')
    ints = (hidden, num_layers, q_heads, q_dim, swa_heads, swa_dim, core_start, core_end, gate_rank)
    if any(type(v) is not int or v <= 0 for v in ints if v is not core_start) or type(core_start) is not int or core_start < 0:
        return None
    if not isinstance(local_ids, list) or any(type(v) is not int for v in local_ids):
        return None
    return {
        'hidden': hidden,
        'num_layers': num_layers,
        'full_q': q_heads * q_dim,
        'swa_q': swa_heads * swa_dim,
        'local_ids': set(local_ids),
        'core_start': core_start,
        'core_end': core_end,
        'gate_rank': gate_rank,
    }


def _config_dflash2_dims(config):
    vocab = config.get('vocab_size')
    vocab_size = vocab if isinstance(vocab, int) and not isinstance(vocab, bool) and vocab > 0 else None
    dc = config.get('dflash_config') if isinstance(config.get('dflash_config'), dict) else {}
    rank = dc.get('selector_rank')
    selector_rank = rank if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0 else None
    return vocab_size, selector_rank


def _config_embed_dims(config):
    text = config.get('text_config') if isinstance(config.get('text_config'), dict) else {}

    def _pick(key):
        for source in (text, config):
            val = source.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        return None

    return _pick('vocab_size'), _pick('hidden_size')


def _config_qwen4_hc_dims(config):
    text = config.get('text_config') if isinstance(config.get('text_config'), dict) else {}
    model_type = text.get('model_type') if isinstance(text.get('model_type'), str) else config.get('model_type')
    if model_type not in ('qwen4_moe', 'qwen4_moe_text', 'qwen4_exp', 'qwen4_exp_text'):
        return None

    def _pick(key):
        for source in (text, config):
            val = source.get(key)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
        return None

    hidden = _pick('hidden_size')
    hc_count = _pick('hc_count')
    hc_lowrank = _pick('hc_lowrank')
    num_layers = _pick('num_hidden_layers')
    if None in (hidden, hc_count, hc_lowrank):
        return None
    return {
        'hidden': hidden,
        'hc_count': hc_count,
        'hc_lowrank': hc_lowrank,
        'num_layers': num_layers,
    }


_TORCH_TO_ST_DTYPE = {
    'torch.bool': 'BOOL',
    'torch.uint8': 'U8',
    'torch.int8': 'I8',
    'torch.int16': 'I16',
    'torch.uint16': 'U16',
    'torch.float16': 'F16',
    'torch.bfloat16': 'BF16',
    'torch.int32': 'I32',
    'torch.uint32': 'U32',
    'torch.float32': 'F32',
    'torch.int64': 'I64',
    'torch.uint64': 'U64',
    'torch.float64': 'F64',
    'torch.float8_e4m3fn': 'F8_E4M3',
    'torch.float8_e5m2': 'F8_E5M2',
}


def _expected_joint_head_specs(jcfg):
    required = ('hidden_size', 'width', 'heads', 'feedforward', 'layers', 'routing_layers')
    vals = {}
    for key in required:
        val = jcfg.get(key)
        if type(val) is not int or val <= 0:
            raise ValueError(f'joint_head_config.json の {key} が不正です')
        vals[key] = val
    e = vals['hidden_size']
    w = vals['width']
    h = vals['heads']
    f = vals['feedforward']
    d = vals['layers']
    r = vals['routing_layers']
    if (e > 65536 or w > 16384 or f > 65536 or d > 256 or r > 256
            or e % 16 or w % 16 or f % 16 or w // h > 128):
        raise ValueError('joint_head_config.json の次元またはアライメントが非対応です')
    if w % h != 0:
        raise ValueError('joint_head_config.json の width が heads で割り切れません')
    expected = {
        'hidden_norm.weight': [e],
        'hidden_norm.bias': [e],
        'memory_projection.weight': [w, e],
        'question_projection.weight': [w, e],
        'option_question_projection.weight': [w, e],
        'global_projection.weight': [w, e],
        'option_context_projection.weight': [w, e],
        'option_lexical_projection.weight': [w, e],
        'type_embedding.weight': [3, w],
        'option_summary_norm.weight': [w],
        'option_summary_norm.bias': [w],
        'field_norm.weight': [w],
        'field_norm.bias': [w],
        'option_norm.weight': [w],
        'option_norm.bias': [w],
        'residual_scorer.0.weight': [w, 4 * w],
        'residual_scorer.0.bias': [w],
        'residual_scorer.3.weight': [1, w],
        'residual_scorer.3.bias': [1],
        'prior_logit_scale': [],
        'joint_logit_scale': [],
        'residual_gate': [],
    }
    for i in range(r):
        p = f'evidence_layers.{i}'
        expected[f'{p}.query_norm.weight'] = [w]
        expected[f'{p}.query_norm.bias'] = [w]
        expected[f'{p}.memory_norm.weight'] = [w]
        expected[f'{p}.memory_norm.bias'] = [w]
        expected[f'{p}.attention.in_proj_weight'] = [3 * w, w]
        expected[f'{p}.attention.in_proj_bias'] = [3 * w]
        expected[f'{p}.attention.out_proj.weight'] = [w, w]
        expected[f'{p}.attention.out_proj.bias'] = [w]
        expected[f'{p}.feedforward_norm.weight'] = [w]
        expected[f'{p}.feedforward_norm.bias'] = [w]
        expected[f'{p}.feedforward.0.weight'] = [f, w]
        expected[f'{p}.feedforward.0.bias'] = [f]
        expected[f'{p}.feedforward.3.weight'] = [w, f]
        expected[f'{p}.feedforward.3.bias'] = [w]
    for i in range(d):
        p = f'layers.{i}'
        expected[f'{p}.norm1.weight'] = [w]
        expected[f'{p}.norm1.bias'] = [w]
        expected[f'{p}.self_attn.in_proj_weight'] = [3 * w, w]
        expected[f'{p}.self_attn.in_proj_bias'] = [3 * w]
        expected[f'{p}.self_attn.out_proj.weight'] = [w, w]
        expected[f'{p}.self_attn.out_proj.bias'] = [w]
        expected[f'{p}.norm2.weight'] = [w]
        expected[f'{p}.norm2.bias'] = [w]
        expected[f'{p}.multihead_attn.in_proj_weight'] = [3 * w, w]
        expected[f'{p}.multihead_attn.in_proj_bias'] = [3 * w]
        expected[f'{p}.multihead_attn.out_proj.weight'] = [w, w]
        expected[f'{p}.multihead_attn.out_proj.bias'] = [w]
        expected[f'{p}.norm3.weight'] = [w]
        expected[f'{p}.norm3.bias'] = [w]
        expected[f'{p}.linear1.weight'] = [f, w]
        expected[f'{p}.linear1.bias'] = [f]
        expected[f'{p}.linear2.weight'] = [w, f]
        expected[f'{p}.linear2.bias'] = [w]
    return vals, expected


def _validate_joint_head(root, tensors, prefixes, int8_prefixes, hidden_size, vocab_size):
    weights_path = root / 'joint_head.safetensors'
    config_path = root / 'joint_head_config.json'
    has_weights = weights_path.exists() or weights_path.is_symlink()
    has_config = config_path.exists() or config_path.is_symlink()
    if not has_weights and not has_config:
        return
    if has_weights != has_config:
        raise ValueError('joint_head.safetensors と joint_head_config.json は両方必要です')
    jcfg = read_json(safe_path(root, 'joint_head_config.json'))
    if not isinstance(jcfg, dict):
        raise ValueError('joint_head_config.json が object ではありません')
    vals, expected = _expected_joint_head_specs(jcfg)
    if hidden_size is not None and vals['hidden_size'] != hidden_size:
        raise ValueError(
            f'joint_head_config.json の hidden_size が config.json と一致しません '
            f'({vals["hidden_size"]} != {hidden_size})'
        )
    j_tensors = shard_tensors(safe_path(root, 'joint_head.safetensors'))
    if set(j_tensors.keys()) != set(expected.keys()):
        missing = sorted(set(expected.keys()) - set(j_tensors.keys()))
        extra = sorted(set(j_tensors.keys()) - set(expected.keys()))
        raise ValueError(f'joint_head.safetensors のテンソル集合が不一致です (missing={missing[:3]}, extra={extra[:3]})')
    for name, exp_shape in sorted(expected.items()):
        dtype, shape, _, _ = j_tensors[name]
        if dtype != 'BF16' or shape != exp_shape:
            raise ValueError(f'joint_head テンソルの dtype または shape が不正です: {name} ({dtype}, {shape})')
        check_finite(name, j_tensors[name])
    for prefix in sorted(prefixes):
        if _is_lm_head_prefix(prefix):
            raise ValueError(f'joint_head 搭載モデルの lm_head は BF16 保持 (--head-bits 16) が必要です: {prefix}')
    for prefix in sorted(int8_prefixes):
        if _is_lm_head_prefix(prefix):
            raise ValueError(f'joint_head 搭載モデルの lm_head は int8_w32 ではなく BF16 保持が必要です: {prefix}')
    heads = [name for name in tensors if name.endswith('.weight')
             and _is_lm_head_prefix(name[:-len('.weight')])]
    if not heads:
        raise ValueError('joint_head 搭載モデルに lm_head.weight がありません')
    for name in heads:
        dtype, shape, _, _ = tensors[name]
        if (dtype != 'BF16' or len(shape) != 2 or shape[1] != vals['hidden_size']
                or shape[0] < (vocab_size or 1)):
            raise ValueError(f'joint_head の lm_head.weight は BF16 の語彙行列が必要です: {name} ({dtype}, {shape})')
        check_finite(name, tensors[name])


def _validate_mistral5_vision(config, tensors):
    params = config.get('mistral5_params')
    if not isinstance(params, dict) and config.get('model_type') != 'mistral5':
        return
    vision = (params or {}).get('vision_encoder')
    names = {key for key in tensors if key.startswith((
        'vision_encoder.', 'patch_merger.', 'pre_mm_projector_norm.', 'vision_language_adapter.',
    ))}
    if vision:
        layers = vision.get('num_hidden_layers') if isinstance(vision, dict) else None
        if type(layers) is not int or layers <= 0 or layers > len(names):
            raise ValueError('Mistral 5 Vision の層数と重みが一致しません')
        required = {
            'vision_encoder.patch_conv.weight', 'vision_encoder.ln_pre.weight',
            'patch_merger.merging_layer.weight', 'vision_language_adapter.w_in.weight',
            'vision_language_adapter.w_out.weight',
        }
        if vision.get('add_pre_mm_projector_layer_norm', True):
            required.add('pre_mm_projector_norm.weight')
        required.update(
            f'vision_encoder.transformer.layers.{i}.{suffix}.weight'
            for i in range(layers) for suffix in (
                'attention_norm', 'ffn_norm', 'attention.wq', 'attention.wk', 'attention.wv',
                'attention.wo', 'feed_forward.w1', 'feed_forward.w2', 'feed_forward.w3',
            )
        )
        if required - names:
            raise ValueError(f'Mistral 5 Vision の重みが不足しています: {min(required - names)}')
    for name in names:
        if tensors[name][0] != 'BF16':
            raise ValueError(f'Mistral 5 Vision には BF16 が必要です: {name}')
        check_finite(name, tensors[name])


def validate(root, *, require_exl3=True):
    root = Path(root).resolve(strict=True)
    config = read_json(safe_path(root, 'config.json'))
    if not isinstance(config, dict):
        raise ValueError('config.json が object ではありません')
    vocab_size, hidden_size = _config_embed_dims(config)
    df_vocab, df_rank = _config_dflash2_dims(config)
    ink_dims = _config_inkling2_dims(config)
    q4_hc_dims = _config_qwen4_hc_dims(config)
    qc = config.get('quantization_config')
    if not isinstance(qc, dict):
        text = config.get('text_config', {})
        qc = text.get('quantization_config') if isinstance(text, dict) else None
    qc_json_path = root / 'quantization_config.json'
    qc_file = None
    if qc_json_path.exists() or qc_json_path.is_symlink():
        qc_file = read_json(safe_path(root, 'quantization_config.json'))
        if not isinstance(qc_file, dict):
            raise ValueError('quantization_config.json が object ではありません')
        if not isinstance(qc, dict):
            qc = qc_file
    is_exl3_declared = isinstance(qc, dict) and qc.get('quant_method') in ('exl3', 'exl3_int8')
    if require_exl3 and not is_exl3_declared:
        raise ValueError('config.json の quant_method が exl3 ではありません')
    if (root / 'ngram_embedding.safetensors').exists() or (root / 'ngram_embedding.safetensors').is_symlink():
        raise ValueError('ngram_embedding.safetensors (exl3_ngram_trellis) は非対応です。ngram-q 形式を使用してください')
    index_path = root / 'model.safetensors.index.json'
    if index_path.exists() or index_path.is_symlink():
        index = read_json(safe_path(root, 'model.safetensors.index.json'))
        weight_map = index.get('weight_map') if isinstance(index, dict) else None
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError('weight_map が空か不正です')
    else:
        single = shard_tensors(safe_path(root, 'model.safetensors'))
        weight_map = {name: 'model.safetensors' for name in single}
        if not weight_map:
            raise ValueError('tensor がありません')
    if any(not isinstance(shard, str) or not shard for shard in weight_map.values()):
        raise ValueError('weight_map のシャード名が不正です')
    indexed_shards = set(weight_map.values())
    auxiliary_shards = {'joint_head.safetensors', 'decision_rows.safetensors'}
    for path in root.rglob('*.safetensors'):
        relative = path.relative_to(root).as_posix()
        if relative not in indexed_shards and relative not in auxiliary_shards:
            if re.fullmatch(r'model(?:-[0-9]+-of-[0-9]+)?(?:[.]int8_w32(?:_[0-9]+)?)+[.]safetensors', relative):
                raise ValueError(f'索引に含まれない INT8 シャードです: {relative}')
            print(f'警告: index に含まれない孤立シャードです: {relative}', file=sys.stderr)
        if any(name.endswith(('.s0', '.mcg')) for name in shard_tensors(safe_path(root, relative))):
            raise ValueError(f'.s0 / .mcg は使用できません: {path}')
    tensors = {}
    for shard in set(weight_map.values()):
        path = safe_path(root, shard)
        for name, spec in shard_tensors(path).items():
            if name in tensors:
                raise ValueError(f'重複 tensor: {name}')
            if weight_map.get(name) != shard:
                raise ValueError(f'index と shard が一致しません: {name}')
            tensors[name] = spec
    if set(tensors) != set(weight_map):
        raise ValueError('index と tensor 名が一致しません')
    _validate_mistral5_vision(config, tensors)
    if any(name.endswith('.s0') for name in tensors):
        raise ValueError('.s0 は使用できません')
    suffixes = ('.trellis', '.suh', '.svh', '.mul1')
    tables = ('.rowblk_rates', '.rowblk_word_offs')
    prefixes = {name[:-len(s)] for name in tensors for s in suffixes + tables if name.endswith(s)}
    int8_suffixes = ('.int8_w32', '.int8_w32_scales')
    int8_prefixes = {name[:-len(s)] for name in tensors for s in int8_suffixes if name.endswith(s)}
    if require_exl3 and not prefixes:
        raise ValueError('EXL3 tensor がありません')
    for name, spec in sorted(tensors.items()):
        if _is_dflash2_codebook_prefix(name):
            cb_dtype, cb_shape, _, _ = spec
            if cb_dtype not in ('BF16', 'F16', 'F32') or len(cb_shape) != 2 or cb_shape[0] <= 0 or cb_shape[1] <= 0:
                raise ValueError(f'DFlash2 codebook の dtype または shape が不正です: {name}')
            if df_vocab is not None and cb_shape[0] != df_vocab:
                raise ValueError(f'DFlash2 codebook 行数が config.vocab_size と一致しません: {name} ({cb_shape[0]} != {df_vocab})')
            if df_rank is not None and cb_shape[1] != df_rank:
                raise ValueError(f'DFlash2 codebook 列数が dflash_config.selector_rank と一致しません: {name} ({cb_shape[1]} != {df_rank})')
            continue
        if not name.endswith('.weight'):
            continue
        prefix = name[:-len('.weight')]
        if not _is_embed_prefix(prefix):
            continue
        e_dtype, e_shape, _, _ = spec
        if e_dtype not in ('BF16', 'F16', 'F32') or len(e_shape) != 2 or e_shape[0] <= 0 or e_shape[1] <= 0:
            raise ValueError(f'embedding weight の dtype または shape が不正です: {name}')
        if vocab_size is not None and e_shape[0] != vocab_size:
            raise ValueError(f'embedding 行数が config.vocab_size と一致しません: {name} ({e_shape[0]} != {vocab_size})')
        if hidden_size is not None and e_shape[1] != hidden_size:
            raise ValueError(f'embedding 列数が config.hidden_size と一致しません: {name} ({e_shape[1]} != {hidden_size})')
    for int8_prefix in sorted(int8_prefixes):
        if any(int8_prefix + s not in tensors for s in int8_suffixes):
            raise ValueError(f'int8_w32 tensor が不足しています: {int8_prefix}')
        if int8_prefix in tensors or int8_prefix + '.weight' in tensors or int8_prefix + '.trellis' in tensors:
            raise ValueError(f'int8_w32 と BF16/EXL3 が混在しています: {int8_prefix}')
        c_dtype, c_shape, _, _ = tensors[int8_prefix + '.int8_w32']
        s_dtype, s_shape, _, _ = tensors[int8_prefix + '.int8_w32_scales']
        if c_dtype != 'I8' or len(c_shape) != 2 or c_shape[0] <= 0 or c_shape[1] <= 0 or c_shape[1] % 32 != 0:
            raise ValueError(f'int8_w32 codes の dtype または shape が不正です: {int8_prefix}')
        if s_dtype != 'F16' or s_shape != [c_shape[0], c_shape[1] // 32]:
            raise ValueError(f'int8_w32_scales の dtype または shape が不正です: {int8_prefix}')
        if _is_embed_prefix(int8_prefix):
            if vocab_size is not None and c_shape[0] != vocab_size:
                raise ValueError(
                    f'int8_w32 embedding 行数が config.vocab_size と一致しません: {int8_prefix} ({c_shape[0]} != {vocab_size})'
                )
            if hidden_size is not None and c_shape[1] != hidden_size:
                raise ValueError(
                    f'int8_w32 embedding 列数が config.hidden_size と一致しません: {int8_prefix} ({c_shape[1]} != {hidden_size})'
                )
        elif _is_lm_head_prefix(int8_prefix):
            if vocab_size is not None and c_shape[0] < vocab_size:
                raise ValueError(
                    f'int8_w32 lm_head 行数が config.vocab_size 未満です: {int8_prefix} ({c_shape[0]} < {vocab_size})'
                )
            if hidden_size is not None and c_shape[1] != hidden_size:
                raise ValueError(
                    f'int8_w32 lm_head 列数が config.hidden_size と一致しません: {int8_prefix} ({c_shape[1]} != {hidden_size})'
                )
        elif _is_dflash2_codebook_prefix(int8_prefix):
            if df_vocab is not None and c_shape[0] != df_vocab:
                raise ValueError(
                    f'int8_w32 DFlash2 codebook 行数が config.vocab_size と一致しません: {int8_prefix} ({c_shape[0]} != {df_vocab})'
                )
            if df_rank is not None and c_shape[1] != df_rank:
                raise ValueError(
                    f'int8_w32 DFlash2 codebook 列数が dflash_config.selector_rank と一致しません: {int8_prefix} ({c_shape[1]} != {df_rank})'
                )
        elif config.get('model_type') == 'inkling2_loop':
            gate_m = _INKLING2_GATE_ATTN_RE.match(int8_prefix)
            ctrl_m = _INKLING2_CTRL_RE.match(int8_prefix)
            if gate_m is not None:
                if ink_dims is not None:
                    layer = int(gate_m.group(1))
                    if layer >= ink_dims['num_layers']:
                        raise ValueError(f'Inkling-2 gate_attn 層番号が範囲外です: {int8_prefix}')
                    exp_q = ink_dims['swa_q'] if layer in ink_dims['local_ids'] else ink_dims['full_q']
                    exp_shape = [exp_q, ink_dims['hidden']]
                    if c_shape != exp_shape:
                        raise ValueError(
                            f'int8_w32 Inkling-2 gate_attn 形状不一致: {int8_prefix} ({c_shape} != {exp_shape})'
                        )
            elif ctrl_m is not None:
                if ink_dims is not None:
                    layer = int(ctrl_m.group(1))
                    part = ctrl_m.group(3)
                    if not (ink_dims['core_start'] <= layer < ink_dims['core_end']):
                        raise ValueError(f'Inkling-2 controller 層番号が core 外です: {int8_prefix}')
                    exp_shape = (
                        [ink_dims['gate_rank'], 2 * ink_dims['hidden']]
                        if part == 'down'
                        else [ink_dims['hidden'], ink_dims['gate_rank']]
                    )
                    if c_shape != exp_shape:
                        raise ValueError(
                            f'int8_w32 Inkling-2 controller 形状不一致: {int8_prefix} ({c_shape} != {exp_shape})'
                        )
            else:
                raise ValueError(f'Inkling-2 で非対応の int8_w32 テンソルです: {int8_prefix}')
        elif q4_hc_dims is not None:
            hc_layer_m = _QWEN4_HC_LAYER_RE.match(int8_prefix)
            hc_mixer_m = _QWEN4_HC_MIXER_RE.match(int8_prefix)
            if hc_layer_m is not None:
                layer = int(hc_layer_m.group(1))
                part = hc_layer_m.group(2)
                if q4_hc_dims['num_layers'] is not None and layer >= q4_hc_dims['num_layers']:
                    raise ValueError(f'Qwen4 HC 層番号が範囲外です: {int8_prefix}')
                width = q4_hc_dims['hc_count'] * q4_hc_dims['hidden']
                exp_shape = [q4_hc_dims['hc_lowrank'], width] if part == 'down' else [width, q4_hc_dims['hc_lowrank']]
                if c_shape != exp_shape:
                    raise ValueError(
                        f'int8_w32 Qwen4 HC 形状不一致: {int8_prefix} ({c_shape} != {exp_shape})'
                    )
            elif hc_mixer_m is not None:
                part = hc_mixer_m.group(1)
                width = q4_hc_dims['hc_count'] * q4_hc_dims['hidden']
                exp_shape = [q4_hc_dims['hc_lowrank'], width] if part == 'down' else [width, q4_hc_dims['hc_lowrank']]
                if c_shape != exp_shape:
                    raise ValueError(
                        f'int8_w32 Qwen4 HC mixer 形状不一致: {int8_prefix} ({c_shape} != {exp_shape})'
                    )
            else:
                raise ValueError(f'Qwen4 で非対応の int8_w32 テンソルです: {int8_prefix}')
        check_int8_w32_scales(int8_prefix + '.int8_w32_scales', tensors[int8_prefix + '.int8_w32_scales'])
    if (require_exl3 or is_exl3_declared) and int8_prefixes and qc_file is None:
        raise ValueError('EXL3 モデルに int8_w32 テンソルが存在しますが quantization_config.json がありません')
    if qc_file is not None:
        if (require_exl3 or prefixes or is_exl3_declared) and 'tensor_storage' not in qc_file:
            raise ValueError('EXL3 モデルの quantization_config.json に tensor_storage キーがありません')
        if 'tensor_storage' in qc_file:
            ts = qc_file.get('tensor_storage')
            if not isinstance(ts, dict):
                raise ValueError('quantization_config.json の tensor_storage が object ではありません')
            for mod_key, mod_entry in ts.items():
                if not isinstance(mod_entry, dict) or not isinstance(mod_entry.get('stored_tensors'), dict):
                    raise ValueError(f'quantization_config.json の tensor_storage[{mod_key}] が不正です')
                for tname, tmeta in mod_entry['stored_tensors'].items():
                    if tname not in tensors:
                        raise ValueError(
                            f'quantization_config.json の stored_tensors に実ファイルに存在しないテンソルが含まれています: {tname}'
                        )
                    if not isinstance(tmeta, dict):
                        raise ValueError(f'quantization_config.json の stored_tensors[{tname}] が object ではありません')
                    t_dtype, t_shape, _, _ = tensors[tname]
                    exp_bytes = math.prod(t_shape) * SIZES[t_dtype]
                    if tmeta.get('shape') != t_shape or tmeta.get('n_bytes') != exp_bytes:
                        raise ValueError(f'quantization_config.json の tensor_storage が実テンソルと一致しません: {tname}')
                    mapped_dtype = _TORCH_TO_ST_DTYPE.get(tmeta.get('dtype'))
                    if mapped_dtype is not None and mapped_dtype != t_dtype:
                        raise ValueError(f'quantization_config.json の dtype が実テンソルと一致しません: {tname}')
            for int8_prefix in sorted(int8_prefixes):
                entry = ts.get(int8_prefix)
                if not isinstance(entry, dict) or not isinstance(entry.get('stored_tensors'), dict):
                    raise ValueError(f'quantization_config.json に {int8_prefix} の tensor_storage 登録がありません')
                stored = entry['stored_tensors']
                if int8_prefix in stored or int8_prefix + '.weight' in stored:
                    raise ValueError(f'quantization_config.json に削除済み {int8_prefix} が残っています')
                c_shape = tensors[int8_prefix + '.int8_w32'][1]
                s_shape = tensors[int8_prefix + '.int8_w32_scales'][1]
                expected_entries = {
                    int8_prefix + '.int8_w32': {'shape': c_shape, 'n_bytes': math.prod(c_shape), 'dtype': 'torch.int8'},
                    int8_prefix + '.int8_w32_scales': {'shape': s_shape, 'n_bytes': math.prod(s_shape) * 2, 'dtype': 'torch.float16'},
                }
                if set(stored.keys()) != set(expected_entries.keys()):
                    raise ValueError(
                        f'quantization_config.json の {int8_prefix}.stored_tensors のテンソル集合が実ファイルと一致しません'
                    )
                for key_name, expected_val in expected_entries.items():
                    if stored.get(key_name) != expected_val:
                        raise ValueError(f'quantization_config.json の tensor_storage が実テンソルと一致しません: {key_name}')
    check_all = config.get('model_type') == 'inkling2_loop'
    if check_all:
        for name, spec in tensors.items():
            check_finite(name, spec)
    for prefix in sorted(prefixes):
        if any(prefix + s not in tensors for s in suffixes):
            raise ValueError(f'EXL3 tensor が不足しています: {prefix}')
        dtype, shape, _, _ = tensors[prefix + '.trellis']
        mixed = any(prefix + suffix in tensors for suffix in tables)
        if mixed:
            if dtype != 'I16' or len(shape) != 1 or any(prefix + suffix not in tensors for suffix in tables):
                raise ValueError(f'行ブロックのトレリスまたはメタデータが不正です: {prefix}')
            dims = [tensors[prefix + s][1] for s in ('.suh', '.svh')]
            if any(len(d) != 1 or not d[0] or d[0] % 128 for d in dims):
                raise ValueError(f'行ブロックの形状が不正です: {prefix}')
            kt, nt = (d[0] // 16 for d in dims)
            count = nt // 8
            rates, offsets = (tensors[prefix + s] for s in tables)
            if rates[:2] != ('U8', [count]) or offsets[:2] != ('I64', [count + 1]):
                raise ValueError(f'行ブロック表の形状が不正です: {prefix}')
            with rates[2].open('rb') as f, offsets[2].open('rb') as g:
                f.seek(rates[3])
                g.seek(offsets[3])
                expected = 0
                for rate in f.read(count):
                    if rate not in (2, 4, 5, 6, 7, 8, 9, 10, 12, 14, 16) or struct.unpack('<q', g.read(8))[0] != expected:
                        raise ValueError(f'行ブロックのレートまたは位置が不正です: {prefix}')
                    expected += kt * 32 * rate
                if struct.unpack('<q', g.read(8))[0] != expected or shape != [2 * expected]:
                    raise ValueError(f'行ブロック表とデータ長が一致しません: {prefix}')
        else:
            if dtype != 'I16' or len(shape) != 3:
                raise ValueError(f'trellis の dtype または shape が不正です: {prefix}')
            kt, nt, words = shape
            ka, rem = divmod(words, 16)
            if not kt or not nt or kt % 8 or nt % 8 or rem not in (0, 8) or not 1 <= ka <= 8 or (rem == 8 and ka not in (2, 3, 4)):
                raise ValueError(f'trellis のサイズまたは bit rate が不正です: {prefix}')
        for suffix, dim in (('.suh', kt * 16), ('.svh', nt * 16)):
            if tensors[prefix + suffix][:2] != ('F16', [dim]):
                raise ValueError(f'{suffix} の dtype または shape が不正です: {prefix}')
            if not check_all:
                check_finite(prefix + suffix, tensors[prefix + suffix])
        if not check_all and prefix + '.bias' in tensors:
            check_finite(prefix + '.bias', tensors[prefix + '.bias'])
        dtype, shape, path, pos = tensors[prefix + '.mul1']
        if dtype != 'I32' or shape:
            raise ValueError(f'mul1 の dtype または shape が不正です: {prefix}')
        with path.open('rb') as f:
            f.seek(pos)
            if struct.unpack('<I', f.read(4))[0] != MUL24:
                raise ValueError(f'mul1 multiplier が不正です: {prefix}')
    _validate_joint_head(root, tensors, prefixes, int8_prefixes, hidden_size, vocab_size)
    if (root / 'ngram_manifest.json').exists():
        subprocess.run([sys.executable, str(Path(__file__).with_name('ngram_quantize.py')), 'verify', str(root)], check=True)
    return len(prefixes) if require_exl3 else len(prefixes) + len(int8_prefixes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('bundle', type=Path)
    parser.add_argument('--allow-non-exl3', action='store_true')
    args = parser.parse_args()
    try:
        count = validate(args.bundle, require_exl3=not args.allow_non_exl3)
    except (OSError, ValueError, TypeError, KeyError, subprocess.CalledProcessError) as e:
        print(f'検証失敗: {e}', file=sys.stderr)
        return 1
    kind = 'EXL3' if not args.allow_non_exl3 else '量子化'
    print(f'検証成功: {count} 個の {kind} tensor')
    return 0


if __name__ == '__main__':
    sys.exit(main())
