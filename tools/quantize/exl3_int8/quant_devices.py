import math


class DeviceSelectionError(ValueError):
    pass


def resolve_devices(selection, ratios, count):
    if count <= 0:
        raise DeviceSelectionError("量子化に使用できる GPU がありません")
    if selection.strip() == "auto":
        devices = list(range(count))
    else:
        tokens = [s.strip() for s in selection.split(",")]
        if not all(s.isascii() and s.isdecimal() for s in tokens):
            raise DeviceSelectionError("--devices には GPU 番号の一覧または auto を指定してください")
        devices = list(map(int, tokens))
    if len(set(devices)) != len(devices) or max(devices) >= count:
        raise DeviceSelectionError(f"--devices には 0 から {count - 1} までの番号を重複なく指定してください")
    if ratios is None:
        return devices, None
    try:
        weights = [float(s) for s in ratios.split(",")]
    except ValueError:
        raise DeviceSelectionError("--device-ratios には正の数をカンマ区切りで指定してください") from None
    if len(weights) != len(devices) or not all(math.isfinite(w) and w > 0 for w in weights):
        raise DeviceSelectionError("--device-ratios には GPU ごとに正の有限数を指定してください")
    return devices, weights
