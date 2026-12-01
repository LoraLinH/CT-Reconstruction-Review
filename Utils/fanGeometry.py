"""Synthetic fan-beam transfer presets (distances in mm)."""
import hashlib
import json


def apply_fan_preset(geo, preset='original'):
    result = dict(geo)
    if preset not in ('original', 'fan2'):
        raise ValueError('Unknown fan preset: ' + preset)
    if preset == 'fan2':
        if result['mode'] != 'fanflat':
            raise ValueError('fan2 requires fanflat geometry')
        result.update(DSO=750.0, DSD=1200.0, DOD=450.0, dDetecU=1.3696)
        result['sDetecU'] = result['nDetecU'] * result['dDetecU']
    return result


def geometry_parameters(geo):
    """Only physical scalars; never serialize tensors or learned parameters."""
    return {key: value for key, value in geo.items()
            if isinstance(value, (int, float, str))}


def fan_cache_path(geo):
    signature = json.dumps(geometry_parameters(geo), sort_keys=True)
    digest = hashlib.sha256(signature.encode('utf-8')).hexdigest()[:16]
    return 'Results/fan2_{}_{}.dat'.format(geo['views'], digest)
