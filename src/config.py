
import os, yaml

def load_league_settings(league_name: str, config_path: str = 'config/leagues.yaml'):
    """
    Load league-specific settings from YAML. Falls back to 'Default' if league not found.
    """
    if not os.path.exists(config_path):
        return {'football': {'hfa_global': 60, 'hfa_team_scale': 25, 'half_life_days': 240}}
    with open(config_path, 'r') as f:
        cfg = yaml.safe_load(f) or {}
    league_cfg = cfg.get(league_name) or {}
    defaults_fb = (cfg.get('Default') or {}).get('football', {})
    fb = league_cfg.get('football', {})
    out = {
        'hfa_global': fb.get('hfa_global', defaults_fb.get('hfa_global', 60)),
        'hfa_team_scale': fb.get('hfa_team_scale', defaults_fb.get('hfa_team_scale', 25)),
        'half_life_days': fb.get('half_life_days', defaults_fb.get('half_life_days', 240)),
    }
    return {'football': out}
