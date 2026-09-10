from pathlib import Path
import yaml


def load_yaml(path):
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_paths_config(path):
    cfg = load_yaml(path)
    return {k: Path(v).expanduser() if k.endswith(("_dir", "_path")) else v
            for k, v in cfg.items()}
