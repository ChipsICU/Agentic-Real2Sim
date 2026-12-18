"""Importable task interfaces without starting a simulator."""
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path


@dataclass(frozen=True)
class ExpertInterface:
    task_name: str
    config_path: Path
    collector_module: str
    runner: str
    variants: tuple[str, ...]
    balanced: bool = False

    def run_episode(self, *args, **kwargs):
        module, function = self.runner.split(':')
        return getattr(import_module(module), function)(*args, **kwargs)


TASK_CONFIGS = {
    'toolbox': 'envs.toolbox.config',
    'computer_plug': 'envs.computer_plug.config',
    'peg_insertion': 'envs.peg_insertion.config',
    'close_microwave': 'envs.close_microwave.config',
    'close_laptop': 'envs.close_laptop.config',
}


def task_interface(name):
    if name not in TASK_CONFIGS:
        raise ValueError(f'Unknown collection task: {name}')
    return import_module(TASK_CONFIGS[name]).EXPERT


def task_config(name, path=None, variant=None):
    module = import_module(TASK_CONFIGS[name])
    interface = module.EXPERT
    if variant is not None and variant not in interface.variants:
        raise ValueError(f'Unknown {name} variant: {variant}')
    kwargs = {'episode': variant or 'left'} if name == 'close_laptop' else {}
    cfg = module.load_config(path or interface.config_path, **kwargs)
    if cfg['task_name'] != name:
        raise ValueError('Configuration task does not match requested task')
    cfg['expert_arm'] = 'RightArm' if variant in ('right', 'RightArm') else 'LeftArm'
    return cfg


def require_dynamic_output(output):
    import json
    report_path = Path(output) / 'report.json'
    if not report_path.is_file() or not json.loads(report_path.read_text()).get('simulation_driven'):
        raise ValueError('No dynamic replay at this path. Run replay first; --reference explicitly selects historical geometric outputs')


def resolve_replay_output(output):
    """Resolve a fitted run or its explicitly failed diagnostic, without copying it."""
    import json
    output = Path(output).resolve()
    identification = output / 'identification.json'
    if not identification.is_file():
        return output
    result = json.loads(identification.read_text())
    name = result.get('selected_trial') or result.get('diagnostic_trial')
    if not name:
        raise ValueError('Identification has no completed or diagnostic trial')
    trial = (output / name).resolve()
    if trial.parent != output:
        raise ValueError('Identification trial must be an immediate child directory')
    require_dynamic_output(trial)
    return trial
