from methods import METHOD_REGISTRY
from tasks import TASK_REGISTRY


def build_method(method_name, **kwargs):
    if method_name not in METHOD_REGISTRY:
        raise ValueError(f"Unknown method: {method_name}")
    return METHOD_REGISTRY[method_name](**kwargs)


def load_tasks(task_names, per_task_kwargs=None, **kwargs):
    """Build task instances; per_task_kwargs override the shared kwargs."""
    per_task_kwargs = per_task_kwargs or {}
    tasks = []
    for name in task_names:
        if name not in TASK_REGISTRY:
            raise ValueError(f"Unknown task: {name}")
        merged = {**kwargs, **per_task_kwargs.get(name, {})}
        tasks.append(TASK_REGISTRY[name](**merged))
    return tasks
