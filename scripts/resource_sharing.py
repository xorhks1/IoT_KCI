"""Resource controls external to the pinned research implementation."""
import functools
import inspect
import time


def apply_memory_limit(torch, limit_gib):
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(limit_gib * 1024**3 / total, 1.0), 0)


def install_training_duty_cycle(model, torch, duty_cycle):
    """Cooperative wait after each step, not a hardware SM quota."""
    if not 0 < duty_cycle <= 1:
        raise ValueError('Training duty cycle must be in (0, 1]')
    original_get = model.get_optimizers

    def get_optimizers():
        optimizer, scheduler = original_get()
        original_zero, original_step = optimizer.zero_grad, optimizer.step
        clock = {'started': None}

        @functools.wraps(original_zero)
        def zero_grad(*args, **kwargs):
            torch.cuda.synchronize()
            clock['started'] = time.monotonic()
            return original_zero(*args, **kwargs)

        @functools.wraps(original_step)
        def step(*args, **kwargs):
            value = original_step(*args, **kwargs)
            torch.cuda.synchronize()
            if clock['started'] is not None:
                elapsed = time.monotonic() - clock['started']
                time.sleep(elapsed * (1.0 / duty_cycle - 1.0))
            return value

        optimizer.zero_grad, optimizer.step = zero_grad, step
        return optimizer, scheduler

    model.get_optimizers = get_optimizers


def test_with_cpu_metrics(original_test):
    """Keep the upstream evaluator and formulas; only metric reductions move to CPU."""
    unwrapped = inspect.unwrap(original_test)
    source = inspect.getsource(unwrapped)
    token = 'metric.to(device).compute().item()'
    if source.count(token) != 3:
        raise RuntimeError('Unexpected upstream evaluator; refusing to rewrite')
    source = source.replace(token, 'metric.cpu().compute().item()')
    namespace = dict(unwrapped.__globals__)
    exec(compile(source, '<upstream_test_cpu_metrics>', 'exec'), namespace)
    return namespace[original_test.__name__]
