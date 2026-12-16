"""Core primitives: execution context."""

import pytest


def test_execution_context_child():
    import threading

    from ucip.core.schemas import ExecutionContext

    seen = []
    flag = threading.Event()
    parent = ExecutionContext(seed=7, cancel_flag=flag, artifact_sink=object(), progress_cb=lambda f, m: seen.append(f))
    a, b = parent.child(key=0), parent.child(key=1)
    assert a.seed == parent.child(key=0).seed and a.seed != b.seed
    assert ExecutionContext(seed=8).derive_seed(0) != parent.derive_seed(0)
    assert parent.child(123).seed == 123
    c = parent.child(5, progress_range=(0.5, 1.0))
    assert c.cancel_flag is flag and c.artifact_sink is parent.artifact_sink
    c.info("child only")
    assert parent.log == [] and c.log == ["child only"]
    c.progress(0.5)
    assert seen == [0.75]
    parent.child(1).progress(0.3)  # no progress_range: the child reports nothing
    assert seen == [0.75]
    flag.set()
    with pytest.raises(Exception, match="cancelled"):
        c.check_cancelled()
    with pytest.raises(ValueError):
        parent.child(1, key=2)
