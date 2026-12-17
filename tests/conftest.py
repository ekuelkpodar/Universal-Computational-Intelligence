import os
import tempfile

import pytest

os.environ.setdefault("UCIP_HOME", tempfile.mkdtemp(prefix="ucip-test-"))


@pytest.fixture(scope="session")
def registry():
    from ucip.core.registry import get_registry

    return get_registry()


@pytest.fixture
def run(registry):
    """Execute an algorithm in-process and assert success; returns the EngineResult."""
    from ucip.core.schemas import EngineRequest, ExecutionStatus

    def _run(engine_id, algorithm_id, seed=0, expect_success=True, **inputs):
        res = registry.get(engine_id).execute(EngineRequest(engine_id=engine_id, algorithm_id=algorithm_id, inputs=inputs, seed=seed))
        if expect_success:
            assert res.status == ExecutionStatus.SUCCEEDED, res.errors
        return res

    return _run
