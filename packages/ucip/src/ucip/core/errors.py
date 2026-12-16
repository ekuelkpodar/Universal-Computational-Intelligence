"""Platform exceptions. Deterministic input errors are never retried."""


class UCIPError(Exception):
    retryable = False


class InputValidationError(UCIPError):
    """Input failed schema or scientific validation (deterministic; never retried)."""


class EngineNotFoundError(UCIPError):
    pass


class AlgorithmNotFoundError(UCIPError):
    pass


class BackendUnavailableError(UCIPError):
    """An optional dependency for the requested algorithm is not installed."""


class NotImplementedCapabilityError(UCIPError):
    """Requested capability is planned but not implemented. Never faked."""


class CancelledError(UCIPError):
    pass


class ExecutionTimeoutError(UCIPError):
    retryable = True


class UnsafeExpressionError(InputValidationError):
    pass


class ApprovalRequiredError(UCIPError):
    pass


class BudgetExceededError(UCIPError):
    pass
