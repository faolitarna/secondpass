"""How the OpenRouter Variants handle a failed request.

The SDK makes no retries, and each failure becomes a `CallFailedError`.

Why the seam, not the SDK, retries:
`docs/adr/0003-variant-seam-owns-timing-and-retries.md`.
"""

from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from secondpass.variants.adapter import CallFailedError

if TYPE_CHECKING:
    from openrouter.utils import RetryConfig

# The statuses that can succeed on a second try. 401 and 402 cannot.
RETRYABLE_STATUS_CODES = frozenset({429}) | frozenset(range(500, 600))


def no_sdk_retries() -> RetryConfig:
    """Turn off the SDK retries: the seam makes them, so each attempt is logged.

    The SDK requires backoff values, but they have no effect with the strategy
    `none`.
    """
    from openrouter.utils import BackoffStrategy, RetryConfig

    return RetryConfig("none", BackoffStrategy(0, 0, 1, 0), False)


def _retry_after(headers: object) -> float | None:
    """The `Retry-After` wait in seconds. A date or a missing header gives `None`."""
    import httpx

    if not isinstance(headers, httpx.Headers):
        return None
    try:
        return float(headers.get("retry-after", ""))
    except ValueError:
        return None


@contextmanager
def openrouter_errors(timeout_ms: int) -> Generator[None]:
    """Raise `CallFailedError` for an error answer, a timeout or no connection."""
    import httpx
    from openrouter import errors

    try:
        yield
    except errors.OpenRouterError as err:
        raise CallFailedError(
            str(err.status_code),
            f"OpenRouter answered {err.status_code}: {err.body}",
            retryable=err.status_code in RETRYABLE_STATUS_CODES,
            retry_after=_retry_after(err.headers),
        ) from err
    except httpx.TimeoutException as err:
        raise CallFailedError(
            "timeout",
            f"No answer within {timeout_ms / 1000:.0f} s.",
            retryable=True,
        ) from err
    except httpx.TransportError as err:
        # A transport error is not retried, so it stops with a message.
        raise CallFailedError(
            "connection",
            f"No connection to OpenRouter: {err}",
        ) from err
