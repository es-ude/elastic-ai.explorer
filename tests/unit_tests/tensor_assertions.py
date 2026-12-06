import torch


def assert_tensor_close(actual, expected, *, rtol=None, atol=None):
    """Avoid loading distributed tensor support for an exact local match."""
    if (
        type(actual) in (torch.Tensor, torch.nn.Parameter)
        and type(expected) in (torch.Tensor, torch.nn.Parameter)
        and actual.device.type == expected.device.type == "cpu"
        and actual.layout == expected.layout == torch.strided
        and actual.dtype == expected.dtype
        and torch.equal(actual, expected)
    ):
        return
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
