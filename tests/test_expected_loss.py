import pytest

from src.expected_loss import calculate_expected_loss


def test_expected_loss_uses_pd_ead_and_lgd():
    assert calculate_expected_loss(0.10, 100_000, 0.40) == pytest.approx(4_000)


def test_expected_loss_supports_zero_pd_and_zero_ead():
    assert calculate_expected_loss(0, 100_000, 0.4) == 0
    assert calculate_expected_loss(0.2, 0, 0.4) == 0


@pytest.mark.parametrize(
    "pd_value,ead,lgd",
    [(-0.1, 100, 0.4), (1.1, 100, 0.4), (0.2, -1, 0.4),
     (0.2, 100, -0.1), (0.2, 100, 1.1)],
)
def test_expected_loss_rejects_invalid_inputs(pd_value, ead, lgd):
    with pytest.raises(ValueError):
        calculate_expected_loss(pd_value, ead, lgd)
