from datetime import date

from bondpricer.dates import add_months, is_end_of_month


def test_add_months_clamps():
    assert add_months(date(2024, 1, 31), 1) == date(2024, 2, 29)
    assert add_months(date(2023, 1, 31), 1) == date(2023, 2, 28)


def test_add_months_negative_and_year_roll():
    assert add_months(date(2024, 1, 15), -2) == date(2023, 11, 15)
    assert add_months(date(2024, 11, 15), 3) == date(2025, 2, 15)


def test_end_of_month_rule():
    assert add_months(date(2024, 4, 30), 1, end_of_month=True) == date(2024, 5, 31)
    assert add_months(date(2024, 4, 30), 1, end_of_month=False) == date(2024, 5, 30)
    assert is_end_of_month(date(2024, 2, 29))
