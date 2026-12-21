import pytest

from src.known_hosts import is_known_official


@pytest.mark.parametrize(
    "url",
    ["https://google.com/", "https://www.paypal.com/signin", "HTTPS://Google.com"],
)
def test_official(url):
    assert is_known_official(url)


@pytest.mark.parametrize(
    "url",
    [
        "http://google.com",
        "https://google.com.evil.top",
        "https://google.com@evil.top",
        "https://evil@google.com",
        "https://google.com:8080",
        "https://sites.google.com/view/x",
        "https://www.google.com/url?q=evil.top",
        "https://accounts.google.com/x?next=https%3A%2F%2Fevil.top",
        "https://xn--pypal-4ve.com/login",
    ],
)
def test_not_official(url):
    assert not is_known_official(url)
