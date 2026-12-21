"""App-only check for a short, hand-picked list of official hostnames.

It never changes the model score or the evaluation results. Matching is on the
exact hostname, so lookalikes and user-content hosts are not covered.
"""

from urllib.parse import unquote, urlparse

KNOWN_HOSTS = frozenset(
    """google.com www.google.com accounts.google.com mail.google.com
    youtube.com www.youtube.com paypal.com www.paypal.com amazon.com www.amazon.com
    en.wikipedia.org stackoverflow.com linkedin.com www.linkedin.com
    microsoft.com www.microsoft.com apple.com www.apple.com support.apple.com
    docs.python.org chatgpt.com eui.edu.eg""".split()
)
# Paths that commonly forward the visitor to another site.
FORWARDERS = ("/url", "redir", "/amp/", "/link", "/safety/go", "/away", "/l.php")


def is_known_official(url):
    p = urlparse(url)
    try:
        port = p.port
    except ValueError:
        return False
    rest = unquote(unquote(f"{p.query}#{p.fragment}")).lower()
    path = unquote(p.path).lower()
    return (
        p.scheme.lower() == "https"
        and p.netloc.lower() in {p.hostname, f"{p.hostname}:443"}
        and port in (None, 443)
        and p.hostname in KNOWN_HOSTS
        and "//" not in rest
        and not any(s in path for s in FORWARDERS)
    )
