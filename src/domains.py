"""Offline host normalization and parent lookup from PhishGuard."""

from ipaddress import ip_address
from urllib.parse import unquote

import tldextract

# The pinned package supplies an offline Public Suffix List. Group tenants of
# private hosting services under the same ICANN registrable parent.
extract_suffix = tldextract.TLDExtract(
    suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False
)


def normalize_host(host):
    host = unquote(host).strip().lower().rstrip(".")
    try:
        return ip_address(host).compressed
    except ValueError:
        try:
            return host.encode("idna").decode("ascii").rstrip(".")
        except UnicodeError:
            return host


def parent_domain(host):
    """Keep IPs intact. Use the last two labels for unknown suffixes."""
    if ":" in host or host.replace(".", "").isdigit():
        return host
    parts = extract_suffix(host)
    return parts.top_domain_under_public_suffix or ".".join(host.split(".")[-2:])
