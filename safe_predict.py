"""Supplementary offline input validation for the existing hostname-only model.
Run from the project root. Does not retrain, overwrite or contact websites.
"""
import argparse
import ipaddress
import os
import re
import time
from urllib.parse import urlsplit


def validate_url(raw):
    s = raw.strip()
    if not s or any(c.isspace() or ord(c) < 32 or ord(c) == 127 for c in s):
        raise ValueError('empty input or whitespace inside URL')
    if '\\' in s:
        raise ValueError('backslashes are unsupported')
    if not re.match(r'^https?://', s, re.I):
        if '://' in s or re.match(r'^[A-Za-z][A-Za-z0-9+.-]*:(?![0-9])', s):
            raise ValueError('only HTTP and HTTPS are supported')
        if s.startswith('/'):
            raise ValueError('an absolute URL or hostname is required')
        s = 'https://' + s
    try:
        p = urlsplit(s)
        host = p.hostname
        port = p.port
    except ValueError as exc:
        raise ValueError('invalid host or port') from exc
    if not host or p.username is not None or p.password is not None:
        raise ValueError('missing hostname or unsupported embedded credentials')
    if not host.isascii() or ':' in host:
        raise ValueError('Unicode hostnames and IPv6 are outside this model scope')
    if host.endswith('.'):
        raise ValueError('trailing-dot hostnames are outside this model scope')
    if port == 0 or p.netloc.endswith(':'):
        raise ValueError('invalid port')
    try:
        ipaddress.IPv4Address(host)
    except ValueError:
        labels = host.split('.')
        if (len(host) > 253 or len(labels) < 2 or
            not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', x, re.I) for x in labels) or
            not re.fullmatch(r'(?:[a-z]{2,63}|xn--[a-z0-9-]{1,59})', labels[-1], re.I)):
            raise ValueError('invalid or unsupported hostname')
    # The original model only uses the host and port; omit path/query/fragment.
    return 'https://' + host.lower() + (':' + str(port) if port is not None else '') + '/'


def self_test():
    cases = [('https://example.com', True), ('example.org/path', True),
             ('http://192.0.2.1:8080/', True), ('not a URL', False),
             ('ftp://example.org', False), ('https://', False),
             ('https://example.com:99999', False), ('', False),
             ('https://user@example.com', False), ('https://[::1]', False),
             ('https://example..com', False), ('https://example.com:', False)]
    for raw, expected in cases:
        try:
            validate_url(raw)
            accepted = True
        except ValueError:
            accepted = False
        assert accepted == expected, repr(raw)
        print('PASS:', repr(raw), 'accepted' if accepted else 'rejected')
    print(f'{len(cases)}/{len(cases)} input validation checks passed.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--self-test', action='store_true')
    ap.add_argument('urls', nargs='*')
    args = ap.parse_args()
    if args.self_test:
        self_test()
        return
    if not args.urls:
        ap.error('provide one or more URLs or --self-test')
    os.environ['ITER'] = '2'
    from predict_url import check, THRESHOLD
    if not 0 < THRESHOLD < 1:
        raise ValueError('THRESHOLD must be between 0 and 1')
    print('Offline hostname screening; a low risk score does not prove a website is safe.')
    for raw in args.urls:
        try:
            canonical = validate_url(raw)
        except ValueError as exc:
            print(f'{raw!r}: INVALID / UNSUPPORTED - {exc} (no prediction)')
            continue
        start = time.perf_counter()
        score = float(check([canonical])[0])
        verdict = 'PHISHING RISK FLAG' if score >= THRESHOLD else 'NOT FLAGGED (not verified safe)'
        print(f'{raw!r}: {verdict}; score={score:.4f}; {(time.perf_counter()-start)*1000:.1f} ms')
    print('No websites were opened. Original model and files were not modified.')


if __name__ == '__main__':
    main()
