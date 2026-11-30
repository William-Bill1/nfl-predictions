"""Windows GitHub HTTPS via the system curl/Schannel executable.

Credentials and request bodies go through stdin, never argv or temporary files.
This adapter makes one attempt; the dispatcher owns retry/reconciliation policy.
"""
import io
import os
from pathlib import Path
import socket
import ssl
import subprocess
import urllib.error
from urllib.parse import urlsplit

MAX_RESPONSE = 8 * 1024 * 1024


def _quote(value):
    if any(c in value for c in '\r\n\x00'):
        raise ValueError('Invalid control character in curl configuration')
    return '"' + value.replace('\\', '\\\\').replace('"', '\\"') + '"'


class Response(io.BytesIO):
    def __init__(self, body, status):
        super().__init__(body)
        self.status = status


def urlopen(request, timeout):
    """One verified HTTPS request, no redirects, implicit retries or curlrc."""
    url = urlsplit(request.full_url)
    if url.scheme != 'https' or url.netloc != 'api.github.com':
        raise ValueError('Windows dispatcher transport only accepts https://api.github.com')
    method = request.get_method()
    if method not in ('GET', 'POST'):
        raise ValueError('Unsupported dispatcher method')
    config = ['url = ' + _quote(request.full_url), 'request = ' + _quote(method)]
    for name, value in request.header_items():
        config.append('header = ' + _quote(name + ': ' + value))
    if request.data is not None:
        # Dispatch bodies are compact JSON; quote backslashes/quotes literally.
        config.append('data-binary = ' + _quote(request.data.decode('utf-8')))
    executable = Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'curl.exe'
    command = [str(executable), '--disable', '--silent', '--show-error',
               '--proto', '=https', '--connect-timeout', str(timeout),
               '--max-time', str(timeout), '--max-filesize', str(MAX_RESPONSE),
               '--write-out', '\n%{http_code}', '--config', '-']
    env = os.environ.copy()
    for name in ('SSLKEYLOGFILE', 'QUICLOGDIR'):
        env.pop(name, None)
    try:
        result = subprocess.run(command, input=('\n'.join(config) + '\n').encode(),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                timeout=timeout + 5, env=env, creationflags=0x08000000)
    except subprocess.TimeoutExpired:
        raise urllib.error.URLError(TimeoutError('Windows HTTPS process timed out')) from None
    except OSError:
        # Conservative for POST: do not claim an unobserved process was not sent.
        raise urllib.error.URLError(OSError('Windows HTTPS process unavailable')) from None
    if result.returncode:
        if result.returncode in (5, 6):
            reason = socket.gaierror('Windows HTTPS name resolution failed')
        elif result.returncode == 7:
            reason = ConnectionRefusedError('Windows HTTPS connection could not be established')
        elif result.returncode == 60:
            reason = ssl.SSLCertVerificationError('Windows HTTPS certificate verification failed')
        else:
            reason = ConnectionError(f'Windows HTTPS transfer failed (curl exit {result.returncode})')
        # Never propagate curl stderr: it can contain request-specific information.
        raise urllib.error.URLError(reason)
    try:
        body, status = result.stdout.rsplit(b'\n', 1)
        status = int(status)
        if not 100 <= status <= 599 or len(body) > MAX_RESPONSE:
            raise ValueError()
    except ValueError:
        raise urllib.error.URLError(ConnectionError('Invalid Windows HTTPS response')) from None
    if not 200 <= status < 300:
        raise urllib.error.HTTPError(request.full_url, status, 'GitHub HTTP error', {}, None)
    return Response(body, status)
