import json
import os
import subprocess
import urllib.error
import urllib.request
from types import SimpleNamespace

import pytest

from scripts import ontario_dispatch as dispatcher
from scripts import windows_github_transport as transport

TOKEN = 'synthetic-private-token'


def result(code=0, body=b'{}', status=200):
    return SimpleNamespace(returncode=code, stdout=body + b'\n' + str(status).encode(),
                           stderr=TOKEN.encode())


def mock_process(monkeypatch, responses):
    calls = []
    responses = iter(responses)
    def run(argv, **kwargs):
        calls.append((argv, kwargs))
        value = next(responses)
        if isinstance(value, Exception):
            raise value
        return value
    monkeypatch.setattr(transport.subprocess, 'run', run)
    return calls


def client():
    return dispatcher.GitHub(TOKEN, opener=transport.urlopen, sleep=lambda _: None)


def test_get_and_secret_not_in_argv_or_error(monkeypatch):
    calls = mock_process(monkeypatch, [result(body=json.dumps({'object': {'sha': 'a'*40}}).encode())])
    monkeypatch.setenv('SSLKEYLOGFILE', 'synthetic-logging-path')
    assert client().main_sha() == 'a'*40
    argv, kw = calls[0]
    assert TOKEN not in repr(argv)
    assert TOKEN.encode() in kw['input']
    assert '--disable' == argv[1]
    assert '--retry' not in argv and '--location' not in argv and '--insecure' not in argv
    assert kw['timeout'] == dispatcher.HTTP_TIMEOUT + 5
    assert 'SSLKEYLOGFILE' not in kw['env']
    assert os.environ['SSLKEYLOGFILE'] == 'synthetic-logging-path'


def test_post_body_preserved_and_one_request(monkeypatch):
    calls = mock_process(monkeypatch, [result(body=b'', status=204)])
    assert client().dispatch('sunday_morning') == 204
    assert len(calls) == 1
    config = calls[0][1]['input'].decode()
    assert 'request = "POST"' in config
    assert 'sunday_morning' in config
    assert 'data-binary' in config


@pytest.mark.parametrize('failure', [result(code=18), result(code=28),
    result(status=503), result(body=b'bad', status=0),
    subprocess.TimeoutExpired('curl', 20), FileNotFoundError('missing')])
def test_uncertain_post_is_never_retried(monkeypatch, failure):
    calls = mock_process(monkeypatch, [failure])
    with pytest.raises(dispatcher.DispatchUncertain) as exc:
        client().dispatch('sunday_morning')
    assert len(calls) == 1
    assert TOKEN not in str(exc.value)


@pytest.mark.parametrize('code', [5, 6, 7])
def test_proven_connection_failure_not_marked_accepted(monkeypatch, code):
    calls = mock_process(monkeypatch, [result(code=code)])
    with pytest.raises(dispatcher.NetworkError):
        client().dispatch('sunday_morning')
    assert len(calls) == 1


def test_get_retries_remain_bounded(monkeypatch):
    calls = mock_process(monkeypatch, [result(code=18)] * dispatcher.HTTP_ATTEMPTS)
    with pytest.raises(dispatcher.NetworkError) as exc:
        client().main_sha()
    assert len(calls) == dispatcher.HTTP_ATTEMPTS
    assert TOKEN not in str(exc.value)


def test_http_errors_keep_existing_meanings(monkeypatch):
    mock_process(monkeypatch, [result(status=401)])
    with pytest.raises(dispatcher.AuthUnavailable):
        client().main_sha()
    mock_process(monkeypatch, [result(status=404)])
    assert client().capture_names() == []


def test_certificate_failure_stays_verified(monkeypatch):
    mock_process(monkeypatch, [result(code=60)])
    request = urllib.request.Request('https://api.github.com/repos/a/b')
    with pytest.raises(urllib.error.URLError) as exc:
        transport.urlopen(request, timeout=2)
    import ssl
    assert isinstance(exc.value.reason, ssl.SSLCertVerificationError)


@pytest.mark.parametrize('url', ['http://api.github.com/repos/a/b', 'https://other.example/',
    'https://api.github.com@other.example/'])
def test_other_origins_refused_before_process(monkeypatch, url):
    calls = mock_process(monkeypatch, [])
    with pytest.raises(ValueError):
        transport.urlopen(urllib.request.Request(url), timeout=2)
    assert not calls


def test_config_escaping_and_controls():
    assert transport._quote('a"b\\c') == '"a\\"b\\\\c"'
    with pytest.raises(ValueError):
        transport._quote('header\nurl = "https://other.example"')


def test_oversize_response_refused(monkeypatch):
    monkeypatch.setattr(transport, 'MAX_RESPONSE', 2)
    calls = mock_process(monkeypatch, [result(body=b'123')])
    with pytest.raises(urllib.error.URLError):
        transport.urlopen(urllib.request.Request('https://api.github.com/'), timeout=2)
    assert '--max-filesize' in calls[0][0]


def test_windows_default_selects_adapter(monkeypatch):
    with monkeypatch.context() as m:
        m.setattr(dispatcher.os, 'name', 'nt')
        gh = dispatcher.GitHub(TOKEN)
    assert gh._open is transport.urlopen


def test_dispatch_json_round_trips_in_stdin(monkeypatch):
    calls = mock_process(monkeypatch, [result(body=b'', status=204)])
    client().dispatch('sunday_morning')
    config = calls[0][1]['input'].decode()
    line = next(x for x in config.splitlines() if x.startswith('data-binary = '))
    encoded = line.split(' = ', 1)[1]
    assert json.loads(json.loads(encoded)) == {'ref': 'main', 'inputs': {'slot': 'sunday_morning'}}
