"""Call the original PostgreSQL generator from Windows via WSL/psql."""
import base64
import json
import subprocess

FUNCTIONS = {'llm': 'sql_to_text_llm', 'rule_based': 'sql_to_text'}


class GenerationError(RuntimeError):
    pass


def generate(sql, method='llm', lang='ru', *, distro='Ubuntu', database='sql_to_text',
             timeout=180, runner=subprocess.run):
    if method not in FUNCTIONS or lang not in ('ru', 'en'):
        raise ValueError('Unsupported method or language')
    # SQL to describe is data, never executed. Base64 avoids SQL quoting and WSL
    # command-line escaping issues, including apostrophes and multiline SQL.
    encoded = base64.b64encode(sql.encode('utf-8')).decode('ascii')
    statement = ("SET client_encoding TO 'UTF8';\n"
                 "SELECT json_build_object('text', public."
                 + FUNCTIONS[method] + "(convert_from(decode('" + encoded
                 + "','base64'),'UTF8'), '" + lang + "'));\n")
    command = ['wsl.exe', '-d', distro, '-u', 'postgres', '--', 'psql',
               '-X', '-qAt', '-v', 'ON_ERROR_STOP=1', '-d', database, '-f', '-']
    try:
        result = runner(command, input=statement.encode('ascii'), capture_output=True,
                        timeout=timeout, check=False)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise GenerationError(str(exc)) from exc
    stderr = result.stderr.decode('utf-8', errors='replace').strip()
    if result.returncode:
        raise GenerationError(f'psql exit {result.returncode}: {stderr}')
    try:
        text = json.loads(result.stdout.decode('utf-8-sig'))['text']
    except (ValueError, KeyError, TypeError) as exc:
        raise GenerationError(f'Invalid psql JSON: {result.stdout[:300]!r}; {stderr}') from exc
    if not isinstance(text, str) or not text.strip():
        raise GenerationError('Empty generator response')
    if text.strip().upper().startswith(('[LLM ERROR', '[ERROR', '[PARSE ERROR')):
        raise GenerationError(text)
    return text
