#!/usr/bin/env python3
"""Isolated Gemma comparisons; never starts/stops production services.

protocol: fresh short ->12K ->12K prefix follow-up ->63K, matching the selected
recorded Gemma fixture. Host paths and devices are explicit CLI inputs. Other suites are separate runs, not an automatic benchmark matrix.
"""
# Phoenix public staging: workstation inputs parameterized; numerical/request protocol retained.
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent


def save(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def request(port, path, body=None, timeout=10):
    return urllib.request.urlopen(urllib.request.Request(
        f'http://127.0.0.1:{port}{path}',
        data=None if body is None else json.dumps(body).encode(),
        headers={'Content-Type': 'application/json'}), timeout=timeout)


def api(port, path, body=None, timeout=10):
    with request(port, path, body, timeout) as response:
        return json.load(response)


def stop(process):
    if process is not None and process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait(timeout=20)


def process_snapshot(pid):
    out = {}
    for task in (Path('/proc')/str(pid)/'task').iterdir():
        try:
            fields = {}
            for line in (task/'status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ['Name', 'Pid', 'Cpus_allowed_list']:
                    fields[key] = value.strip()
            out[task.name] = fields
        except (FileNotFoundError, ProcessLookupError):
            pass
    return out


def build_processes():
    active = []
    names = {'ninja', 'nvcc', 'gcc', 'gcc-14', 'g++', 'g++-14', 'cc1', 'cc1plus',
             'ptxas', 'cicc', 'clang', 'clang++'}
    for path in Path('/proc').iterdir():
        if not path.name.isdigit():
            continue
        try:
            name = (path/'comm').read_text().strip()
            state = (path/'stat').read_text().rsplit(')', 1)[1].split()[0]
            is_build = name in names or (name == 'cmake' and b'--build' in (path/'cmdline').read_bytes().split(b'\0'))
            if is_build and state != 'Z':
                active.append({'pid': int(path.name), 'name': name})
        except (OSError, IndexError):
            pass
    return active


def background_cpu_snapshot():
    # Names and CPU usage only: record competitors without exposing their arguments
    # or altering unrelated desktop/system processes.
    raw = subprocess.check_output(['ps', '-eo', 'pid,comm,pcpu', '--sort=-pcpu'], text=True, timeout=5)
    return {'time': time.monotonic(), 'processes': raw.splitlines()[:21]}


def sample(pid=None, smaps=True):
    gpu = subprocess.check_output(['nvidia-smi', '--query-gpu=index,name,memory.used,memory.free,utilization.gpu,power.draw,temperature.gpu', '--format=csv,noheader,nounits'], text=True, timeout=8)
    memory = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, _, value = line.partition(':')
        if key in ['MemAvailable', 'MemTotal', 'SwapFree', 'SwapTotal']:
            memory[key+'_kib'] = int(value.split()[0])
    sensors = {}
    for sensor in Path('/sys/class/hwmon').glob('hwmon*'):
        try:
            if (sensor/'name').read_text().strip() == 'k10temp':
                sensors = {p.name: int(p.read_text())/1000 for p in sensor.glob('temp*_input')}
        except OSError:
            pass
    proc = {}
    if pid is not None:
        try:
            process_dir = Path('/proc')/str(pid)
            fields = (process_dir/'stat').read_text().rsplit(')', 1)[1].split()
            proc.update(pid=pid, monotonic_s=time.monotonic(), utime_ticks=int(fields[11]),
                        stime_ticks=int(fields[12]), clock_ticks_per_second=os.sysconf('SC_CLK_TCK'))
            for line in (process_dir/'status').read_text().splitlines():
                key, _, value = line.partition(':')
                if key in ['VmRSS', 'VmHWM', 'VmSwap', 'Threads']:
                    proc[key] = value.strip()
            if smaps:
                try:
                    for line in (process_dir/'smaps_rollup').read_text().splitlines():
                        key, _, value = line.partition(':')
                        if key in ['Pss', 'Rss']:
                            proc['smaps_'+key+'_kib'] = int(value.split()[0])
                except OSError as exc:
                    proc['smaps_error'] = repr(exc)
        except (FileNotFoundError, ProcessLookupError):
            pass
    return {'time': time.monotonic(), 'gpu_csv': gpu.strip(), 'memory': memory,
            'cpu_ticks': [int(x) for x in Path('/proc/stat').read_text().splitlines()[0].split()[1:]],
            'cpu_temperatures_c': sensors, 'process': proc, 'build_processes': build_processes()}


def completion(port, name, tokens, output, cache, dest, timeout):
    body = {'prompt': tokens, 'n_predict': output, 'temperature': 0, 'seed': 1,
            'ignore_eos': True, 'cache_prompt': cache, 'stream': True}
    save(dest/(name+'-request.json'), body)
    before = api(port, '/stats')
    start = time.monotonic(); first = None; text = []; last = None
    result = {'id': name, 'input_tokens': len(tokens), 'stats_before': before,
              'started_monotonic_s': start}
    try:
        with request(port, '/completion', body, timeout) as response:
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                item = json.loads(data)
                if 'error' in item:
                    raise RuntimeError(item['error'])
                if item.get('content'):
                    if first is None:
                        first = time.monotonic()-start
                    text.append(item['content'])
                if item.get('stop'):
                    last = item
                if time.monotonic()-start > timeout:
                    raise TimeoutError(f'{name} exceeded {timeout}s')
        if last is None:
            raise RuntimeError('Stream ended without final completion record')
        result.update(timings=last['timings'], truncated=last.get('truncated'), stop=last.get('stop'))
        if last['timings']['predicted_n'] != output:
            raise RuntimeError('Generated token count differs from forced fixture output')
        if last.get('truncated'):
            raise RuntimeError('Context fixture was truncated')
        evaluated = last['timings']['prompt_n'] + last['timings'].get('cache_n', 0)
        if evaluated != len(tokens):
            raise RuntimeError(f'Prompt accounting mismatch: {evaluated} vs {len(tokens)}')
        if name == '12k-followup' and last['timings'].get('cache_n', 0) <= 0:
            raise RuntimeError('The12K prefix follow-up reused no prefix tokens')
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        result.update(first_text_s=first, elapsed_s=time.monotonic()-start, content=''.join(text))
        try:
            result['stats_after'] = api(port, '/stats', timeout=3)
        except Exception as exc:
            result['stats_error'] = repr(exc)
        save(dest/(name+'.json'), result)
        (dest/(name+'-answer.txt')).write_text(result['content'])
    return result


def chat(port, name, prompt, maximum, dest, timeout, structured=False):
    body = {'model': 'gemma4-test', 'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0, 'seed': 1, 'max_tokens': maximum, 'stream': True,
            'stream_options': {'include_usage': True}, 'timings_per_token': True}
    if structured:
        body['response_format'] = {'type': 'json_schema', 'json_schema': {'name': 'arithmetic', 'strict': True,
          'schema': {'type': 'object', 'properties': {'status': {'type': 'string', 'enum': ['ready']},
          'total': {'type': 'integer'}}, 'required': ['status', 'total'], 'additionalProperties': False}}}
    save(dest/(name+'-request.json'), body)
    start = time.monotonic(); first = None; first_visible = None; content = []; reasoning = []
    result = {'id': name, 'started_monotonic_s': start}; finish = None
    try:
        with request(port, '/v1/chat/completions', body, timeout) as response:
            for line in response:
                if not line.startswith(b'data:'):
                    continue
                data = line[5:].strip()
                if data == b'[DONE]':
                    break
                item = json.loads(data)
                if 'error' in item:
                    raise RuntimeError(item['error'])
                for field in ['timings', 'usage']:
                    if item.get(field):
                        result[field] = item[field]
                for choice in item.get('choices', []):
                    delta = choice.get('delta', {})
                    if (delta.get('content') or delta.get('reasoning_content')) and first is None:
                        first = time.monotonic()-start
                    if delta.get('content') and first_visible is None:
                        first_visible = time.monotonic()-start
                    content.append(delta.get('content') or '')
                    reasoning.append(delta.get('reasoning_content') or '')
                    finish = choice.get('finish_reason') or finish
                if time.monotonic()-start > timeout:
                    raise TimeoutError(f'{name} exceeded {timeout}s')
        if finish != 'stop':
            raise RuntimeError(f'Incomplete chat result: finish_reason={finish!r}')
        if structured:
            parsed = json.loads(''.join(content))
            if (not isinstance(parsed, dict) or set(parsed) != {'status', 'total'} or
                parsed['status'] != 'ready' or type(parsed['total']) is not int or parsed['total'] != 31):
                raise RuntimeError(f'Structured result failed semantic/schema check: {parsed}')
            result['structured_check'] = 'PASS'
    except BaseException as exc:
        result['error'] = repr(exc)
        raise
    finally:
        result.update(ttft_s=first, first_text_s=first_visible, elapsed_s=time.monotonic()-start,
                      content=''.join(content), reasoning=''.join(reasoning), finish_reason=finish)
        save(dest/(name+'.json'), result)
        (dest/(name+'-answer.txt')).write_text(result['content'])
    return result


def command(args, port):
    binary = args.binary
    out = [binary, args.model, '--max-context', '65536', '--kv-capacity', '65536',
           '--kv-dtype', 'int8', '--max-concurrency', '1', '--model-id', 'gemma4-test',
           '--host', '127.0.0.1', '--port', str(port), '--structured-output', '--spec', 'none',
           '--no-thinking', '--host-cache-mib', '4096', '--expert-residency', 'host',
           '--expert-cpu-threads', '8', '--expert-cache-mib', args.cache_mib or ('768' if args.profile == 'single' else 'auto')]
    out += ['--device', '0'] if args.profile == 'single' else ['--devices', '0,1', '--tensor-parallel', '--tensor-split', args.split]
    out += ['--expert-prefill-policy',args.policy,'--expert-prefill-threshold',str(args.threshold)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profile', choices=['single', 'dual'])
    parser.add_argument('--suite', choices=['probe', 'short', 'protocol', 'structured', 'coding'], default='short')
    parser.add_argument('--binary',required=True); parser.add_argument('--model',required=True); parser.add_argument('--visible-devices',required=True); parser.add_argument('--protected-service',action='append',default=[]); parser.add_argument('--lock',type=Path,default=Path(tempfile.gettempdir())/f'phoenix-gpu-{os.getuid()}.lock'); parser.add_argument('--split', default='1,1')
    parser.add_argument('--policy', choices=['always-hybrid','primary-prefill','auto'], default='auto')
    parser.add_argument('--threshold', type=int, default=2048)
    parser.add_argument('--cache-mib'); parser.add_argument('--coding-max-tokens', type=int, default=7424)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--no-smaps', action='store_true', help='omit optional per-process Pss/Rss rollup sampling')
    parser.add_argument('--dest', type=Path); parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.coding_max_tokens < 1 or args.coding_max_tokens > 16384 or args.timeout <= 0:
        parser.error('positive timeout and coding output budget1..16384 required')
    try:
        shares = [float(x) for x in args.split.split(',')]
        if len(shares) != 2 or any(not 0 < x < float('inf') for x in shares):
            raise ValueError()
    except ValueError:
        parser.error('--split requires two positive finite shares')
    if args.dry_run:
        print(json.dumps({'argv': command(args, 11440), 'suite': args.suite,
                          'NINFER_EXPERT_TWO_PHASE': '1' if args.profile == 'dual' else '0'}, indent=2)); return
    dest = args.dest or ROOT/'adaptive'/(args.profile+'-'+args.policy+'-'+args.suite+'-'+time.strftime('%H%M%S'))
    dest.mkdir(parents=True, exist_ok=False)
    print('Results:', dest, flush=True)
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    with args.lock.open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        for unit in args.protected_service:
            state = subprocess.check_output(['systemctl', '--user', 'show', unit, '-p', 'ActiveState', '--value'], text=True).strip()
            if state in ['active', 'activating', 'reloading']:
                raise RuntimeError(f'Protected model service {unit} is {state}; coordinator must free resources')
        compute = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,process_name', '--format=csv,noheader'], text=True).strip()
        if compute:
            raise RuntimeError('Other GPU compute active: '+compute)
        builders = build_processes()
        if builders:
            raise RuntimeError('Compilation overlaps requested benchmark: '+str(builders))
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0)); port = sock.getsockname()[1]
        env = os.environ.copy(); env.update(OMP_NUM_THREADS='8', XDG_CACHE_HOME=str(ROOT/'cache'),
            CUDA_VISIBLE_DEVICES=args.visible_devices, NINFER_EXPERT_TWO_PHASE='1' if args.profile == 'dual' else '0')
        for key in ['LD_LIBRARY_PATH', 'GGML_BACKEND_PATH', 'NINFER_EXPERT_REPLY_OVERLAP', 'NINFER_GEMMA_EARLY_MLP']:
            env.pop(key, None)
        argv = command(args, port); process = None; samples = []; event = threading.Event(); violations = []
        report = {'profile': args.profile, 'suite': args.suite, 'policy':args.policy,'threshold':args.threshold,'argv': argv,
                  'experimental_env': {key: value for key,value in env.items() if key.startswith('NINFER_')},
                  'before': sample(), 'background_cpu_before': background_cpu_snapshot(),
                  'smaps_sampling': not args.no_smaps, 'cases': []}
        def monitor():
            while not event.is_set():
                try:
                    current = sample(process.pid if process else None, smaps=not args.no_smaps); samples.append(current); save(dest/'live-status.json', current)
                    reasons = []
                    if current['build_processes']:
                        reasons.append('compilation started during benchmark: '+str(current['build_processes']))
                    if current['memory']['MemAvailable_kib'] < 1024*1024:
                        reasons.append('available RAM below1GiB')
                    if max((float(r.split(',')[-1]) for r in current['gpu_csv'].splitlines()), default=0) >= 88:
                        reasons.append('GPU temperature reached88C')
                    if max(current['cpu_temperatures_c'].values(), default=0) >= 85:
                        reasons.append('CPU temperature reached85C')
                    if reasons:
                        violations.extend(reasons)
                        if process is not None and process.poll() is None:
                            os.killpg(process.pid, signal.SIGTERM)
                except Exception as exc:
                    samples.append({'time': time.monotonic(), 'monitor_error': repr(exc)})
                event.wait(2)
        thread = threading.Thread(target=monitor); thread.start()
        try:
            started = time.monotonic()
            with (dest/'server.log').open('w') as log:
                process = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                deadline = time.monotonic()+240
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        raise RuntimeError(f'Server exited {process.returncode}')
                    try:
                        if api(port, '/health', timeout=2).get('status') == 'ok':
                            break
                    except OSError:
                        pass
                    time.sleep(.5)
                else:
                    raise TimeoutError('Startup exceeded240s')
                report['load_s'] = time.monotonic()-started
                report['startup_monotonic_s'] = time.monotonic()
                report['startup_stats'] = api(port, '/stats')
                capacity = report['startup_stats']['capacity']
                if capacity['max_context'] != 65536 or capacity['kv_capacity_tokens'] != 65536 or capacity['host_kv_bytes'] != 4096*2**20:
                    raise RuntimeError('64K context/KV or4GiB hostprefix capacity not preserved')
                print('Healthy;64K/INT8/4GiB prefix configured', flush=True)
                def keep(result):
                    report['cases'].append(result); save(dest/'results.json', report)
                    save(dest/(result['id']+'-threads.json'), process_snapshot(process.pid))
                    save(dest/(result['id']+'-stats.json'), api(port, '/stats'))
                    print(json.dumps({k:v for k,v in result.items() if k not in ['content','reasoning','stats_before','stats_after']}), flush=True)
                if args.suite in ['short', 'protocol']:
                    archive = None
                    if args.suite == 'protocol':
                        text = ''.join(f'Archive record {i:05d}: The local backup copied 42 files and skipped 8 files. Verify the manifest before restoring the archive.\n' for i in range(3200))
                        archive = api(port, '/tokenize', {'content': text, 'add_special': True}, timeout=60)['tokens']
                        if len(archive) < 63000:
                            raise RuntimeError('Archive fixture shorter than63000 tokens')
                    short = api(port, '/tokenize', {'content': 'A local language model can use system RAM while idle because', 'add_special': True})['tokens']
                    if len(short) != 11:
                        raise RuntimeError('Short fixture tokenizer differs from original11 tokens')
                    keep(completion(port, 'short', short, 128, False, dest, args.timeout))
                    if archive is not None:
                        for name, length, output, cached in [('12k',12000,64,True),('12k-followup',12064,32,True),('63k',63000,32,False)]:
                            keep(completion(port, name, archive[:length], output, cached, dest, args.timeout))
                        keep(chat(port, 'structured', 'Return a JSON object with status ready and total equal to19+12.', 128, dest, args.timeout, True))
                elif args.suite == 'structured':
                    keep(chat(port, 'structured', 'Return a JSON object with status ready and total equal to19+12.', 128, dest, args.timeout, True))
                elif args.suite == 'coding':
                    prompt = (ROOT/'coding-tests/prompt.txt').read_text()
                    keep(chat(port, 'coding-cache', prompt, args.coding_max_tokens, dest, args.timeout))
                    report['coding_grading'] = 'Exact answer captured; run the seven fixed checks after reviewing/applying its diff. Completion alone is not a pass.'
        except BaseException as exc:
            report['error'] = repr(exc)
            raise
        finally:
            try:
                stop(process)
            finally:
                event.set(); thread.join(timeout=15)
                report['samples'] = samples; report['monitoring_failure'] = violations
                try:
                    report['after'] = sample()
                    report['background_cpu_after'] = background_cpu_snapshot()
                except Exception as exc:
                    report['after_error'] = repr(exc)
                save(dest/'results.json', report)
                print('Owned server stopped; results retained.', flush=True)


if __name__ == '__main__':
    main()
