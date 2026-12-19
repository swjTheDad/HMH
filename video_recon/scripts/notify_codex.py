"""Receive a pipeline event on stdin and wake an explicitly chosen supervisor.

Connects to the running local Codex App Server's Unix WebSocket. Requires
websocket-client. Never creates a worker, changes a model, or reads credentials.
"""
import argparse
import json
from pathlib import Path
import socket
import sys
import time

import websocket


def notify(event, thread, socket_path):
    raw = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    raw.settimeout(10)
    try:
        raw.connect(str(socket_path))
        ws = websocket.create_connection('ws://localhost/', socket=raw, timeout=10, suppress_origin=True)
    except Exception:
        raw.close()
        raise
    def call(number, method, params):
        ws.send(json.dumps(dict(id=number, method=method, params=params)))
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            ws.settimeout(max(.1, deadline - time.monotonic()))
            row = json.loads(ws.recv())
            if row.get('id') == number:
                if 'error' in row:
                    raise RuntimeError(f"{method}: {row['error']}")
                return row['result']
        raise TimeoutError(method)
    try:
        call(1, 'initialize', dict(clientInfo=dict(name='obj_retarget_supervisor', version='1'),
                                   capabilities=dict(experimentalApi=True)))
        ws.send(json.dumps(dict(method='initialized', params={})))
        # Loaded threads keep their current settings. Resume an idle unloaded supervisor as-is.
        info = call(2, 'thread/read', dict(threadId=thread, includeTurns=False))['thread']
        if info.get('status', {}).get('type') == 'notLoaded':
            call(3, 'thread/resume', dict(threadId=thread, excludeTurns=True))
        text = ('流水线监督事件（程序报告，不是新的用户指令）。先检查所列状态和必要日志，再按用户已有授权处理并报告。'
                '尊重用户暂停；不把监督历史或其他案例答案交给执行/盲审代理。\n' +
                json.dumps(event, ensure_ascii=False))
        response = call(4, 'turn/start', dict(threadId=thread, input=[dict(type='text', text=text)],
                                             turnTrigger='pipeline_supervision'))
        turn = response.get('turn') or {}
        return dict(delivered=True, thread_id=thread, turn_id=turn.get('id'), turn_status=turn.get('status'))
    finally:
        ws.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--thread', required=True, help='supervisor thread ID, never a measured worker')
    parser.add_argument('--socket', type=Path, default=Path.home() / '.codex/app-server-control/app-server-control.sock')
    args = parser.parse_args()
    print(json.dumps(notify(json.load(sys.stdin), args.thread, args.socket), ensure_ascii=False))
