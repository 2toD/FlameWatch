#!/usr/bin/env python3
"""Run a command with kernel-enforced offline access restrictions.

Linux seccomp also covers native extensions and child processes. Unix sockets
remain available for local multiprocessing. The default denies IP sockets;
--allow-local permits loopback TCP and CANN's local interface queries while
blocking external destinations. The Ascend toolkit and driver remain host inputs.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.util
import errno
import json
import os
from pathlib import Path
import platform
import socket
import sys


class Comparison(ctypes.Structure):
    _fields_ = [('arg', ctypes.c_uint), ('op', ctypes.c_int),
                ('datum_a', ctypes.c_uint64), ('datum_b', ctypes.c_uint64)]


def deny_ip_sockets():
    if platform.system() != 'Linux':
        raise RuntimeError('kernel network isolation requires Linux seccomp')
    library = ctypes.util.find_library('seccomp')
    if not library:
        raise RuntimeError('libseccomp is required; isolation cannot be skipped')
    lib = ctypes.CDLL(library, use_errno=True)
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_syscall_resolve_name.restype = ctypes.c_int
    lib.seccomp_rule_add_array.argtypes = [ctypes.c_void_p, ctypes.c_uint32,
                                         ctypes.c_int, ctypes.c_uint, ctypes.POINTER(Comparison)]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    ctx = lib.seccomp_init(0x7fff0000)  # SCMP_ACT_ALLOW
    if not ctx:
        raise RuntimeError('seccomp initialization failed')
    try:
        syscall = lib.seccomp_syscall_resolve_name(b'socket')
        if syscall < 0:
            raise RuntimeError('socket syscall is unavailable')
        for family in (socket.AF_INET, socket.AF_INET6):
            rule = Comparison(0, 4, family, 0)  # SCMP_CMP_EQ on domain
            result = lib.seccomp_rule_add_array(ctx, 0x00050000 | errno.EPERM,
                                                syscall, 1, ctypes.byref(rule))
            if result != 0:
                raise RuntimeError(f'seccomp rule failed: {result}')
        result = lib.seccomp_load(ctx)
        if result != 0:
            raise RuntimeError(f'seccomp load failed: {result}')
    finally:
        lib.seccomp_release(ctx)


def verify_isolation():
    blocked = []
    for family in (socket.AF_INET, socket.AF_INET6):
        try:
            with socket.socket(family, socket.SOCK_STREAM):
                pass
        except OSError as exc:
            if exc.errno != errno.EPERM:
                raise
            blocked.append(int(family))
        else:
            raise RuntimeError('IP socket creation was not blocked')
    left, right = socket.socketpair(socket.AF_UNIX)
    try:
        left.sendall(b'offline-ipc')
        if right.recv(32) != b'offline-ipc':
            raise RuntimeError('local IPC self-check failed')
    finally:
        left.close()
        right.close()
    return dict(scope='kernel_ip_socket_denial', blocked_families=blocked,
                unix_ipc=True, inherited_by_children=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receipt', type=Path, required=True)
    parser.add_argument('--allow-local', action='store_true', help='allow CANN local IPC while blocking external destinations')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ['--'] else args.command
    if not command:
        parser.error('a command is required after --')
    if args.receipt.exists():
        raise ValueError('isolation receipt exists; use a new run')
    if args.allow_local:
        from network_guard import restrict_network, verify_local_isolation
        result = restrict_network(args.receipt.with_suffix('.network.jsonl'))
        result['checks'] = verify_local_isolation()
    else:
        deny_ip_sockets()
        result = verify_isolation()
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    with args.receipt.open('x') as stream:
        json.dump(dict(**result, command=command, pid=os.getpid()), stream, indent=2)
        stream.write('\n')
    os.environ.update(FLAMEWATCH_NO_NETWORK='1', HF_HUB_OFFLINE='1',
                      TRANSFORMERS_OFFLINE='1', UV_OFFLINE='1', PYTHONNOUSERSITE='1')
    os.execvp(command[0], command)


if __name__ == '__main__':
    main()
