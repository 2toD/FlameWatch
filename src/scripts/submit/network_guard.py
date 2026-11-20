"""Allow local IPC while rejecting non-loopback socket destinations on Linux.

The seccomp listener checks native and Python connect/sendto/sendmsg calls in
this process and its descendants. A small forked supervisor reads socket
addresses; the model processes cannot silently fall back if it exits. This is
an offline execution guard for the packaged programs, not a hostile-code sandbox.
"""
from __future__ import annotations

import ctypes as C
import ctypes.util
import errno
import ipaddress
import json
import os
from pathlib import Path
import signal
import socket
import struct


class Data(C.Structure):
    _fields_ = [('nr', C.c_int), ('arch', C.c_uint), ('ip', C.c_ulonglong),
                ('args', C.c_ulonglong * 6)]


class Request(C.Structure):
    _fields_ = [('id', C.c_ulonglong), ('pid', C.c_uint), ('flags', C.c_uint), ('data', Data)]


class Response(C.Structure):
    _fields_ = [('id', C.c_ulonglong), ('val', C.c_longlong),
                ('error', C.c_int), ('flags', C.c_uint)]


class Iovec(C.Structure):
    _fields_ = [('base', C.c_void_p), ('length', C.c_size_t)]


class Message(C.Structure):
    _fields_ = [('name', C.c_void_p), ('namelen', C.c_uint),
                ('iov', C.c_void_p), ('iovlen', C.c_size_t),
                ('control', C.c_void_p), ('controllen', C.c_size_t), ('flags', C.c_int)]


def address_allowed(data):
    if len(data) < 2:
        return False
    family = struct.unpack_from('=H', data)[0]
    if family in (socket.AF_UNIX, socket.AF_UNSPEC):
        return True
    # psutil/CANN queries interfaces through the local Linux kernel, not IP.
    if family == 16 and len(data) >= 12:  # AF_NETLINK, sockaddr_nl
        return struct.unpack_from('=II', data, 4) == (0, 0)
    if family == socket.AF_INET and len(data) >= 8:
        return ipaddress.IPv4Address(data[4:8]).is_loopback
    if family == socket.AF_INET6 and len(data) >= 24:
        addr = ipaddress.IPv6Address(data[8:24])
        return addr.is_loopback or bool(addr.ipv4_mapped and addr.ipv4_mapped.is_loopback)
    return False


def _read(libc, pid, pointer, size):
    if not pointer or not 0 < size <= 256:
        raise ValueError('invalid socket address')
    buffer = C.create_string_buffer(size)
    local = Iovec(C.addressof(buffer), size)
    remote = Iovec(pointer, size)
    got = libc.process_vm_readv(pid, C.byref(local), 1, C.byref(remote), 1, 0)
    if got != size:
        raise OSError(C.get_errno(), 'cannot inspect socket address')
    return buffer.raw


def _serve(lib, libc, fd, syscalls, parent, log_path):
    # If the owning pipeline exits, this listener must not outlive it.
    libc.prctl(1, signal.SIGTERM, 0, 0, 0)  # PR_SET_PDEATHSIG
    if os.getppid() != parent:
        os._exit(1)
    log = open(log_path, 'x', buffering=1)
    log.write(json.dumps(dict(pid=os.getpid(), parent=parent, scope='loopback_and_unix_only')) + '\n')
    request = C.pointer(Request())
    response = C.pointer(Response())
    while True:
        C.memset(request, 0, C.sizeof(Request))
        status = lib.seccomp_notify_receive(fd, request)
        if status in (-errno.EINTR, -errno.ENOENT):
            continue
        if status:
            os._exit(2)
        item = request.contents
        allowed = False
        reason = None
        try:
            args = item.data.args
            call = syscalls[item.data.nr]
            if call == 'connect':
                pointer, length = args[1], args[2]
            elif call == 'sendto':
                pointer, length = args[4], args[5]
            else:
                raw = _read(libc, item.pid, args[1], C.sizeof(Message))
                message = Message.from_buffer_copy(raw)
                pointer, length = message.name, message.namelen
            # No destination means an already connected socket or local fd IPC.
            allowed = not pointer or address_allowed(_read(libc, item.pid, pointer, min(length, 128)))
            if lib.seccomp_notify_id_valid(fd, item.id):
                continue
        except Exception as exc:
            reason = type(exc).__name__
        response.contents.id = item.id
        response.contents.val = 0
        response.contents.error = 0 if allowed else -errno.EPERM
        response.contents.flags = 1 if allowed else 0  # SECCOMP_USER_NOTIF_FLAG_CONTINUE
        if not allowed:
            log.write(json.dumps(dict(pid=item.pid, syscall=item.data.nr, denied=True, reason=reason)) + '\n')
        status = lib.seccomp_notify_respond(fd, response)
        if status not in (0, -errno.ENOENT):
            os._exit(3)


def restrict_network(log_path):
    library = C.util.find_library('seccomp')
    if not library or not hasattr(os, 'fork'):
        raise RuntimeError('Linux seccomp notification support is required')
    log_path = Path(log_path)
    if log_path.exists():
        raise ValueError('network log exists; use a new run')
    log_path.parent.mkdir(parents=True, exist_ok=True)
    lib = C.CDLL(library, use_errno=True)
    libc = C.CDLL(None, use_errno=True)
    libc.process_vm_readv.argtypes = [C.c_int, C.POINTER(Iovec), C.c_ulong,
                                     C.POINTER(Iovec), C.c_ulong, C.c_ulong]
    libc.process_vm_readv.restype = C.c_ssize_t
    lib.seccomp_init.argtypes = [C.c_uint]
    lib.seccomp_init.restype = C.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [C.c_char_p]
    lib.seccomp_load.argtypes = [C.c_void_p]
    lib.seccomp_release.argtypes = [C.c_void_p]
    lib.seccomp_notify_fd.argtypes = [C.c_void_p]
    lib.seccomp_notify_receive.argtypes = [C.c_int, C.POINTER(Request)]
    lib.seccomp_notify_respond.argtypes = [C.c_int, C.POINTER(Response)]
    lib.seccomp_notify_id_valid.argtypes = [C.c_int, C.c_ulonglong]
    lib.seccomp_rule_add_array.argtypes = [C.c_void_p, C.c_uint, C.c_int, C.c_uint, C.c_void_p]
    context = lib.seccomp_init(0x7fff0000)
    if not context:
        raise RuntimeError('seccomp initialization failed')
    calls = {}
    try:
        for name in ('connect', 'sendto', 'sendmsg'):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr < 0 or lib.seccomp_rule_add_array(context, 0x7fc00000, nr, 0, None):
                raise RuntimeError('seccomp notification rule failed: ' + name)
            calls[nr] = name
        # The packaged programs do not use batched datagrams or io_uring.
        for name in ('sendmmsg', 'io_uring_setup'):
            nr = lib.seccomp_syscall_resolve_name(name.encode())
            if nr >= 0 and lib.seccomp_rule_add_array(context, 0x00050000 | errno.EPERM, nr, 0, None):
                raise RuntimeError('seccomp denial rule failed: ' + name)
        if lib.seccomp_load(context):
            raise RuntimeError('seccomp notification filter could not be loaded')
        fd = lib.seccomp_notify_fd(context)
        if fd < 0:
            raise RuntimeError('seccomp listener is unavailable')
        parent = os.getpid()
        child = os.fork()
        if child == 0:
            try:
                _serve(lib, libc, fd, calls, parent, str(log_path))
            finally:
                os._exit(4)
        os.close(fd)
        return dict(scope='seccomp_socket_destination_allowlist', supervisor_pid=child,
                    allowed=['AF_UNIX', 'AF_NETLINK kernel peer', 'IPv4 loopback', 'IPv6 loopback'],
                    inherited_by_children=True, log=str(log_path))
    finally:
        lib.seccomp_release(context)


def verify_local_isolation():
    # Every forbidden call is rejected before a packet can be sent.
    for family, address in ((socket.AF_INET, ('192.0.2.1', 9)),
                            (socket.AF_INET6, ('2001:db8::1', 9))):
        for kind in (socket.SOCK_STREAM, socket.SOCK_DGRAM):
            with socket.socket(family, kind) as client:
                try:
                    client.connect(address) if kind == socket.SOCK_STREAM else client.sendto(b'x', address)
                except OSError as exc:
                    if exc.errno != errno.EPERM:
                        raise
                else:
                    raise RuntimeError('external socket destination was permitted')
    with socket.socket() as server:
        server.bind(('127.0.0.1', 0))
        server.listen(1)
        with socket.socket() as client:
            client.connect(server.getsockname())
            peer, _ = server.accept()
            with peer:
                client.sendall(b'offline-local')
                if peer.recv(32) != b'offline-local':
                    raise RuntimeError('loopback IPC failed')
    left, right = socket.socketpair()
    with left, right:
        left.sendmsg([b'unix-ipc'])
        if right.recv(32) != b'unix-ipc':
            raise RuntimeError('Unix sendmsg IPC failed')
    return dict(external_ipv4_ipv6_tcp_udp_blocked=True, loopback_tcp=True, unix_sendmsg=True)
