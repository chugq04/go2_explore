"""Reserve a local DDS domain across bridge and sensor processes (Linux)."""
import fcntl
import os
from pathlib import Path
import sys


def mapper_domains(proc=Path('/proc')):
    busy={}
    for pid in proc.iterdir():
        if not pid.name.isdigit():continue
        try:
            cmd=(pid/'cmdline').read_bytes().split(b'\0')
            if not cmd or cmd[0].split(b'/')[-1] not in (b'fastlio_mapping',b'laserMapping'):continue
            env=dict(item.split(b'=',1) for item in (pid/'environ').read_bytes().split(b'\0') if b'=' in item)
            busy[int(env.get(b'ROS_DOMAIN_ID',b'0'))]=pid.name
        except (OSError,ValueError):continue
    return busy


def reserve(directory,requested,busy):
    if requested and (not requested.isdecimal() or not 0<=int(requested)<=232):
        raise ValueError('Invalid OFFICE_DOMAIN_ID (expected 0..232)')
    candidates=[int(requested)] if requested else range(91,102)
    for domain in candidates:
        if domain in busy:
            print(f'DDS domain {domain} already has a mapper (PID {busy[domain]}); skipping.',file=sys.stderr)
            continue
        lock=(directory/f'domain-{domain}.lock').open('a')
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close();continue
        return domain,lock
    raise RuntimeError('No free simulation domain. Choose another OFFICE_DOMAIN_ID; do not reuse an active mapper.')


if __name__=='__main__':
    try:domain,lock=reserve(Path('mapping_output'),os.environ.get('OFFICE_DOMAIN_ID'),mapper_domains())
    except (RuntimeError,ValueError) as exc:sys.exit(str(exc))
    os.set_inheritable(lock.fileno(),True)
    os.environ.update(ROS_DOMAIN_ID=str(domain),OFFICE_LOCK_FD=str(lock.fileno()))
    os.execv(sys.executable,[sys.executable,'-m','mapping.bridge',*sys.argv[1:]])
