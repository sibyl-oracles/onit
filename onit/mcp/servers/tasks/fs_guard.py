"""Network-filesystem guards for recursive scans (grep / find).

A recursive text grep streams every byte of the tree it walks. On a local
disk that costs CPU and page cache; on an NFS mount it costs the network
link, and it costs it for everyone: one ``grep -rln <token> /raid/data/...``
over a 28 TB NFS export sustained ~300 MB/s of reads and slowed every other
process on the host. ``ionice`` does not help here -- the bottleneck is the
link, not the local block device -- and ``nice`` only throttles the CPU side
of the scan, not the bytes it pulls.

So a recursive scan that would cross a network mount is refused up front,
with a message that says what to do instead. The three escapes are:

  * narrow the path to a local directory (the usual right answer),
  * pass ``allow_network=True`` for a scan the caller really wants
    (bounded by ``timeout`` and the result cap), or
  * set ``ONIT_ALLOW_NETWORK_SCAN=1`` for a deployment that lives on NFS
    and has no local tree to search.

Detection is deliberately cheap and conservative: ``/proc/self/mountinfo``
on Linux, ``mount`` output on macOS/BSD, and the ``//host/share`` UNC form
on Windows. Anything we cannot classify is treated as local, so a missing
or unreadable mount table never blocks a legitimate search.
"""

import os
import re
import subprocess
import sys
from typing import List, Optional, Tuple

# Filesystem types that mean "reading this costs the network link".
NETWORK_FS_TYPES = frozenset(
    {
        "nfs",
        "nfs4",
        "cifs",
        "smb3",
        "smbfs",
        "afs",
        "ceph",
        "glusterfs",
        "lustre",
        "beegfs",
        "gpfs",
        "9p",
        "fuse.sshfs",
        "fuse.rclone",
        "fuse.glusterfs",
        "fuse.cephfs",
        "davfs",
        "ncpfs",
        "ocfs2",
    }
)

# Env switch for deployments whose data lives on NFS by design.
ALLOW_NETWORK_SCAN_ENV = "ONIT_ALLOW_NETWORK_SCAN"


def network_scan_allowed() -> bool:
    """True when the operator opted into recursive scans over network mounts."""
    return os.environ.get(ALLOW_NETWORK_SCAN_ENV, "").strip().lower() in {"1", "true", "yes", "on"}


def _unescape_mountinfo(field: str) -> str:
    """Decode the octal escapes (\\040 for space, ...) mountinfo uses."""
    return re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), field)


def _linux_mounts() -> List[Tuple[str, str]]:
    """(mount_point, fstype) pairs from /proc/self/mountinfo."""
    mounts: List[Tuple[str, str]] = []
    try:
        with open("/proc/self/mountinfo", "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                # Fields: id parent major:minor root mount_point opts [optional...] - fstype source superopts
                parts = line.split()
                if "-" not in parts:
                    continue
                sep = parts.index("-")
                if sep + 1 >= len(parts) or sep < 5:
                    continue
                mounts.append((_unescape_mountinfo(parts[4]), parts[sep + 1]))
    except OSError:
        return []
    return mounts


def _bsd_mounts() -> List[Tuple[str, str]]:
    """(mount_point, fstype) pairs parsed from ``mount`` output on macOS/BSD."""
    # PATH is not guaranteed to carry the sbin directories (a venv-launched
    # server often does not), and a missing mount(8) would silently disable
    # the guard — so try the absolute paths too.
    for argv in (["mount"], ["/sbin/mount"], ["/usr/sbin/mount"], ["/bin/mount"]):
        try:
            out = subprocess.run(
                argv, capture_output=True, text=True, timeout=5, check=False
            ).stdout
        except (OSError, subprocess.SubprocessError):
            continue
        if out:
            break
    else:
        return []
    mounts: List[Tuple[str, str]] = []
    # "10.0.0.1:/export on /Volumes/x (nfs, nodev, nosuid)" or
    # "/dev/disk1s1 on / (apfs, local, journaled)"
    for line in out.splitlines():
        m = re.match(r"^\S+ on (.+?) \(([^,)]+)", line)
        if m:
            mounts.append((m.group(1), m.group(2).strip()))
    return mounts


def list_mounts() -> List[Tuple[str, str]]:
    """(mount_point, fstype) pairs for this host, best effort."""
    if sys.platform.startswith("linux"):
        return _linux_mounts()
    if sys.platform == "win32":
        return []
    return _bsd_mounts()


def _is_network_fstype(fstype: str) -> bool:
    return fstype.lower() in NETWORK_FS_TYPES


def _is_under(path: str, mount_point: str) -> bool:
    if mount_point == os.sep:
        return True
    return path == mount_point or path.startswith(mount_point.rstrip(os.sep) + os.sep)


def network_mount_for(
    path: str, mounts: Optional[List[Tuple[str, str]]] = None
) -> Optional[Tuple[str, str]]:
    """Return the (mount_point, fstype) of the network mount containing
    ``path``, or None when the path is local (or cannot be classified).

    The deepest matching mount wins, so a local bind-mount inside an NFS
    export is correctly reported as local.
    """
    if sys.platform == "win32":
        # UNC path: \\host\share\... -- a network read by definition.
        return ("//", "smb") if path.replace("/", "\\").startswith("\\\\") else None

    if mounts is None:
        mounts = list_mounts()

    target = os.path.realpath(os.path.expanduser(path))
    best: Optional[Tuple[str, str]] = None
    for mount_point, fstype in mounts:
        if not _is_under(target, mount_point):
            continue
        if best is None or len(mount_point) > len(best[0]):
            best = (mount_point, fstype)
    # Only a network filesystem at the deepest mount point means the read
    # leaves the host; a local bind-mount inside an export is local.
    if best is None or not _is_network_fstype(best[1]):
        return None
    return best


def network_scan_refusal(
    path: str, tool: str, mounts: Optional[List[Tuple[str, str]]] = None
) -> Optional[str]:
    """JSON-ready refusal message when ``path`` sits on a network mount.

    Returns None when the scan may proceed (local path, operator opt-in, or
    an unclassifiable mount table).
    """
    if network_scan_allowed():
        return None
    hit = network_mount_for(path, mounts=mounts)
    if hit is None:
        return None
    mount_point, fstype = hit
    return (
        f"Refused: {tool} would recursively read {path}, which is on the "
        f"{fstype} network mount {mount_point}. A recursive scan there streams "
        f"every byte over the network link and starves every other process on "
        f"the host (one such grep sustained ~300 MB/s). Narrow the path to a "
        f"local directory, or pass allow_network=true if you really need this "
        f"scan (it is time-bounded and result-capped)."
    )
