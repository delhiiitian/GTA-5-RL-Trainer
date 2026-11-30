"""Find the Game PC on the LAN automatically (no manual IP).

Order used by `discover_game_host`:
 1. the last host that worked (cached in `.last_game_host`) and the host you passed, if reachable
 2. the Game PC's UDP broadcast beacon (UDP 5558, sent by `rl_server.py`)
 3. a TCP scan of every local /24 subnet for the RL port (works with an older server without the beacon)

Every candidate is verified with a real protocol round-trip (a harmless "release controls" message),
so another service that happens to use port 5555 is not mistaken for the game server.
"""

from __future__ import annotations

import json
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable, Optional

from shared.rl_protocol import (
    DEFAULT_RL_PORT,
    RLAction,
    configure_tcp_socket,
    pack_action,
    tcp_recv_packet,
    tcp_send_packet,
    unpack_observation,
)

BEACON_PORT = 5558
BEACON_MAGIC = "GTAVRL1"
DEFAULT_CACHE_FILE = Path(".last_game_host")
AUTO_NAMES = ("", "auto", "scan", "discover")


def local_ipv4s() -> list[str]:
    """This machine's non-loopback IPv4 addresses."""
    ips: list[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith(("127.", "169.254.")) and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    try:  # the interface that routes to the internet / LAN gateway (no packet is actually sent)
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        probe.connect(("10.255.255.255", 1))
        ip = probe.getsockname()[0]
        probe.close()
        if not ip.startswith(("127.", "169.254.")) and ip not in ips:
            ips.append(ip)
    except OSError:
        pass
    return ips


def _port_open(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def verify_server(host: str, port: int = DEFAULT_RL_PORT, timeout: float = 3.0) -> bool:
    """True if `host:port` answers like the GTA V RL bridge (reply parses as an observation)."""
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            configure_tcp_socket(sock, timeout_sec=timeout)
            tcp_send_packet(sock, pack_action(RLAction(release_all=True)))
            unpack_observation(tcp_recv_packet(sock))
            return True
    except (OSError, ValueError, EOFError):
        return False


def probe_host(host: str, port: int = DEFAULT_RL_PORT, connect_timeout: float = 1.5, reply_timeout: float = 2.0) -> str:
    """'ok' (answers like the RL bridge) | 'open_no_reply' (port open, no valid reply: busy / stale
    connection) | 'unreachable' (refused / timed out / no route)."""
    try:
        sock = socket.create_connection((host, port), timeout=connect_timeout)
    except OSError:
        return "unreachable"
    try:
        configure_tcp_socket(sock, timeout_sec=reply_timeout)
        tcp_send_packet(sock, pack_action(RLAction(release_all=True)))
        unpack_observation(tcp_recv_packet(sock))
        return "ok"
    except (OSError, ValueError, EOFError):
        return "open_no_reply"
    finally:
        sock.close()


def listen_for_beacon(timeout: float = 3.0, beacon_port: int = BEACON_PORT) -> Optional[tuple[str, int]]:
    """Wait for the Game PC's broadcast. Returns (ip, rl_port) or None."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("", beacon_port))
        deadline = time.monotonic() + max(0.1, timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return None
            sock.settimeout(remaining)
            try:
                data, addr = sock.recvfrom(2048)
            except socket.timeout:
                return None
            text = data.decode("utf-8", errors="replace")
            if not text.startswith(BEACON_MAGIC + ";"):
                continue
            try:
                payload = json.loads(text.split(";", 1)[1])
                return addr[0], int(payload.get("port", DEFAULT_RL_PORT))
            except (ValueError, TypeError):
                continue
    except OSError:
        return None
    finally:
        sock.close()


def scan_subnets(
    port: int = DEFAULT_RL_PORT,
    prefixes: Optional[Iterable[str]] = None,
    timeout: float = 0.3,
    workers: int = 128,
) -> list[str]:
    """TCP-scan x.y.z.1-254 of each local /24 (or the given 'x.y.z' prefixes) for an open `port`."""
    if prefixes is None:
        prefixes = sorted({".".join(ip.split(".")[:3]) for ip in local_ipv4s()})
    own = set(local_ipv4s())
    hosts = [f"{pfx}.{i}" for pfx in prefixes for i in range(1, 255)]
    hosts = [h for h in hosts if h not in own] + [h for h in hosts if h in own]  # own IP last (single-PC setups)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        flags = list(pool.map(lambda h: _port_open(h, port, timeout), hosts))
    return [h for h, ok in zip(hosts, flags) if ok]


def _read_cache(cache_file: Optional[Path]) -> Optional[str]:
    if cache_file is None:
        return None
    try:
        text = Path(cache_file).read_text(encoding="utf-8").strip()
        return text or None
    except OSError:
        return None


def _write_cache(cache_file: Optional[Path], host: str) -> None:
    if cache_file is None:
        return
    try:
        Path(cache_file).write_text(host + "\n", encoding="utf-8")
    except OSError:
        pass


def discover_game_host(
    port: int = DEFAULT_RL_PORT,
    preferred: Optional[str] = None,
    cache_file: Optional[Path | str] = DEFAULT_CACHE_FILE,
    beacon_wait: float = 3.0,
    scan: bool = True,
    verbose: bool = True,
    prefixes: Optional[Iterable[str]] = None,
    beacon_port: int = BEACON_PORT,
) -> Optional[str]:
    """Return the Game PC's IP, or None if it cannot be found."""

    def log(msg: str) -> None:
        if verbose:
            print(f"[DISCOVER] {msg}", flush=True)

    cache_path = Path(cache_file) if cache_file is not None else None
    tried: set[str] = set()
    for cand in (preferred if preferred and preferred.lower() not in AUTO_NAMES else None, _read_cache(cache_path)):
        if cand and cand not in tried:
            tried.add(cand)
            state = probe_host(cand, port)
            explicit = cand == preferred
            # a cached address must have answered the protocol; only an address the user typed may be silent (busy)
            if state == "ok" or (explicit and state == "open_no_reply"):
                log(f"Game PC at {cand}:{port} (known host{'' if state == 'ok' else ', port open but not replying'})")
                if state == "ok":
                    _write_cache(cache_path, cand)
                return cand

    if beacon_wait > 0:
        log(f"Listening {beacon_wait:.0f}s for the Game PC beacon on UDP {beacon_port} ...")
        found = listen_for_beacon(beacon_wait, beacon_port)
        if found is not None:
            ip, rl_port = found
            if rl_port == port and verify_server(ip, port, timeout=2.0):
                log(f"Game PC found via beacon: {ip}:{port}")
                _write_cache(cache_path, ip)
                return ip
            log(f"Beacon from {ip} ignored (port {rl_port}, wanted {port})")

    if scan:
        log("No beacon; scanning the local network for the RL server port ...")
        open_hosts = scan_subnets(port, prefixes=prefixes)
        for ip in open_hosts:
            if verify_server(ip, port, timeout=2.5):
                log(f"Game PC found by scan: {ip}:{port}")
                _write_cache(cache_path, ip)
                return ip
        if open_hosts:
            # Port 5555 is also Android ADB over Wi-Fi (phones, hotspots...). A host that does not speak the RL
            # protocol is NOT the Game PC, so it is never adopted or cached.
            log(f"Port {port} is open on {', '.join(open_hosts)} but they do not speak the RL protocol "
                f"(an Android phone's ADB port?). Ignored. Start run_rl_server.bat on the Game PC or pass --host <IP>.")
    log("Game PC not found.")
    return None


def resolve_game_host(configured: str, port: int = DEFAULT_RL_PORT, cache_file: Optional[Path | str] = DEFAULT_CACHE_FILE) -> str:
    """Host to use at startup. 'auto'/empty -> discover (exit if not found). A set IP that does not
    answer falls back to discovery; if that also fails the configured IP is kept (the env keeps retrying)."""
    configured = (configured or "").strip()
    if configured.lower() in AUTO_NAMES:
        found = discover_game_host(port, cache_file=cache_file)
        if found is None:
            print("[DISCOVER] Nothing found yet - will keep searching until the Game PC appears.", flush=True)
            return ""  # empty host: the environment keeps searching on every retry
        return found
    print(f"[DISCOVER] Checking configured host {configured}:{port} ...", flush=True)
    state = probe_host(configured, port)
    if state == "ok":
        print(f"[DISCOVER] {configured}:{port} is the Game PC.", flush=True)
        return configured
    if state == "open_no_reply":
        print(
            f"[DISCOVER] {configured}:{port} is open but did not reply (server busy with an old connection? "
            f"restart run_rl_server.bat). Using it.",
            flush=True,
        )
        return configured
    print(f"[DISCOVER] {configured}:{port} is NOT reachable - searching the network ...", flush=True)
    found = discover_game_host(port, preferred=None, cache_file=cache_file)
    if found is not None:
        print(f"[DISCOVER] Using {found} instead of {configured}", flush=True)
        return found
    print(f"[DISCOVER] Not found yet - will keep searching (last known: {configured}).", flush=True)
    return configured
