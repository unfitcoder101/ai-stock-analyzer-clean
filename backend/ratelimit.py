"""
Per-client sliding-window rate limiting with bounded memory.

Client identity
---------------
By default the identity is the TCP peer address (request.client.host). Forwarding
headers are NOT trusted unless the operator names exactly one header that a
proxy in front of the app overwrites on every request:

    TRUSTED_CLIENT_IP_HEADER=CF-Connecting-IP     # ONLY after verifying, see SECURITY.md 4a

Render's articles say Cloudflare fronts all traffic and overwrites CF-Connecting-IP,
but that is UNVERIFIED for this deployment, and the app cannot check per request that
a value came from the proxy. The safe default is therefore no trusted header.
X-Forwarded-For is never used: Cloudflare
appends to it, so its entries are partly caller-controlled and the length of the
proxy chain behind it is undocumented.

A trusted header value must parse as a single IP address; anything else falls back
to the peer address, so malformed or spoofed values cannot mint new identities.
IPv6 clients are grouped per /64, the smallest block a single subscriber is
normally assigned, so rotating addresses inside one allocation does not help.

Memory
------
At most `max_identities` (identity, path) entries are stored. Every check first
removes up to `sweep_batch` expired entries from the least-recently-seen end
(bounded work per request), and when the table is full the least-recently-seen
entry is evicted. All state changes happen under one lock.
"""
import collections
import ipaddress
import threading
import time


def client_identity(peer_host, headers, trusted_header=""):
    """Return a stable identity string for rate limiting.

    peer_host: request.client.host (may be None or a non-IP test name)
    headers: mapping with case-insensitive .get (Starlette Headers)
    trusted_header: header name to trust, or "" to trust none
    """
    raw = None
    if trusted_header:
        value = headers.get(trusted_header)
        if value is not None:
            value = value.strip()
            if 0 < len(value) <= 64 and "," not in value:
                raw = value
    for candidate in (raw, peer_host):
        if not candidate:
            continue
        try:
            ip = ipaddress.ip_address(candidate)
        except ValueError:
            continue
        if ip.version == 6 and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        if ip.version == 6:
            return str(ipaddress.ip_network(f"{ip}/64", strict=False))
        return str(ip)
    # peer is not an IP (e.g. a unix socket or test client): one shared bucket
    return f"peer:{peer_host or 'unknown'}"


class RateLimiter:
    def __init__(self, limits, max_identities=10_000, sweep_batch=64, clock=time.monotonic):
        self.limits = limits                     # path -> (max requests, window seconds)
        self.max_identities = max_identities
        self.sweep_batch = sweep_batch
        self.clock = clock
        self._lock = threading.Lock()
        self._entries = collections.OrderedDict()  # (identity, path) -> (window, deque[timestamps])

    def __len__(self):
        with self._lock:
            return len(self._entries)

    def clear(self):
        with self._lock:
            self._entries.clear()

    def _sweep(self, now):
        for _ in range(self.sweep_batch):
            if not self._entries:
                return
            key, (window, q) = next(iter(self._entries.items()))
            if q and now - q[-1] < window:
                return                           # oldest entry still active: stop (bounded work)
            self._entries.popitem(last=False)

    def check(self, identity, path):
        """Return (allowed, retry_after_seconds). Paths without a rule are always allowed."""
        rule = self.limits.get(path)
        if rule is None:
            return True, 0
        limit, window = rule
        now = self.clock()
        key = (identity, path)
        with self._lock:
            self._sweep(now)
            entry = self._entries.get(key)
            if entry is None:
                while len(self._entries) >= self.max_identities:
                    self._entries.popitem(last=False)
                q = collections.deque()
                self._entries[key] = (window, q)
            else:
                q = entry[1]
                self._entries.move_to_end(key)
            while q and now - q[0] >= window:
                q.popleft()
            if len(q) >= limit:
                return False, max(1, int(window - (now - q[0])) + 1)
            q.append(now)
            return True, 0
