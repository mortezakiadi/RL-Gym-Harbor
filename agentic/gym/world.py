"""The incident world: a small online shop with a dozen services, one planted fault per incident.

Everything an agent can see (metrics, logs, deploys, configs) is generated from the incident's
spec and its seed, so the same incident always looks the same. The spec holds the answer
(which service is at fault and why); it lives only in the gym image and the grader's answer key,
never in anything the agent reads.

What makes it realistic, and what makes guessing fail:
  - Faults cascade. A broken database makes checkout time out, which makes the gateway return
    503s. The callers log MORE errors than the culprit, because they serve more traffic, so
    "blame the service with the most errors" picks a victim.
  - Every incident has an unrelated deploy nearby, so "blame the latest deploy" is often wrong.
  - Every service has background noise: deprecation warnings, slow requests, retried emails.
  - Some faults point at the wrong service on purpose: when the cache runs out of memory, the
    database gets busy and slow, but the database is not the cause.
"""
import json
import random
from datetime import datetime, timedelta

BUCKETS, BUCKET_MIN = 12, 5          # metrics: the last 60 minutes in 5-minute buckets

# name: (what it is, language/log style, the services it calls)
SERVICES = {
    "web-frontend":        ("Web front end (Next.js) that renders the shop pages", "node", ["api-gateway"]),
    "api-gateway":         ("API gateway (Envoy) that routes every API call", "envoy", ["auth", "catalog", "checkout", "search"]),
    "auth":                ("Sign-in and session service (Go)", "go", ["users-db", "redis-cache"]),
    "catalog":             ("Product catalog service (Java, Spring Boot)", "java", ["redis-cache", "search"]),
    "search":              ("Product search service (Java)", "java", ["search-index"]),
    "checkout":            ("Checkout service (Java, Spring Boot) that places orders", "java", ["payments", "inventory", "orders-db", "redis-cache"]),
    "payments":            ("Payment service (Go) that charges cards through the payment provider", "go", ["orders-db", "payment-provider"]),
    "inventory":           ("Stock service (Python, FastAPI) that reserves items", "python", ["orders-db", "redis-cache"]),
    "notification-worker": ("Background worker (Python) that sends order emails", "python", ["orders-db", "email-provider"]),
    "orders-db":           ("PostgreSQL 15 database for orders, payments and stock", "postgres", []),
    "users-db":            ("PostgreSQL 15 database for accounts and sessions", "postgres", []),
    "redis-cache":         ("Redis 7 cache shared by several services", "redis", []),
    "search-index":        ("Elasticsearch 8 cluster that holds the search index", "elastic", []),
}
EXTERNAL = {"payment-provider": "an outside card-payment API (HTTPS)", "email-provider": "an outside email-sending API (HTTPS)"}
APPS = [s for s, v in SERVICES.items() if v[1] in ("node", "go", "java", "python", "envoy")]
DBS = ["orders-db", "users-db"]

# The causes an agent may name. The grader compares the service and the cause.
CAUSES = {
    "bad_config_deploy": "a deploy changed a setting to a wrong value",
    "connection_pool_exhausted": "the service's database connection pool is used up",
    "expired_certificate": "a TLS certificate the service relies on has expired",
    "expired_credentials": "the service uses a password or key that was rotated",
    "memory_leak": "the service's memory grows until it is killed and restarted",
    "cache_out_of_memory": "the cache reached its memory limit and rejects writes",
    "disk_full": "the service's disk is full",
    "slow_query": "a database query became slow, usually after a schema change",
    "cpu_throttling": "a deploy lowered the CPU limit and the service is throttled",
}
# Which services each fault can hit.
FAULT_TARGETS = {
    "bad_config_deploy": ["checkout", "payments", "inventory", "catalog", "auth", "search"],
    "connection_pool_exhausted": ["checkout", "inventory", "payments", "notification-worker"],
    "expired_certificate": ["payments", "notification-worker"],
    "expired_credentials": ["auth", "inventory", "notification-worker"],
    "memory_leak": ["checkout", "catalog", "search", "inventory"],
    "cache_out_of_memory": ["redis-cache"],
    "disk_full": ["orders-db", "users-db", "search-index"],
    "slow_query": ["orders-db", "users-db"],
    "cpu_throttling": ["checkout", "payments", "catalog", "search", "auth"],
}


def callers_of(svc):
    return [s for s, v in SERVICES.items() if svc in v[2]]


def upstream(svc):
    """Every service that depends on svc, directly or through others."""
    out, todo = [], [svc]
    while todo:
        cur = todo.pop()
        for c in callers_of(cur):
            if c not in out:
                out.append(c)
                todo.append(c)
    return out


class World:
    def __init__(self, spec):
        self.spec, self.rng = spec, random.Random(spec["seed"])
        r = self.rng
        self.now = datetime(2026, 11, 3, 9, 0) + timedelta(days=r.randint(0, 40), minutes=r.randint(0, 600))
        self.start = spec["start_bucket"]                      # first bad bucket (0 = 60 min ago)
        self.t0 = self.now - timedelta(minutes=BUCKETS * BUCKET_MIN)
        self.fault, self.culprit = spec["fault"], spec["culprit"]
        self.hit = set(upstream(self.culprit))               # services that suffer from the fault
        if self.fault == "cache_out_of_memory":               # cache misses push load onto the databases
            self.hit |= {"orders-db", "users-db"} | set(upstream("orders-db"))
        # A decoy: a harmless short blip in a database, cache or index that the fault does not touch,
        # with its own innocent explanation in the logs. "Blame the deepest thing that looks odd" picks it.
        leaves = [x for x in ("orders-db", "users-db", "redis-cache", "search-index") if x != self.culprit and x not in self.hit]
        self.decoy = r.choice(leaves) if leaves and r.random() < 0.8 else None
        self.deploys = self._deploys()
        self.configs = self._configs()
        self.metrics = {s: self._metrics(s) for s in SERVICES}
        self.logs = {s: self._logs(s) for s in SERVICES}
        self.alert = self._alert()

    # ------------------------------------------------------------------ time helpers
    def t(self, bucket, frac=0.0):
        return self.t0 + timedelta(minutes=(bucket + frac) * BUCKET_MIN)

    def ts(self, dt):
        return dt.strftime("%Y-%m-%dT%H:%M:%S.") + f"{self.rng.randint(0, 999):03d}Z"

    # ------------------------------------------------------------------ deploys
    def _deploys(self):
        r, out = self.rng, []
        f, c = self.fault, self.culprit
        ver = lambda: f"v{r.randint(1, 4)}.{r.randint(0, 30)}.{r.randint(0, 12)}"
        if f in ("bad_config_deploy", "cpu_throttling"):
            out.append({"service": c, "at": self.t(self.start, -0.3), "version": ver(), "change": self._bad_change()})
        if f == "memory_leak":                                  # the leak shipped hours ago
            out.append({"service": c, "at": self.now - timedelta(hours=r.uniform(2.5, 5.5)), "version": ver(),
                        "change": r.choice(["add per-request response caching", "upgrade JSON library", "new product-recommendation call"])})
        if f == "slow_query":                                   # the migration ran through the app that owns the table
            owner = "checkout" if c == "orders-db" else "auth"
            out.append({"service": owner, "at": self.t(self.start, -0.4), "version": ver(),
                        "change": f"schema migration 0{r.randint(120, 199)}_drop_unused_indexes on {c}"})
        if f == "connection_pool_exhausted" and r.random() < 0.5:
            out.append({"service": c, "at": self.now - timedelta(hours=r.uniform(3, 20)), "version": ver(),
                        "change": "add batch export endpoint"})
        # red herrings: harmless deploys, one of them close to the incident start
        others = [s for s in APPS if s != c]
        for k in range(r.randint(1, 3)):
            s = r.choice(others)
            when = self.t(self.start, r.uniform(-0.8, 1.5)) if k == 0 else self.now - timedelta(hours=r.uniform(0.3, 6))
            out.append({"service": s, "at": when, "version": ver(), "change": r.choice([
                "bump logging library to 2.21", "add a metrics label for region", "copy changes on the product page",
                "upgrade base image to the latest patch", "feature flag new-banner turned on for 10% of users",
                "retry email sends up to 5 times", "add a health-check endpoint", "rotate the service's own TLS certificate"])})
        out.sort(key=lambda d: d["at"], reverse=True)
        return out

    def _bad_change(self):
        f, c, r = self.fault, self.culprit, self.rng
        if f == "cpu_throttling":
            self.bad = {"key": "resources.limits.cpu", "value": r.choice(["200m", "250m", "300m"]), "was": "2000m"}
            return "right-size resources: CPU limit 2000m -> " + self.bad["value"]
        choices = {
            "checkout": [("PAYMENTS_TIMEOUT_MS", "50", "3000", "timeout"), ("INVENTORY_URL", "http://inventory-v1.shop.svc:8080", "http://inventory.shop.svc:8080", "dns")],
            "payments": [("PROVIDER_BASE_URL", "https://api.payment-provider.example/v1-old", "https://api.payment-provider.example/v2", "404"), ("PROVIDER_TIMEOUT_MS", "40", "5000", "timeout")],
            "inventory": [("DB_HOST", "orders-db-replica-old", "orders-db", "dns"), ("RESERVATION_TTL_S", "0", "900", "logic")],
            "catalog": [("SEARCH_URL", "http://search-legacy.shop.svc:9200", "http://search.shop.svc:8080", "dns"), ("CACHE_TTL_S", "-1", "300", "logic")],
            "auth": [("SESSION_SIGNING_KEY_ID", "key-2026-10", "key-2026-11", "key"), ("USERS_DB_HOST", "users-db-old", "users-db", "dns")],
            "search": [("INDEX_NAME", "products_v7", "products_v8", "index"), ("ES_TIMEOUT_MS", "30", "2000", "timeout")],
        }[c]
        key, bad, good, kind = r.choice(choices)
        self.bad = {"key": key, "value": bad, "was": good, "kind": kind}
        return r.choice([f"config: set {key}", f"release with updated settings ({key})", f"migrate config to new format, includes {key}"])

    # ------------------------------------------------------------------ configs
    def _configs(self):
        r = self.rng
        cfg = {}
        for s, (_, kind, deps) in SERVICES.items():
            if kind in ("node", "go", "java", "python", "envoy"):
                c = {"replicas": r.choice([2, 3, 4, 6]), "resources.limits.cpu": "2000m", "resources.limits.memory": r.choice(["1Gi", "2Gi", "4Gi"]),
                     "LOG_LEVEL": "info"}
                if any(d in DBS for d in deps):
                    c["DB_POOL_MAX"] = r.choice([20, 30, 50])
                    c["DB_HOST"] = next(d for d in deps if d in DBS)
                if s == "checkout":
                    c.update(PAYMENTS_TIMEOUT_MS="3000", INVENTORY_URL="http://inventory.shop.svc:8080")
                if s == "payments":
                    c.update(PROVIDER_BASE_URL="https://api.payment-provider.example/v2", PROVIDER_TIMEOUT_MS="5000", TLS_CA_BUNDLE="/etc/ssl/provider-ca.pem")
                if s == "inventory":
                    c.update(RESERVATION_TTL_S="900")
                if s == "catalog":
                    c.update(SEARCH_URL="http://search.shop.svc:8080", CACHE_TTL_S="300")
                if s == "auth":
                    c.update(SESSION_SIGNING_KEY_ID="key-2026-11", USERS_DB_HOST="users-db", DB_PASSWORD_SECRET="users-db-auth (rotated 2026-10-01)")
                if s == "search":
                    c.update(INDEX_NAME="products_v8", ES_TIMEOUT_MS="2000")
                if s == "notification-worker":
                    c.update(EMAIL_API="https://api.email-provider.example/v3", DB_PASSWORD_SECRET="orders-db-worker (rotated 2026-10-01)")
            elif kind == "postgres":
                c = {"max_connections": 200, "shared_buffers": "4GB", "disk": "500Gi gp3", "log_min_duration_statement": "1000ms"}
            elif kind == "redis":
                c = {"maxmemory": "6gb", "maxmemory-policy": r.choice(["noeviction", "noeviction", "allkeys-lru"]), "disk": "none (in memory)"}
            else:
                c = {"nodes": 3, "disk_per_node": "200Gi", "index": "products_v8"}
            cfg[s] = c
        f, cp = self.fault, self.culprit
        if f in ("bad_config_deploy", "cpu_throttling"):
            cfg[cp][self.bad["key"]] = self.bad["value"]
        if f == "connection_pool_exhausted":
            cfg[cp]["DB_POOL_MAX"] = r.choice([5, 8, 10])
        if f == "expired_credentials":
            cfg[cp]["DB_PASSWORD_SECRET"] = cfg[cp].get("DB_PASSWORD_SECRET", "orders-db-app (rotated 2026-10-01)").split(" (")[0] + f" (rotated {self.now:%Y-%m-%d}, {self.start * 5 + r.randint(1, 4)} min into the window)"
        if f == "cache_out_of_memory":
            cfg[cp]["maxmemory-policy"] = "noeviction"
        return cfg

    # ------------------------------------------------------------------ metrics
    def _series(self, base, noise, bad=None, ramp=False):
        r, out = self.rng, []
        for b in range(BUCKETS):
            v = base * (1 + r.gauss(0, noise))
            if bad is not None and b >= self.start:
                k = (b - self.start + 1) / (BUCKETS - self.start) if ramp else 1
                v = base + (bad - base) * k * (1 + r.gauss(0, noise / 2))
            out.append(v)
        return out

    def _metrics(self, s):
        r, f, cp = self.rng, self.fault, self.culprit
        kind = SERVICES[s][1]
        m = {}
        rate = {"web-frontend": 900, "api-gateway": 1400, "auth": 300, "catalog": 700, "search": 250, "checkout": 120,
                "payments": 90, "inventory": 150, "notification-worker": 40, "orders-db": 2200, "users-db": 600,
                "redis-cache": 5000, "search-index": 260}[s]
        hit = s in self.hit and s != cp
        bad_err = None
        if hit:
            bad_err = r.uniform(8, 35) if s in ("api-gateway", "web-frontend", "checkout", "catalog") else r.uniform(4, 20)
        if s == cp:
            bad_err = {"memory_leak": r.uniform(3, 9), "cpu_throttling": r.uniform(2, 6), "cache_out_of_memory": r.uniform(2, 6),
                       "slow_query": r.uniform(1, 4), "disk_full": r.uniform(6, 25)}.get(f, r.uniform(6, 30))
        if kind in ("postgres", "redis", "elastic") and s != cp and not hit:
            bad_err = None
        lat_base = {"envoy": 120, "node": 180, "go": 40, "java": 90, "python": 60, "postgres": 4, "redis": 0.6, "elastic": 35}[kind]
        lat_bad = None
        if hit or s == cp:
            lat_bad = lat_base * r.uniform(6, 25)
            if s == cp and f == "slow_query":
                lat_bad = r.uniform(2500, 6000)
            if s == cp and f == "cpu_throttling":
                lat_bad = lat_base * r.uniform(15, 40)
        m["error_rate_pct"] = [max(0, x) for x in self._series(r.uniform(0.05, 0.6), 0.4, bad_err)]
        m["latency_p99_ms"] = self._series(lat_base, 0.15, lat_bad)
        if s == self.decoy:                                    # a blip of 1-2 buckets around the incident start
            for b in range(max(0, self.start - 1), min(BUCKETS, self.start + r.randint(0, 1) + 1)):
                m["latency_p99_ms"][b] *= r.uniform(4, 9)
                m["error_rate_pct"][b] += r.uniform(0.3, 1.5)
        m["requests_per_min"] = self._series(rate, 0.08)
        cpu_bad = None
        if s == cp and f in ("slow_query", "memory_leak"):
            cpu_bad = r.uniform(70, 95)
        if s == cp and f == "cpu_throttling":
            cpu_bad = r.uniform(9, 14)                     # the pod can barely use any CPU: low usage, high throttling
        if f == "cache_out_of_memory" and s in DBS:
            cpu_bad = r.uniform(65, 90)                    # the red herring: the database looks overloaded
        m["cpu_pct"] = self._series(r.uniform(15, 40), 0.15, cpu_bad)
        if kind in ("node", "go", "java", "python", "envoy"):
            lim = {"1Gi": 1024, "2Gi": 2048, "4Gi": 4096}.get(self.configs[s].get("resources.limits.memory"), 2048)
            mem = self._series(lim * r.uniform(0.35, 0.55), 0.03)
            restarts = [0] * BUCKETS
            if s == cp and f == "memory_leak":                 # saw-tooth: grows, killed at the limit, starts again
                level, period = lim * 0.45, r.randint(2, 3)
                for b in range(BUCKETS):
                    if b >= self.start:
                        level = min(lim * 0.99, level + lim * r.uniform(0.18, 0.28))
                        if level >= lim * 0.97:
                            restarts[b] = 1
                            level = lim * r.uniform(0.40, 0.5)
                    mem[b] = level
            m["memory_mb"] = mem
            m["restarts"] = restarts
            m["cpu_throttled_pct"] = self._series(r.uniform(0, 2), 0.5, r.uniform(60, 90) if (s == cp and f == "cpu_throttling") else None)
            if "DB_POOL_MAX" in self.configs[s]:
                mx = self.configs[s]["DB_POOL_MAX"]
                busy = self._series(mx * r.uniform(0.15, 0.35), 0.15, mx if (s == cp and f == "connection_pool_exhausted") else None)
                if s == cp and f == "connection_pool_exhausted":
                    busy = [min(x, mx) for x in busy]
                m["db_pool_in_use"] = busy
                m["db_pool_max"] = mx
        if kind == "postgres":
            mc = self.configs[s]["max_connections"]
            m["active_connections"] = self._series(mc * r.uniform(0.25, 0.45), 0.08)
            m["disk_used_pct"] = self._series(r.uniform(55, 75), 0.01, 100 if (s == cp and f == "disk_full") else None, ramp=False)
            m["slow_queries_per_min"] = self._series(r.uniform(0.2, 1.5), 0.5, r.uniform(150, 600) if (s == cp and f == "slow_query")
                                                     else (r.uniform(20, 60) if (f == "cache_out_of_memory") else None))
        if kind == "redis":
            m["memory_used_pct"] = self._series(r.uniform(55, 80), 0.02, 100 if (s == cp and f == "cache_out_of_memory") else None)
            m["hit_rate_pct"] = self._series(r.uniform(92, 98), 0.01, r.uniform(20, 45) if (s == cp and f == "cache_out_of_memory") else None)
            m["rejected_writes_per_min"] = self._series(0.0, 0, r.uniform(800, 3000) if (s == cp and f == "cache_out_of_memory") else None)
        if kind == "elastic":
            m["disk_used_pct"] = self._series(r.uniform(60, 78), 0.01, r.uniform(95.5, 99) if (s == cp and f == "disk_full") else None)
        if s in ("payments", "notification-worker"):
            days = r.randint(25, 300)
            if s == cp and f == "expired_certificate":
                days = 0
            m["provider_tls_cert_days_left"] = days
        return {k: ([round(x, 2) for x in v] if isinstance(v, list) else v) for k, v in m.items()}

    # ------------------------------------------------------------------ logs
    def _fmt(self, s, level, msg, when):
        kind = SERVICES[s][1]
        if kind == "java":
            return f"{self.ts(when)} {level:<5} [{s},{self.rng.getrandbits(48):012x}] {self.rng.choice(['o.s.w.s.DispatcherServlet', 'c.shop.' + s + '.Service', 'c.zaxxer.hikari.pool.HikariPool'])} : {msg}"
        if kind == "go":
            return json.dumps({"ts": self.ts(when), "level": level.lower(), "svc": s, "msg": msg})
        if kind == "python":
            return f"{self.ts(when)} | {level:<7} | {s}:{self.rng.randint(40, 400)} - {msg}"
        if kind == "node":
            return json.dumps({"time": self.ts(when), "level": {"INFO": 30, "WARN": 40, "ERROR": 50}[level], "msg": msg})
        if kind == "envoy":
            return f"[{self.ts(when)}] \"{msg}\""
        if kind == "postgres":
            return f"{self.ts(when)} UTC [{self.rng.randint(1000, 99999)}] {level.replace('WARN', 'WARNING').replace('INFO', 'LOG')}:  {msg}"
        if kind == "redis":
            return f"{self.rng.randint(1, 9)}:M {when:%d %b %Y %H:%M:%S}.{self.rng.randint(0, 999):03d} {'#' if level != 'INFO' else '*'} {msg}"
        return json.dumps({"@timestamp": self.ts(when), "log.level": level, "message": msg})

    def _normal(self, s):
        r = self.rng
        kind = SERVICES[s][1]
        if kind == "envoy":
            path = r.choice(["/api/catalog/items", "/api/search?q=shoes", "/api/checkout", "/api/auth/session"])
            return "INFO", f"GET {path} HTTP/1.1\" 200 - {r.randint(200, 9000)} {r.randint(20, 200)}ms"
        if kind == "postgres":
            return "INFO", r.choice(["checkpoint complete: wrote 812 buffers (0.3%)", "automatic vacuum of table \"public.orders\": index scans: 1",
                                     f"connection authorized: user=app database={s.split('-')[0]}"])
        if kind == "redis":
            return "INFO", r.choice(["Background saving started", "DB saved on disk", "100 changes in 300 seconds. Saving..."])
        if kind == "elastic":
            return "INFO", r.choice(["[products_v8] took [12ms] total hits [184]", "added node to cluster", "Cluster health status changed from [YELLOW] to [GREEN]"])
        return "INFO", r.choice([f"request completed in {r.randint(8, 120)}ms status=200", "handled request status=200",
                                 f"processed order event id=ord_{r.randint(10000, 99999)}" if s in ("checkout", "notification-worker") else f"cache hit ratio {r.randint(90, 99)}%"])

    def _noise(self, s):
        r = self.rng
        return {
            "catalog": ("WARN", "deprecated field 'price_cents' requested by client app-ios/5.2"),
            "notification-worker": ("WARN", f"email send retry attempt {r.randint(2, 4)}/5 for ord_{r.randint(10000, 99999)}"),
            "search": ("WARN", f"slow search [took {r.randint(600, 1400)}ms] q=\"{r.choice(['running shoes', 'red dress', 'usb-c cable'])}\""),
            "web-frontend": ("WARN", "hydration mismatch on /product page"),
            "auth": ("WARN", "session refresh for expired session, issuing new token"),
            "orders-db": ("WARN", "could not receive data from client: Connection reset by peer"),
            "api-gateway": ("WARN", "GET /api/recommendations HTTP/1.1\" 404 - 0 3ms"),
            "inventory": ("WARN", "stock for sku_20391 below reorder level"),
        }.get(s)

    def _culprit_lines(self):
        """The specific evidence, written by the culprit itself."""
        f, cp, r = self.fault, self.culprit, self.rng
        if f == "bad_config_deploy":
            k = self.bad["kind"]; key, val = self.bad["key"], self.bad["value"]
            return {
                "timeout": [("ERROR", f"call failed: context deadline exceeded after {val}ms ({key}={val})"), ("ERROR", f"request failed: Read timed out after {val}ms")],
                "dns": [("ERROR", f"dial tcp: lookup {val.split('//')[-1].split(':')[0]}: no such host"), ("ERROR", f"connection to {val} failed: Name or service not known")],
                "404": [("ERROR", f"provider returned 404 Not Found for POST {val}/charges"), ("ERROR", "charge failed: unexpected status 404")],
                "logic": [("ERROR", f"reservation rejected: {key}={val} is not a valid value"), ("WARN", f"config {key}={val} treated as 'expire now'")],
                "key": [("ERROR", f"token verification failed: unknown signing key id {val}"), ("ERROR", "sign-in failed: could not sign session")],
                "index": [("ERROR", f"index_not_found_exception: no such index [{val}]"), ("ERROR", "search request failed: 404 from search-index")],
            }[k]
        if f == "connection_pool_exhausted":
            mx = self.configs[cp]["DB_POOL_MAX"]
            return [("ERROR", f"HikariPool-1 - Connection is not available, request timed out after 30000ms (total={mx}, active={mx}, idle=0, waiting={r.randint(40, 300)})"),
                    ("ERROR", "could not get a database connection: pool exhausted"), ("WARN", f"db pool: {mx}/{mx} connections in use, {r.randint(30, 200)} waiting")]
        if f == "expired_certificate":
            prov = "payment-provider" if cp == "payments" else "email-provider"
            return [("ERROR", f"Post \"https://api.{prov}.example\": tls: failed to verify certificate: x509: certificate has expired or is not yet valid"),
                    ("ERROR", f"SSL: CERTIFICATE_VERIFY_FAILED certificate verify failed: certificate has expired (_ssl.c:1006) calling {prov}")]
        if f == "expired_credentials":
            db = "users-db" if cp == "auth" else "orders-db"
            return [("ERROR", f"FATAL: password authentication failed for user \"{cp.replace('-', '_')}\" (host {db})"),
                    ("ERROR", f"could not connect to {db}: authentication failed")]
        if f == "memory_leak":
            return [("ERROR", r.choice(["java.lang.OutOfMemoryError: Java heap space", "MemoryError: unable to allocate array", "fatal error: runtime: out of memory"])),
                    ("WARN", f"GC overhead high: {r.randint(70, 95)}% of time in garbage collection"), ("INFO", "starting service after restart (previous exit: OOMKilled, exit code 137)")]
        if f == "cache_out_of_memory":
            return [("ERROR", "OOM command not allowed when used memory > 'maxmemory'."), ("WARN", "WARNING: maxmemory reached with policy noeviction; rejecting writes")]
        if f == "disk_full":
            if SERVICES[cp][1] == "postgres":
                return [("ERROR", "could not extend file \"base/16384/24576\": No space left on device"), ("ERROR", "PANIC: could not write to file \"pg_wal/xlogtemp.511\": No space left on device")]
            return [("ERROR", "flood stage disk watermark [95%] exceeded on [es-data-1], all indices on this node will be marked read-only"),
                    ("ERROR", "cluster_block_exception: index [products_v8] blocked by: [TOO_MANY_REQUESTS/12/disk usage exceeded flood-stage watermark]")]
        if f == "slow_query":
            tbl = "orders" if cp == "orders-db" else "sessions"
            col = "customer_id" if cp == "orders-db" else "user_id"
            return [("WARN", f"duration: {r.randint(2500, 9000)}.{r.randint(0, 9)} ms  statement: SELECT * FROM {tbl} WHERE {col} = $1 ORDER BY created_at DESC LIMIT 20"),
                    ("WARN", f"duration: {r.randint(2500, 9000)}.{r.randint(0, 9)} ms  execute <unnamed>: SELECT count(*) FROM {tbl} WHERE {col} = $1")]
        if f == "cpu_throttling":
            return [("WARN", f"request took {r.randint(1500, 6000)}ms (slow) status=200"), ("WARN", "health check slow: 2.8s (threshold 1s)"),
                    ("ERROR", "liveness probe deadline exceeded")]
        return []

    def _victim_lines(self, s):
        """What a service that depends on the culprit logs: symptoms, not causes."""
        r, f, cp = self.rng, self.fault, self.culprit
        deps = SERVICES[s][2]
        nxt = next((d for d in deps if d in self.hit or d == cp), None) or cp
        if f == "cache_out_of_memory" and s not in upstream(cp) and s != cp:
            nxt = "orders-db" if "orders-db" in deps else nxt
        kind = SERVICES[s][1]
        if kind == "envoy":
            return [("ERROR", f"POST /api/{nxt}/... HTTP/1.1\" 503 UF upstream connect error or disconnect/reset before headers {r.randint(1000, 3000)}ms"),
                    ("ERROR", f"GET /api/{nxt} HTTP/1.1\" 504 UT upstream request timeout")]
        if kind == "postgres":
            return [("WARN", f"duration: {r.randint(1100, 2400)}.{r.randint(0, 9)} ms  statement: SELECT * FROM products WHERE id = $1"),
                    ("INFO", f"connection authorized: user=app database={s.split('-')[0]}")]
        return [("ERROR", f"call to {nxt} failed: {r.choice(['503 Service Unavailable', 'timeout after 3000ms', 'upstream returned 500'])}"),
                ("ERROR", f"request failed status=500 cause=\"dependency {nxt} unavailable\""), ("WARN", f"circuit breaker for {nxt} is OPEN")]

    def _logs(self, s):
        r = self.rng
        lines = []
        for b in range(BUCKETS):
            for _ in range(r.randint(5, 8)):
                lv, msg = self._normal(s); lines.append((self.t(b, r.random()), lv, msg))
            if s == self.decoy and self.start - 1 <= b <= self.start:
                lines.append((self.t(b, r.random()), "WARN", {"postgres": "checkpoints are occurring too frequently (24 seconds apart); autovacuum of table \"public.events\" running",
                    "redis": "Background saving started by pid 4120 (fork took 912 ms)", "elastic": "[gc][young][1832] overhead, spent [1.1s] collecting in the last [1.4s]"}[SERVICES[s][1]]))
            nz = self._noise(s)
            if nz and r.random() < 0.6:
                lines.append((self.t(b, r.random()), *nz))
            if b >= self.start:
                if s == self.culprit:
                    for _ in range(r.randint(2, 4)):
                        lv, msg = r.choice(self._culprit_lines()); lines.append((self.t(b, r.random()), lv, msg))
                elif s in self.hit:
                    # callers serve more traffic, so they write more error lines than the culprit
                    for _ in range(r.randint(4, 9)):
                        lv, msg = r.choice(self._victim_lines(s)); lines.append((self.t(b, r.random()), lv, msg))
        for d in self.deploys:
            if d["service"] == s and d["at"] >= self.t0:
                lines.append((d["at"], "INFO", f"starting {s} {d['version']}"))
        lines.sort(key=lambda x: x[0])
        return [self._fmt(s, lv, msg, when) for when, lv, msg in lines]

    # ------------------------------------------------------------------ the alert
    def _alert(self):
        s = self.spec["alert_service"]
        m = self.metrics[s]
        if self.rng.random() < 0.5 or "error_rate_pct" not in m:
            text = f"{s}: error rate above 5% for 10 minutes (now {max(m['error_rate_pct'][-3:]):.1f}%)"
        else:
            text = f"{s}: p99 latency above 1000 ms for 10 minutes (now {max(m['latency_p99_ms'][-3:]):.0f} ms)"
        return {"fired_at": self.t(min(BUCKETS - 1, self.start + 2)).strftime("%H:%M UTC"), "text": text}


def make_specs(n, seed=7):
    """n incidents with a spread of faults, culprits, start times and alerting services."""
    r = random.Random(seed)
    combos = [(f, c) for f, cs in FAULT_TARGETS.items() for c in cs]
    specs = []
    for i in range(n):
        f, c = combos[i % len(combos)] if i < len(combos) * 3 else r.choice(combos)
        hit = upstream(c) or [c]
        if f == "cache_out_of_memory":
            hit = upstream("orders-db") + upstream(c)
        front = [s for s in ("api-gateway", "web-frontend", "checkout", "catalog") if s in hit] or hit
        specs.append({"incident": f"INC-{4100 + i}", "seed": r.randint(1, 10**9), "fault": f, "culprit": c,
                      "start_bucket": r.randint(3, 7), "alert_service": r.choice(front)})
    r.shuffle(specs)
    return specs
