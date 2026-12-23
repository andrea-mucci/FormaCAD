"""One private M1 workspace per machine. No automatic retries or credential files."""

import fcntl
import json
import os
import time
from dataclasses import dataclass
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from urllib.request import HTTPRedirectHandler, Request, build_opener

MAX_OUTPUT = 8192
STOP = Decimal("22")
CAP = Decimal("25")


@dataclass(frozen=True)
class Vendor:
    url: str
    model: str
    secret: str
    incoming: str
    outgoing: str


VENDORS = {
    "google": Vendor(
        "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions",
        "gemini-3.1-flash-lite",
        "GEMINI_API_KEY",
        "0.25",
        "1.50",
    ),
    "openai": Vendor(
        "https://api.openai.com/v1/chat/completions",
        "gpt-5.4-mini",
        "OPENAI_API_KEY",
        "0.75",
        "4.50",
    ),
    "modelrun": Vendor(
        "https://openrouter.ai/api/v1/chat/completions",
        "qwen/qwen3.8-27b",
        "OPENROUTER_API_KEY",
        "0.20",
        "1.40",
    ),
}


def private(path):
    path = Path(path).expanduser().resolve()
    if any((p / ".git").exists() for p in (path, *path.parents)):
        raise ValueError("use a private directory outside the repository")
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    if path.stat().st_mode & 0o077:
        raise ValueError("private workspace requires mode 0700")
    return path


def digest(text):
    return sha256(text.encode()).hexdigest()


def cost(vendor, n, m):
    return (Decimal(vendor.incoming) * n + Decimal(vendor.outgoing) * m) / 1_000_000


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def _post(vendor, data, key):
    request = Request(
        vendor.url,
        data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer " + key},
    )
    with build_opener(NoRedirect()).open(request, timeout=180) as response:
        return json.loads(response.read(4_000_000))


def _sync(file, obj):
    file.write(json.dumps(obj, allow_nan=False) + "\n")
    file.flush()
    os.fsync(file.fileno())


class Blocked(RuntimeError):
    """Stop the batch before scheduling further attempts."""


class Client:
    def __init__(self, vendor):
        self.vendor = vendor
        self.spec = VENDORS[vendor]
        self.home = private(os.environ["FORMACAD_M1_HOME"])

        self.scope = "cli"
        self.last = None
        self.conversation = None
        self.seen = set()

    def authorize(self, request, scope=None):
        policy = json.loads((self.home / "consent.json").read_text())
        record = policy.get(digest(request), {})
        if (
            record.get("scope") != (scope or self.scope)
            or self.vendor not in record.get("vendors", [])
            or not os.getenv(self.spec.secret)
        ):
            raise Blocked("missing M1 consent or local credentials")

    def reserve(self, scope, route, journal):
        if scope not in {"development", "sealed"} or not journal.is_dir():
            raise Blocked("missing run journal")
        if scope == "sealed":
            # One marker per model and arm, even if a panel is copied elsewhere.
            (self.home / f"sealed-{self.vendor}-{route}.used").touch(exist_ok=False)
        self.scope = scope
        self.route = route

    def begin(self, request, route, previous):
        from .prompt import prompt

        self.authorize(request)
        if self.scope != "cli" and route != self.route:
            raise Blocked("wrong route")
        if previous is not None and (
            not self.last
            or not request.startswith(self.last[0] + " ")
            or self.last[1] != route
            or json.dumps(previous, sort_keys=True) != self.last[2]
        ):
            raise Blocked("unrelated revision")
        if self.scope == "sealed" and digest(request) in self.seen:
            raise Blocked("sealed prefix already used")
        self.seen.add(digest(request))
        self.conversation = (request, route, prompt(route, request, previous))
        self.last = None

    def observe(self, state):
        request, route, messages = self.conversation
        if state.get("design"):
            self.last = (request, route, json.dumps(state["document"], sort_keys=True))
        if state.get("errors"):
            feedback = json.dumps(state["errors"][:16], default=str, ensure_ascii=False)[:5000]
            messages[2:] = [
                dict(role="assistant", content=self.raw[:30000]),
                dict(
                    role="user", content="Local checks failed. Repair the whole draft. " + feedback
                ),
            ]

    def complete(self):
        if not self.conversation:
            raise Blocked("no active request")
        request, route, messages = self.conversation
        self.authorize(request)
        spec = self.spec
        payload = dict(model=spec.model, messages=messages, reasoning_effort="medium")
        if self.vendor == "openai":
            payload.update(max_completion_tokens=MAX_OUTPUT, store=False)
        else:
            payload["max_tokens"] = MAX_OUTPUT
        if self.vendor == "modelrun":
            payload.pop("reasoning_effort")
            payload.update(
                reasoning={"enabled": True},
                provider={
                    "only": ["modelrun"],
                    "allow_fallbacks": False,
                    "data_collection": "deny",
                    "max_price": {
                        "prompt": float(spec.incoming),
                        "completion": float(spec.outgoing),
                    },
                },
            )
        raw = json.dumps(payload, ensure_ascii=False).encode()
        # Budget on bytes plus framing, with no cache or discount assumption.
        reserve = cost(spec, len(raw) + 2048, MAX_OUTPUT)
        with (self.home / "ledger.jsonl").open("a+") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_EX)
            ledger.seek(0)
            events = [json.loads(line) for line in ledger]
            if events and events[-1]["state"] != "settled":
                raise Blocked("reconcile unpriced attempt before more spending")
            spent = sum(Decimal(e["cost"]) for e in events if e["state"] == "settled")
            if spent + reserve >= STOP:
                raise Blocked("M1 shutdown threshold would bind")
            t = time.monotonic()
            seq = len(events) // 2
            _sync(
                ledger,
                dict(
                    state="reserved",
                    seq=seq,
                    vendor=self.vendor,
                    scope=self.scope,
                    route=route,
                    call=payload,
                    time=time.time(),
                    max_usd=str(reserve),
                    cap=str(CAP),
                    stop=str(STOP),
                ),
            )
            response = None
            try:
                response = _post(spec, raw, os.environ[spec.secret])
                usage = response["usage"]
                n, m = usage["prompt_tokens"], usage["completion_tokens"]
                if min(n, m) < 0 or type(n) is not int or type(m) is not int:
                    raise ValueError
                charged = cost(spec, n, m)
                if self.vendor == "modelrun":
                    charged = Decimal(str(usage["cost"]))
                if not charged.is_finite() or charged < 0:
                    raise ValueError
                result = response["choices"][0]["message"]["content"]
                if not isinstance(result, str):
                    result = ""
            except Exception as exc:
                _sync(
                    ledger,
                    dict(
                        state="unknown",
                        seq=seq,
                        seconds=time.monotonic() - t,
                        error=type(exc).__name__,
                        response=response,
                    ),
                )
                raise Blocked("unpriced model call, batch halted") from None
            seconds = time.monotonic() - t
            _sync(
                ledger,
                dict(
                    state="settled",
                    seq=seq,
                    cost=str(charged),
                    total=str(spent + charged),
                    seconds=seconds,
                    response=response,
                ),
            )
            if charged > reserve or spent + charged >= STOP:
                raise Blocked("stop M1 and check usage")
            self.raw = result
            return result, dict(seq=seq, cost=float(charged), seconds=seconds, input=n, output=m)
