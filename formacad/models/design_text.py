"""Text-only operation set prediction and typed number copying. No target geometry."""

from dataclasses import dataclass, field as dataclass_field
from decimal import Decimal
import re
from typing import NamedTuple

import torch
from torch import nn

from formacad.data.design_schema import (
    ASSEMBLY_FIELDS,
    ASSEMBLY_OPS,
    ASSEMBLY_OPERANDS,
    ASSEMBLY_PROGRAMS,
    FIELDS,
    OPS,
    PROGRAMS,
    Program,
    required,
)
from formacad.models import checkpoint
from formacad.models.subwords import Pieces


SCHEMA = "formacad.text-graph.v1"
ASSEMBLY_SCHEMA = "formacad.text-graph.v2"
CLAUSE_SCHEMA = "formacad.text-graph.v3"
BINDING_SCHEMA = "formacad.text-graph.v4"
RELATION_SCHEMA = "formacad.text-graph.v5"
GROUNDING_SCHEMA = "formacad.text-graph.v6"
SUBWORD_SCHEMA = "formacad.text-graph.v7"
ISSUES = ("complete", "omission", "unsupported", "conflict")
OWNERS = (*ASSEMBLY_OPS, "floor", "flange", "fit", "ignore")
DIRECTIONS = (None, "clockwise", "counterclockwise")
BASES = ("radial", "diametral")
MISSING = (None, *ASSEMBLY_FIELDS)
MAX_LEN = 128
INFERENCE_LIMIT = 192
SPECIAL = ("<pad>", "<unk>", "<number>")
NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)")
LEX = re.compile(NUMBER.pattern + r"|[^\W\d_]+|[^\s]", re.UNICODE)
ROLES = ("ignore", *FIELDS)
ASSEMBLY_ROLES = ("ignore", *ASSEMBLY_FIELDS)
LENGTH_UNITS = {
    "mm",
    "millimeter",
    "millimeters",
    "millimetre",
    "millimetres",
    "cm",
    "centimeter",
    "centimeters",
    "centimetre",
    "centimetres",
}
ANGLE = {"°", "deg", "degrees", "degree"}


@dataclass(frozen=True)
class Request:
    tokens: tuple[str, ...]
    positions: tuple[int, ...]
    numbers: tuple[str, ...]


def _normalize(text, *, clauses, bindings):
    if bindings:
        # Keep the minus in +/-0.02 out of the signed numeric literal.
        text = re.sub(r"\+ */ *-", "±", text)
    if clauses or bindings:
        # Keep drawing rows distinct. Reuse an existing delimiter so that
        # multi-line and semicolon-delimited drawings have identical tokens.
        text = re.sub(r"[\r\n]+", ";", text.strip())
    return text.lower().replace("−", "-")


def parse(text: str, *, limit=MAX_LEN, clauses=False, bindings=False) -> Request:
    if not isinstance(text, str) or not text.strip() or len(text) > 2048:
        raise ValueError("provide a nonempty, short request")
    tokens, positions, numbers = [], [], []
    for word in LEX.findall(_normalize(text, clauses=clauses, bindings=bindings)):
        if NUMBER.fullmatch(word):
            if len(word) > 15:
                raise ValueError("number too long")
            positions.append(len(tokens))
            numbers.append(word)
            word = SPECIAL[2]
        tokens.append(word)
    if not len(tokens) <= limit <= INFERENCE_LIMIT:
        raise ValueError("request exceeds token limit")
    return Request(tuple(tokens), tuple(positions), tuple(numbers))


def vocabulary(requests):
    return [*SPECIAL, *sorted({t for r in requests for t in r.tokens} - set(SPECIAL))]


def encode(requests, vocab, width=MAX_LEN):
    lookup = {s: i for i, s in enumerate(vocab)}
    if not requests or not max(len(r.tokens) for r in requests) <= width <= INFERENCE_LIMIT:
        raise ValueError("invalid batch length")
    return torch.tensor(
        [[lookup.get(t, 1) for t in r.tokens] + [0] * (width - len(r.tokens)) for r in requests],
        dtype=torch.long,
    )


class Output(NamedTuple):
    operations: torch.Tensor
    roles: torch.Tensor
    ask: torch.Tensor


class BindingOutput(NamedTuple):
    operations: torch.Tensor
    roles: torch.Tensor
    ask: torch.Tensor
    missing: torch.Tensor
    direction: torch.Tensor
    basis: torch.Tensor


class RelationOutput(NamedTuple):
    operations: torch.Tensor
    roles: torch.Tensor
    ask: torch.Tensor
    missing: torch.Tensor
    direction: torch.Tensor
    basis: torch.Tensor
    owner: torch.Tensor
    issue: torch.Tensor


class GroundedOutput(NamedTuple):
    operations: torch.Tensor
    roles: torch.Tensor
    ask: torch.Tensor
    missing: torch.Tensor
    direction: torch.Tensor
    basis: torch.Tensor
    owner: torch.Tensor
    issue: torch.Tensor
    endpoints: torch.Tensor


def align_phrases(sentence, request, phrases):
    """Align literal evidence to inclusive token endpoints, including its own number.

    Offsets are measured in the same normalized stream used at inference. Reject
    partial tokens, repeated substrings and numeric-only or multi-value labels.
    """
    normalized = _normalize(sentence, clauses=True, bindings=True)
    words = list(LEX.finditer(normalized))
    starts = {m.start(): i for i, m in enumerate(words)}
    ends = {m.end(): i for i, m in enumerate(words)}
    result = {}
    for field, literal in phrases.items():
        phrase = _normalize(literal, clauses=True, bindings=True)
        begin = normalized.find(phrase)
        end = begin + len(phrase)
        if (
            field not in ASSEMBLY_FIELDS
            or not phrase
            or begin not in starts
            or end not in ends
            or normalized.find(phrase, begin + 1) != -1
        ):
            raise ValueError("unmatched or ambiguous support phrase")
        a, b = starts[begin], ends[end]
        if a == b or sum(a <= pos <= b for pos in request.positions) != 1:
            raise ValueError("expected one labelled quantity per phrase")
        result[field] = (a, b)
    return result


def support_spans(request, endpoints):
    """Read each field's start and end independently, with no target graph.

    A pair in reverse order, padding or spanning multiple values gives no
    evidence. These estimates never override a refusal or fill a missing field.
    """
    if endpoints.shape != (len(request.tokens), len(ASSEMBLY_FIELDS), 2):
        raise ValueError("unexpected evidence shape")
    result = {}
    for field, (a, b) in zip(ASSEMBLY_FIELDS, endpoints.argmax(dim=0).tolist(), strict=True):
        if a < b and sum(a <= pos <= b for pos in request.positions) == 1:
            result[field] = (a, b)
    return result


def owner_targets(ops, roles):
    """Only for labelled training examples. A wall has a different owner by family."""
    owners = {key: op for op in ops for key in ASSEMBLY_OPERANDS[op]}
    owners.update(ignore="ignore", floor="floor", flange="flange", tolerance="fit")
    if ops[0] != "planter":
        owners["clearance"] = "fit"
    return tuple(OWNERS.index(owners[key]) for key in roles)


def component_probs(ops, roles, owner):
    """Reweight competing field assignments, keeping total mass in each group.

    Family comes exclusively from predicted operation logits. The ignored
    class retains its probability, though a different field may now win.
    """
    if ops[0] not in {"shaft", "planter"}:
        return roles
    groups = (
        (("wall", "floor"),)
        if ops[0] == "planter"
        else (
            ("wall", "shell"),
            ("height", "length", "span"),
        )
    )
    result = roles.clone()
    for fields in groups:
        columns = [ASSEMBLY_ROLES.index(name) for name in fields]
        prior = roles[:, columns]
        votes = owner[:, list(owner_targets(ops, fields))]
        scores = prior.clamp_min(1e-30).log() + 0.5 * votes
        result[:, columns] = scores.softmax(-1) * prior.sum(-1, keepdim=True)
    return result


class Designer(nn.Module):
    """Bidirectional encoder with local word order and independent operation queries."""

    def __init__(
        self,
        size,
        *,
        extended=False,
        bindings=False,
        relations=False,
        grounding=False,
        piece_vocab=None,
    ):
        super().__init__()
        if bindings and not extended:
            raise ValueError("binding queries require assembly roles")
        if relations and not bindings:
            raise ValueError("component ownership requires binding queries")
        if grounding and not relations:
            raise ValueError("phrase supervision requires component ownership")
        self.pieces = None
        if piece_vocab is not None:
            if not grounding or len(piece_vocab) != size:
                raise ValueError("piece vocabulary requires matching grounding model")
            self.pieces = Pieces(piece_vocab, LENGTH_UNITS | ANGLE)
            self.register_buffer("mixing", self.pieces.weights(piece_vocab), persistent=False)
        self.grounding = grounding
        self.relations = relations
        self.bindings = bindings
        self.extended = extended
        self.ops = ASSEMBLY_OPS if extended else OPS
        self.roles = ASSEMBLY_ROLES if extended else ROLES
        width = 192
        self.embedding = nn.Embedding(size, width, padding_idx=0)
        self.context = nn.Conv1d(width, width, 7, padding=3)
        if extended:
            # Eleven tokens of local context, with explicit masking at pad boundaries.
            self.phrases = nn.Sequential(nn.GELU(), nn.Conv1d(width, width, 5, padding=2))
        queries = len(self.ops) + 1 + (3 if bindings else 0) + int(relations)
        self.queries = nn.Parameter(torch.randn(1, queries, width) * 0.1)
        self.encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                width, 6, 4 * width, 0.1, activation="gelu", batch_first=True, norm_first=True
            ),
            4,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        for layer in self.encoder.layers:
            for p in layer.parameters():
                if p.ndim > 1:
                    nn.init.xavier_uniform_(p)
        self.operation = nn.Linear(width, 1)
        self.copy = nn.Linear(width, len(self.roles))
        if bindings:
            self.missing = nn.Linear(width, len(MISSING))
            self.direction = nn.Linear(width, len(DIRECTIONS))
            self.basis = nn.Linear(width, len(BASES))

        if relations:
            self.owner = nn.Linear(width, len(OWNERS))
            self.issue = nn.Linear(width, len(ISSUES))
        if grounding:
            self.evidence = nn.Linear(width, 2 * len(ASSEMBLY_FIELDS))

    def forward(self, tokens, *, extras=()):
        if self.pieces is None:
            x = self.embedding(tokens)
        else:
            # Training batches index one common table. For evaluation only,
            # compose unseen words with the same frozen, training-only pieces.
            mixing = self.mixing
            if extras:
                if self.training:
                    raise ValueError("training requires the frozen word list")
                mixing = torch.cat((mixing, self.pieces.weights(extras).to(mixing)))
            with torch.autocast(device_type=tokens.device.type, enabled=False):
                table = mixing @ self.embedding.weight
            x = torch.nn.functional.embedding(tokens, table, padding_idx=0)
        x = x + self.context(x.transpose(1, 2)).transpose(1, 2)
        if self.extended:
            valid = x.masked_fill(tokens.eq(0).unsqueeze(-1), 0)
            x = x + self.phrases(valid.transpose(1, 2)).transpose(1, 2)
        q = self.queries.expand(x.size(0), -1, -1)
        mask = torch.nn.functional.pad(tokens.eq(0), (q.size(1), 0), value=False)
        out = self.encoder(torch.cat((q, x), 1), src_key_padding_mask=mask)
        end = len(self.ops) + 1
        logits = self.operation(out[:, :end]).squeeze(-1)
        result = Output(logits[:, 1:], self.copy(out[:, q.size(1) :]), logits[:, 0])
        if self.bindings:
            result = BindingOutput(
                *result,
                self.missing(out[:, end]),
                self.direction(out[:, end + 1]),
                self.basis(out[:, end + 2]),
            )
        if self.relations:
            result = RelationOutput(
                *result, self.owner(out[:, q.size(1) :]), self.issue(out[:, end + 3])
            )
        if self.grounding:
            scores = self.evidence(out[:, q.size(1) :]).unflatten(-1, (-1, 2))
            scores = scores.masked_fill(tokens.eq(0)[:, :, None, None], -1e9)
            return GroundedOutput(*result, scores)
        return result


def restore(path):
    if path.stat().st_size > 32_000_000:
        raise ValueError("unexpected checkpoint size")
    record = torch.load(path, map_location="cpu", weights_only=True)
    vocab = record.get("vocab") if isinstance(record, dict) else None
    if (
        not isinstance(vocab, list)
        or not 4 <= len(vocab) <= 8192
        or not all(isinstance(t, str) for t in vocab)
        or vocab[:3] != list(SPECIAL)
        or len(set(vocab)) != len(vocab)
    ):
        raise ValueError("unexpected training vocabulary")
    if record.get("schema") in (
        ASSEMBLY_SCHEMA,
        CLAUSE_SCHEMA,
        BINDING_SCHEMA,
        RELATION_SCHEMA,
        GROUNDING_SCHEMA,
        SUBWORD_SCHEMA,
    ):
        if record["schema"] == SUBWORD_SCHEMA:
            pieces = Pieces(vocab, LENGTH_UNITS | ANGLE)
            metrics = record.get("metrics", {})
            if (
                metrics.get("tokenizer") != "pieces"
                or metrics.get("inventory") != pieces.fingerprint
            ):
                raise ValueError("wrong subword inventory")
        return checkpoint.restore_record(
            record,
            lambda: Designer(
                len(vocab),
                extended=True,
                bindings=record["schema"]
                in (BINDING_SCHEMA, RELATION_SCHEMA, GROUNDING_SCHEMA, SUBWORD_SCHEMA),
                relations=record["schema"] in (RELATION_SCHEMA, GROUNDING_SCHEMA, SUBWORD_SCHEMA),
                grounding=record["schema"] in (GROUNDING_SCHEMA, SUBWORD_SCHEMA),
                piece_vocab=vocab if record["schema"] == SUBWORD_SCHEMA else None,
            ),
            schema=record["schema"],
            fields=ASSEMBLY_FIELDS,
            ops=ASSEMBLY_OPS,
        )
    return checkpoint.restore_record(
        record, lambda: Designer(len(vocab)), schema=SCHEMA, fields=FIELDS, ops=OPS
    )


@dataclass(frozen=True)
class Proposal:
    program: Program | None
    reason: str
    confidence: float = 0.0
    # Keep the actual decoded occurrences for local measurement review.
    # Agreement and legacy grades still compare whole graphs.
    roles: tuple[str, ...] = dataclass_field(default=(), compare=False, repr=False)


def _quantity(request, index, field):
    position = request.positions[index]
    unit = request.tokens[position + 1] if position + 1 < len(request.tokens) else ""
    num = Decimal(request.numbers[index])
    if unit in {"m", "inches", "inch", "ft", "yd", '"', "rad", "radians"}:
        raise ValueError("unsupported unit")
    if unit in LENGTH_UNITS:
        if field in {"drains", "ribs", "twist"}:
            raise ValueError("length unit in a count or angle")
        if unit.startswith(("cm", "cent")):
            num *= 10
    if unit in ANGLE and field != "twist":
        raise ValueError("angle unit in a length or count")
    return num


def copy_number(request, index, field):
    return float(_quantity(request, index, field))


def assemble(request, ops, roles, confidence=0.0, *, direction=None, basis=None):
    """Copy the predicted roles once. Never infer an omitted value from the target."""
    values = {}
    try:
        for index, role in enumerate(roles):
            if role == "ignore":
                continue
            if role in values:
                return Proposal(None, "repeat-" + role)
            value = _quantity(request, index, role)
            if role == "twist" and direction is not None:
                if direction not in DIRECTIONS:
                    raise ValueError("invalid handedness")
                negative = direction == "clockwise"
                if request.numbers[index].startswith(("+", "-")) and (value < 0) != negative:
                    return Proposal(None, "check-twist")
                value = -abs(value) if negative else abs(value)
            if role == "clearance" and basis is not None:
                if basis not in BASES:
                    raise ValueError("invalid clearance convention")
                if ops[0] == "planter" and basis == "diametral":
                    value /= 2
                elif ops[0] != "planter" and basis == "radial":
                    value *= 2
            values[role] = float(value)
        for key in required(ops):
            if key not in values:
                return Proposal(None, "missing-" + key)
        program = Program(ops, values)
    except ValueError:
        return Proposal(None, "inconsistent-parameters")
    return Proposal(program, "draft", confidence, tuple(roles))


def decode(
    request, logits, role_probs, ask, *, extended=False, binding=None, owner=None, issue=None
):
    if issue is not None:
        score, index = issue.max(-1)
        if float(score) >= 0.5:
            if ISSUES[int(index)] == "unsupported":
                return Proposal(None, "unsupported-feature")
            if ISSUES[int(index)] == "conflict":
                return Proposal(None, "conflicting-instructions")
    if binding is not None:
        missing, turn, gap = binding
        score, index = missing.max(dim=-1)
        if int(index) and float(score) >= 0.5:
            return Proposal(None, "missing-" + MISSING[int(index)])
    if ask >= 0.5:
        return Proposal(None, "clarify")
    # Bernoulli log likelihood differs by the included logits only. No value fitting.
    scores = dict(zip(ASSEMBLY_OPS if extended else OPS, logits, strict=True))
    names = ASSEMBLY_ROLES if extended else ROLES
    ops = max(
        ASSEMBLY_PROGRAMS if extended else PROGRAMS, key=lambda seq: sum(scores[o] for o in seq)
    )
    if owner is not None:
        role_probs = component_probs(ops, role_probs, owner)
    roles = []
    certainty = [1 - ask]
    if issue is not None:
        if float(issue[0]) < 0.5:
            return Proposal(None, "clarify")
        certainty.append(float(issue[0]))
    for op, value in scores.items():
        prob = torch.sigmoid(torch.tensor(value)).item()
        certainty.append(prob if op in ops else 1 - prob)
    for position in request.positions:
        prob, index = role_probs[position].max(dim=-1)
        roles.append(names[int(index)])
        certainty.append(float(prob))
    direction = basis = None
    if binding is not None:
        certainty.append(float(missing[0]))
        if "spiral" in ops:
            direction = DIRECTIONS[int(turn.argmax())]
            certainty.append(float(turn.max()))
        if "clearance" in required(ops):
            basis = BASES[int(gap.argmax())]
            certainty.append(float(gap.max()))
    return assemble(request, ops, roles, min(certainty), direction=direction, basis=basis)


@torch.inference_mode()
def predictions(model, requests, output, *, owners=True, issues=True):
    """Decode a cached forward pass, optionally disabling one new readout."""
    bindings = [None] * len(requests)
    if isinstance(output, (BindingOutput, RelationOutput, GroundedOutput)):
        bindings = zip(
            output.missing.softmax(-1),
            output.direction.softmax(-1),
            output.basis.softmax(-1),
            strict=True,
        )
    return [
        decode(
            r, ops, probs, ask, extended=model.extended, binding=auxiliary, owner=owner, issue=issue
        )
        for r, ops, probs, ask, auxiliary, owner, issue in zip(
            requests,
            output.operations.tolist(),
            output.roles.softmax(-1),
            output.ask.sigmoid().tolist(),
            bindings,
            output.owner
            if owners and isinstance(output, (RelationOutput, GroundedOutput))
            else [None] * len(requests),
            output.issue.softmax(-1)
            if issues and isinstance(output, (RelationOutput, GroundedOutput))
            else [None] * len(requests),
            strict=True,
        )
    ]


def forward_batch(model, requests, vocab, width):
    """Preserve the word-level request, including every evidence and numeric offset."""
    pieces = getattr(model, "pieces", None)
    if pieces is None:
        return model(encode(requests, vocab, width))
    if tuple(vocab) != pieces.words:
        raise ValueError("unmatched word list")
    extras = tuple(sorted({w for r in requests for w in r.tokens if w not in pieces.lookup}))
    return model(encode(requests, [*vocab, *extras], width), extras=extras)


@torch.inference_mode()
def predict(model, vocab, requests):
    output = forward_batch(model, requests, vocab, max(len(r.tokens) for r in requests))
    return predictions(model, requests, output)
