"""Answering the questions, and then distrusting the answer.

Two separate jobs live here, and keeping them separate is the point of the module.

**Answering.** A backend takes the state text and the composed questions and returns a
distribution per question. Three exist: a deterministic stub (so the service runs end to end
before the model side exists), a chat backend against any OpenAI-compatible endpoint, and the
seam where a native choice decoder will go when there is one. Which backend answered is carried
out with the answer and recorded, because they are not interchangeable and an output that does
not say which produced it invites being read as though the best one did.

**Distrusting.** A model's softmax over options is not the probability that the option is
right. The model design this follows says so in as many words, and every language model is
systematically overconfident at the top of the range. So the raw number is never shown and never
priced; it is mapped through an isotonic fit of what this twin's past stated confidences
actually turned out to be, in this domain, and the result is marked ``calibrated`` only once
there are enough settlements to have fitted anything.

This is the one place where we have an advantage over a general judgment model: we are not
trying to be calibrated for everyone on everything. We need one person, one domain, and we have
their settled record — which makes a hard research problem into a few hundred lines of
monotone regression.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any

from .text import t

#: The abstain option, read here rather than imported from the composer: this module is the
#: boundary with the model and should not depend on the one that builds questions.
ABSTAIN: str = t("abstain")

#: Below this many settled judgments in a domain, a fitted curve would be noise wearing the
#: costume of a correction. The raw number is passed through and flagged provisional instead.
MIN_CALIBRATION_SAMPLES = 30

#: A fitted curve is still a sample estimate; this keeps it from moving a probability further
#: than the evidence can carry it, which matters most in the tails where samples are thinnest.
MAX_CALIBRATION_SHIFT = 0.25


# ══════════════════════════════════════ calibration ══════════════════════════════════════


def _pava(values: list[float], weights: list[float]) -> list[tuple[float, float]]:
    """Pool adjacent violators: the least-squares non-decreasing fit to ``values``."""
    blocks: list[list[float]] = [[v, w] for v, w in zip(values, weights, strict=True)]
    i = 0
    while i < len(blocks) - 1:
        if blocks[i][0] <= blocks[i + 1][0] + 1e-12:
            i += 1
            continue
        v0, w0 = blocks[i]
        v1, w1 = blocks[i + 1]
        blocks[i : i + 2] = [[(v0 * w0 + v1 * w1) / (w0 + w1), w0 + w1]]
        i = max(i - 1, 0)
    return [(b[0], b[1]) for b in blocks]


def fit_isotonic(pairs: list[tuple[float, bool]]) -> list[dict[str, float]]:
    """A step curve mapping stated confidence to observed frequency.

    ``pairs`` are (what it said, what happened) for settled judgments in one domain. The fit is
    monotone by construction: saying 0.9 must never map below what saying 0.8 maps to, or the
    twin's own scale stops meaning anything to the person reading it.
    """
    if not pairs:
        return []
    ordered = sorted(pairs, key=lambda p: p[0])
    xs = [p[0] for p in ordered]
    ys = [1.0 if p[1] else 0.0 for p in ordered]
    blocks = _pava(ys, [1.0] * len(ys))

    curve: list[dict[str, float]] = []
    index = 0
    for value, weight in blocks:
        count = int(round(weight))
        lo = xs[index]
        hi = xs[min(index + count - 1, len(xs) - 1)]
        curve.append({"lo": lo, "hi": hi, "y": value, "n": float(count)})
        index += count
    return curve


def apply_calibration(curve: list[dict[str, float]], raw: float) -> float:
    """Map a raw confidence through the curve, clamped so a thin fit cannot run away with it."""
    if not curve:
        return raw
    mapped = curve[0]["y"]
    for block in curve:
        if raw >= block["lo"]:
            mapped = block["y"]
        else:
            break
    low, high = raw - MAX_CALIBRATION_SHIFT, raw + MAX_CALIBRATION_SHIFT
    return max(0.0, min(1.0, max(low, min(high, mapped))))


def expected_calibration_error(pairs: list[tuple[float, bool]], bins: int = 10) -> float | None:
    """ECE over equal-width bins. ``None`` when there is nothing to measure."""
    if not pairs:
        return None
    buckets: list[list[tuple[float, bool]]] = [[] for _ in range(bins)]
    for conf, ok in pairs:
        buckets[min(int(conf * bins), bins - 1)].append((conf, ok))
    total = len(pairs)
    error = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        mean_conf = sum(c for c, _ in bucket) / len(bucket)
        accuracy = sum(1 for _, ok in bucket if ok) / len(bucket)
        error += abs(accuracy - mean_conf) * len(bucket) / total
    return error


# ═══════════════════════════════════════ backends ════════════════════════════════════════


class JudgeResult(dict[str, Any]):
    """``{"results": {...}, "backend": str, "model": str, "tokens_in": int, ...}``"""


#: Surface cues the stub leans on. Not features, not a model, not judgment — two regexes over
#: the state text, so that an obviously sunk-cost situation produces an obviously skewed answer
#: and the product's main path can actually be walked before a model exists.
# The two surface cues the stub reads. Patterns, not prose, but still language-specific —
# a span of days is only written that way in one locale — so they come from the bundle.
_DAYS = re.compile(t("stub.days_pattern"))
_EDITS = re.compile(t("stub.edits_pattern"))


class StubBackend:
    """Deterministic answers derived from the text itself.

    Not a mock in the testing sense — it is what the service answers with when no model is
    reachable, and it is labelled as such all the way out to the API response, in ``/health``
    and on every judgment. It exists so the product's shape can be reviewed, and the API
    contract frozen, while the model side is still a design document.

    It leans on two surface cues so that a clear-cut situation comes out clear-cut. That is a
    demo affordance and nothing more: a stub that could never reach the speaking path would
    fail at its only job, but reading a span of days out of a sentence is not judgement and no
    number it returns means anything. Everything it produces is marked ``provisional``
    downstream and is never the basis of a settled claim.
    """

    name = "stub"
    model = "stub"

    def reachable(self) -> bool | None:
        """None: there is nothing to reach, so neither "up" nor "down" is the truth."""
        return None

    def complete(self, system: str, user: str) -> tuple[str, int, int] | None:
        """No. There is no cue-reading that produces someone's ontology from a sentence.

        None rather than a plausible-looking object, so the caller falls back to the rule-based
        path and labels it honestly. A stub that invented four roles here would be indis-
        tinguishable from a working model until someone read the roles and found them generic.
        """
        return None

    def converse(
        self, messages: list[dict[str, str]], *, temperature: float = 0.7
    ) -> tuple[str, int, int] | None:
        """No model, so no voice: the caller falls back to the fixed wording and says so."""
        return None

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> tuple[str, int, int] | None:
        """Whatever ``complete`` says -- which is how a test that replaces ``complete`` still
        reaches the callers that ask for structured output."""
        return self.complete(system, user)

    def judge(self, state_text: str, questions: list[dict[str, Any]]) -> JudgeResult:
        skew = self._skew(state_text)
        results: dict[str, Any] = {}
        for question in questions:
            options = question.get("options") or self._proposed(state_text, question)
            seed = hashlib.sha256(
                (state_text + "|" + question["id"]).encode("utf-8")
            ).digest()
            weights = [1.0 + seed[i % len(seed)] for i in range(len(options))]
            for index in range(len(options)):
                weights[index] *= 1.0 + skew * self._lean(
                    question["id"], index, len(options)
                )
            total = float(sum(weights))
            probs = {opt: round(w / total, 4) for opt, w in zip(options, weights, strict=True)}
            results[question["id"]] = {
                "type": question["type"],
                "options": options,
                "probabilities": probs,
                "selected": max(probs, key=lambda k: probs[k]),
            }
        return JudgeResult(
            results=results, backend=self.name, model=self.model,
            tokens_in=len(state_text) // 3, tokens_out=0,
        )

    @staticmethod
    def _skew(state_text: str) -> float:
        """0 when nothing stands out, up to ~6 when everything does."""
        days = _DAYS.search(state_text)
        edits = _EDITS.search(state_text)
        strength = 0.0
        if days and int(days.group(1)) >= 14:
            strength += min(int(days.group(1)) / 14.0, 3.0)
        if edits and int(edits.group(1)) >= 5:
            strength += min(int(edits.group(1)) / 5.0, 3.0)
        return strength

    @staticmethod
    def _lean(question_id: str, index: int, count: int) -> float:
        """Which option a strong cue should push towards, by position rather than by wording.

        Positional because the options are no longer ours to recognise. A twin's core question
        is extracted from what its owner wrote, so its two sides may be any pair of words at
        all — a table keyed on them would match none and the stub would answer uniformly,
        which is the one thing a demo backend must not do silently.

        Every closed question the composer builds puts the uncomfortable side last before the
        abstain option, so that position is where a strong cue points.
        """
        if question_id.startswith("rule_"):
            return 1.0 if index == 0 else 0.0           # yes, this rule has triggered
        last_real = count - 2                            # the option before abstain
        if question_id.startswith(("useful", "why")):
            return 1.0 if index == last_real else 0.0
        if question_id.startswith("worth"):              # top two of an ordered scale
            return {last_real: 1.0, last_real - 1: 0.8}.get(index, 0.0)
        if question_id.startswith("horizon"):
            return 1.0 if index == last_real - 1 else 0.0
        return 0.0

    @staticmethod
    def _proposed(state_text: str, question: dict[str, Any]) -> list[str]:
        """Placeholders for an open question: shaped like answers, worth nothing as answers."""
        return [*t("stub.proposed"), ABSTAIN]


class EmptyCompletion(RuntimeError):
    """The endpoint answered, but with no text — usually a truncated chain of thought."""


class ChatBackend:
    """Any OpenAI-compatible chat endpoint — vLLM, or a hosted model.

    The model is asked for a distribution and the reply is parsed, renormalised and clamped.
    This is the baseline the model design itself lists ("LLM Prompt" / "LLM + Logprob Choice"):
    useful, honest about what it is, and specifically *not* a calibrated judgment — which is
    why everything it returns goes through the isotonic step before anyone sees it.
    """

    name = "chat"

    def __init__(self, base_url: str, api_key: str | None, model: str, timeout: float = 45.0):
        self._base = base_url.rstrip("/")
        self._key = api_key or "EMPTY"
        self.model = model
        self._timeout = timeout

    def _call(
        self, messages: list[dict[str, str]], *, temperature: float = 0.0, max_tokens: int = 4096,
        extra: dict[str, Any] | None = None,
    ) -> tuple[str, int, int]:
        import httpx

        is_deepseek = "deepseek" in self._base.lower() or "deepseek" in self.model.lower()
        thinking_off: dict[str, Any] = (
            {"thinking": {"type": "disabled"}}
            if is_deepseek
            else {"chat_template_kwargs": {"enable_thinking": False}}
        )
        response = httpx.post(
            f"{self._base}/chat/completions",
            headers={"Authorization": f"Bearer {self._key}"},
            json={
                **(extra or {}),
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                # Reasoning models spend the output budget on a chain of thought that is
                # billed against max_tokens and then stripped, leaving content empty. The
                # judgment is the only part we keep, so the thinking is pure cost here.
                **thinking_off,
            },
            timeout=self._timeout,
        )
        response.raise_for_status()
        body = response.json()
        usage = body.get("usage") or {}
        content = (body["choices"][0]["message"].get("content") or "").strip()
        if not content:
            # An empty completion is not a judgment of "don't know" — it is the model
            # failing to answer, and it must not reach the parser as if it were text.
            reason = body["choices"][0].get("finish_reason") or "unknown"
            raise EmptyCompletion(f"{self.model} returned no content (finish_reason={reason})")
        return (
            content,
            int(usage.get("prompt_tokens", 0)),
            int(usage.get("completion_tokens", 0)),
        )

    def reachable(self) -> bool | None:
        """Whether the endpoint is actually there, right now.

        Having an endpoint configured and having one that answers are different facts, and for
        most of a day they looked the same from outside: a firewall silently dropped every
        packet from the container to the model, and the service still reported the chat backend
        because that is only a statement about environment variables. What it cost was two
        silent fallbacks (generic roles, no quiet hours) that read as the model's work.

        Lists models rather than running one: no inference, no tokens, and a short timeout, so
        this can sit behind a container healthcheck without becoming a load of its own.
        """
        import httpx

        try:
            response = httpx.get(
                f"{self._base}/models",
                headers={"Authorization": f"Bearer {self._key}"},
                timeout=5.0,
            )
            return response.status_code < 400
        except Exception:
            return False

    def complete(self, system: str, user: str) -> tuple[str, int, int] | None:
        """One free-form call, for the work that is reading rather than judging.

        Separate from ``judge`` because it is a different job with different failure handling:
        a judgment that cannot be made must not happen at all, while a piece of understanding
        that cannot be extracted falls back to a cruder one. Returns None on any failure so the
        caller never has to tell a timeout from a refusal.
        """
        try:
            return self._call(
                [{"role": "system", "content": system}, {"role": "user", "content": user}]
            )
        except Exception:        # network, HTTP status, malformed body — all the same here
            return None

    #: Whether the endpoint takes a JSON schema. None until tried, False once it refused one,
    #: so a server without structured output is asked exactly once and then left alone.
    structured: bool | None = None

    def complete_json(
        self, system: str, user: str, schema: dict[str, Any]
    ) -> tuple[str, int, int] | None:
        """``complete``, with the reply held to a JSON schema by the server when it can.

        vLLM (and any server with OpenAI-style structured output) then cannot return anything
        but an object of that shape: no prose around it, no missing brace, no invented field.
        That is the cheapest reliability a 9B model can be given. A server that refuses the
        option (a 4xx) is remembered and asked plainly from then on; the caller parses either.
        """
        import httpx

        if self.structured is not False:
            try:
                out = self._call(
                    [{"role": "system", "content": system}, {"role": "user", "content": user}],
                    extra={"response_format": {"type": "json_schema", "json_schema": {
                        "name": "reply", "schema": schema, "strict": True}}},
                )
                self.structured = True
                return out
            except httpx.HTTPStatusError as exc:
                if not 400 <= exc.response.status_code < 500:
                    return None
                self.structured = False
            except Exception:
                return None
        return self.complete(system, user)

    def converse(
        self, messages: list[dict[str, str]], *, temperature: float = 0.7
    ) -> tuple[str, int, int] | None:
        """A turn of conversation: the whole exchange so far in, the next line out.

        Not ``complete``, because talking is the one job here that must not be deterministic:
        at temperature zero the same sentence gets the same reply every time, which is the
        exact thing that makes it read as a machine. Short budget, because what comes back is
        a chat message and not an essay. None on any failure, so the caller can fall back to
        the fixed wording rather than leave someone who spoke to it without an answer.
        """
        try:
            return self._call(messages, temperature=temperature, max_tokens=2048)
        except Exception:
            return None

    def judge(self, state_text: str, questions: list[dict[str, Any]]) -> JudgeResult:
        tokens_in = tokens_out = 0

        # Pass one, only if some question has no option set: let the model propose candidates.
        # This is the generate half of the hybrid mode; the choice half follows below, over the
        # model's own proposals, so its stated reason and its answer come from one context.
        open_questions = [q for q in questions if not q.get("options")]
        proposals: dict[str, list[str]] = {}
        for question in open_questions:
            text, t_in, t_out = self._call(
                [
                    {"role": "system", "content": t("prompts.propose.system")},
                    {
                        "role": "user",
                        "content": t(
                            "prompts.propose.user",
                            state=state_text,
                            question=question["text"],
                            propose=question.get(
                                "propose", t("prompts.propose.fallback_instruction")
                            ),
                        ),
                    },
                ]
            )
            tokens_in += t_in
            tokens_out += t_out
            proposals[question["id"]] = [*claims_only(_parse_list(text))[:5], ABSTAIN]

        payload = [
            {
                "id": q["id"],
                "question": q["text"],
                "options": q.get("options") or proposals.get(q["id"], [ABSTAIN]),
            }
            for q in questions
        ]
        text, t_in, t_out = self._call(
            [
                {
                    "role": "system",
                    "content": t("prompts.judge.system"),
                },
                {
                    "role": "user",
                    "content": t(
                        "prompts.judge.user",
                        state=state_text,
                        questions=json.dumps(payload, ensure_ascii=False, indent=2),
                    ),
                },
            ]
        )
        tokens_in += t_in
        tokens_out += t_out

        raw = _parse_object(text)
        results: dict[str, Any] = {}
        for question in questions:
            options = question.get("options") or proposals.get(question["id"], [ABSTAIN])
            probs = _normalise(raw.get(question["id"]) or {}, options)
            results[question["id"]] = {
                "type": question["type"],
                "options": options,
                "probabilities": probs,
                "selected": max(probs, key=lambda k: probs[k]),
            }
        return JudgeResult(
            results=results, backend=self.name, model=self.model,
            tokens_in=tokens_in, tokens_out=tokens_out,
        )


def _parse_list(text: str) -> list[str]:
    """The candidates out of a reply that was asked for one JSON array.

    Spans first -- first ``[`` to last ``]`` -- and then each bracketed group in turn. The
    second pass is not defensiveness for its own sake: asked for four claims, this model
    regularly answers with four separate one-element arrays on four lines, and the span parse
    sees one malformed document and returns nothing. A turn that proposed nothing abstains,
    and the twin then has nothing falsifiable to say about something it had four opinions
    about -- a formatting slip reaching the person as silence.
    """
    def items(blob: str) -> list[str]:
        try:
            parsed = json.loads(blob)
        except json.JSONDecodeError:
            return []
        if not isinstance(parsed, list):
            return []
        return [str(item) for item in parsed if isinstance(item, (str, int, float))]

    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    whole = items(text[start : end + 1])
    if whole:
        return whole
    out: list[str] = []
    for group in re.findall(r"\[[^\[\]]*\]", text):
        out.extend(items(group))
    # Order is preserved and duplicates dropped: the choose pass scores an option list, and
    # the same sentence twice would split the probability it should have carried once.
    return list(dict.fromkeys(out))


def claims_only(candidates: list[str]) -> list[str]:
    """Drop the proposals that are advice rather than claims.

    The prompt asks for claims and forbids advice, and the model agrees and then writes
    "don't build your own settlement layer" anyway. It matters more than it reads: advice
    cannot be settled. Nothing that happens in a month makes "you should rest" true or false,
    so a twin that says it has staked nothing, can never be scored on it, and has quietly
    become a chatbot that keeps a ledger of sentences it was never graded on.

    A prompt cannot enforce this; a filter can. The markers are in the locale because they
    are language, and because the judgement of what reads as an instruction is not ours to
    make for a language we have not localised into yet.

    Returns nothing when every proposal was advice, and does not fall back to the unfiltered
    list. Falling back was the first attempt and it defeated the filter exactly when it was
    needed: a model that writes one instruction usually writes four, so the turns that most
    needed filtering were the turns that got none. ABSTAIN is appended to every ballot after
    this, so an empty return is not a mute twin -- it is a twin with nothing it can stand
    behind, which this design already counts, keeps quiet about, and scores it for later.
    """
    markers = tuple(t("judge.not_a_claim"))
    # The form of address is stripped first: the claims are written to the person now, so
    # "you should rest" is the same instruction as "should rest" and has to be caught the
    # same way. Matched as a prefix and never as a substring, because in Chinese the common
    # markers are single characters that occur inside ordinary words, and a filter that
    # silently drops good claims costs more than the bad ones it catches.
    openers = tuple(t("judge.address"))
    def body(c: str) -> str:
        c = c.lstrip()
        for opener in openers:
            if c.startswith(opener):
                return c[len(opener):].lstrip()
        return c

    return [c for c in candidates if not body(c).startswith(markers)]


def _parse_object(text: str) -> dict[str, Any]:
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        return {}
    try:
        parsed = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalise(raw: dict[str, Any], options: list[str]) -> dict[str, float]:
    """Keep only the offered options, renormalise, fall back to uniform.

    A model that answers with an option nobody offered has not answered the question asked, and
    silently keeping its invention would put an un-asked-for claim into a sealed record.
    """
    values: dict[str, float] = {}
    for option in options:
        try:
            values[option] = max(0.0, float(raw.get(option, 0.0)))
        except (TypeError, ValueError):
            values[option] = 0.0
    total = sum(values.values())
    if total <= 0:
        return {option: round(1.0 / len(options), 4) for option in options}
    return {option: round(value / total, 4) for option, value in values.items()}


def build_backend() -> StubBackend | ChatBackend:
    """The chat backend when an endpoint is configured, else the stub.

    Reads the same variables as the platform's model gateway, so pointing this service at the
    model side is the same act as pointing any other service at it.
    """
    base = os.getenv("LOKA_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    if not base:
        return StubBackend()
    model = (
        os.getenv("LOKA_LLM_MODEL_JUDGE")
        or os.getenv("LOKA_LLM_MODEL")
        or os.getenv("OPENAI_MODEL")
        or "Qwen3-4B"
    )
    key = os.getenv("LOKA_LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    return ChatBackend(base, key, model)
