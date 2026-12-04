"""Turns a spoken product name into a catalog ID: an existing product or a new one.

"코카콜라 뚱캔" must find `coke_bc` ("코카콜라 큰 캔"), not create a second entry.
Exact names and remembered aliases are matched locally; anything else goes to an LLM
that sees the whole catalog. Its answer is checked here, never trusted as is.
"""

from dataclasses import dataclass
import json
import re

from .catalog import FAMILIES

ID_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]*")
LLM_MODEL = "gpt-4o"

SYSTEM = """You map a Korean store manager's spoken product name to a product catalog.
Answer with one JSON object and nothing else:
{"match": "<catalog id or null>", "id": "<id>", "name": "<Korean display name>",
 "family": "can|box|cup|bag"}
Rules:
- "match": the catalog id only if the spoken name means the same product (same brand
  and same size/variant; nicknames such as 뚱캔 = big can count). Otherwise null.
- "id" for a new product: short lowercase ASCII made of the romanised or English brand
  and an abbreviation of the variant, joined with _ (e.g. 코카콜라 큰 캔 -> coke_bc,
  신라면 작은컵 -> shin_ramen_sc). Only a-z, 0-9 and _. For a match repeat the match id.
- "name": tidy Korean display name (for a match, the catalog name).
- "family": can (cylinder), box (rectangular), cup (wider at the top, like cup noodles),
  bag (soft snack bag). Use the shape seen by the camera as a hint."""


def normalize(text):
    return re.sub(r"[\s\W_]+", "", str(text)).lower()


@dataclass(frozen=True)
class Resolution:
    id: str
    name: str
    family: str
    existing: bool
    spoken: str

    @property
    def new_alias(self):
        """The spoken name to remember for an existing product, if it was different."""
        return self.spoken if self.existing and normalize(self.spoken) != normalize(self.name) else None


def local_match(spoken, catalog):
    key = normalize(spoken)
    for product in catalog.values():
        if key in {normalize(product.name), *(normalize(a) for a in product.aliases)}:
            return product
    return None


class OpenAIChat:
    def __init__(self, api_key, model=LLM_MODEL):
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key, timeout=30, max_retries=1)
        self.model = model

    def __call__(self, system, user):
        answer = self.client.chat.completions.create(
            model=self.model,
            temperature=0,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
        )
        return json.loads(answer.choices[0].message.content)


def shape_family(shape):
    return "can" if shape == "round" else "box"


def free_id(wanted, catalog):
    if wanted not in catalog:
        return wanted
    n = 2
    while f"{wanted}_{n}" in catalog:
        n += 1
    return f"{wanted}_{n}"


def resolve(spoken, catalog, llm, shape=None):
    """`llm(system, user) -> dict`. `shape`: "round"/"rect" seen from above, or None."""
    spoken = spoken.strip()
    if not spoken:
        raise ValueError("No product name was heard")
    product = local_match(spoken, catalog)
    if product is not None:
        return Resolution(product.id, product.name, product.family, True, spoken)
    listing = [
        {"id": p.id, "name": p.name, "aliases": list(p.aliases), "family": p.family}
        for p in catalog.values()
    ]
    user = json.dumps(
        {"spoken": spoken, "camera_shape_from_above": shape, "catalog": listing},
        ensure_ascii=False,
    )
    answer = llm(SYSTEM, user)
    if not isinstance(answer, dict):
        raise ValueError("The language model did not answer with an object")
    match = answer.get("match")
    if isinstance(match, str) and match in catalog:
        p = catalog[match]
        return Resolution(p.id, p.name, p.family, True, spoken)
    family = answer.get("family")
    if family not in FAMILIES:
        family = shape_family(shape)
    wanted = str(answer.get("id") or "").strip().lower()
    if not ID_PATTERN.fullmatch(wanted) or len(wanted) > 40:
        wanted = "product"
    name = str(answer.get("name") or "").strip() or spoken
    return Resolution(free_id(wanted, catalog), name, family, False, spoken)


# ------------------------------------------------------------------ short answers
TRIGGER = re.compile(r"스캔\s*(해|시작|좀|부탁|하자|할래|ㄱ)|scan", re.IGNORECASE)
YES = re.compile(r"^(네|예|응|맞아|맞습니다|맞아요|맞음|그래|그래요|좋아|좋아요|오케이|ok|yes|시작|진행)", re.IGNORECASE)
NO = re.compile(r"(아니|아뇨|아냐|틀려|틀렸|no\b|취소|하지\s*마|그만)", re.IGNORECASE)
DONE = re.compile(r"(완료|다\s*했|됐어|됐습니다|됐어요|끝났|놓았|놨어|뒀어|올려\s*놨|준비\s*됐)")
# "물건 올렸어", "뒤집어서 올렸어", "올려 놨어", "놓았어", "완료"
PLACED = re.compile(r"(올렸|올려\s*(놨|놓았|뒀|두었)|놓았|놨어|놔뒀|뒀어|두었|완료)")
STOP = re.compile(r"(멈춰|멈추|정지|스톱|stop|그만)", re.IGNORECASE)


def answer_kind(text):
    """'yes', 'no' or None for a confirmation answer."""
    t = text.strip()
    if not t:
        return None
    if NO.search(t):
        return "no"
    if YES.search(t):
        return "yes"
    return None
