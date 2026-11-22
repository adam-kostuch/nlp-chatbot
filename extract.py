import argparse
import json
import os
import re
import time

import pandas as pd
import requests
import spacy

nlp = spacy.load("pl_core_news_sm")
stanza_nlp = None

# ---------------- NER regułowy ----------------

MONTHS = {"stycznia": 1, "lutego": 2, "marca": 3, "kwietnia": 4, "maja": 5, "czerwca": 6, "lipca": 7,
          "sierpnia": 8, "września": 9, "października": 10, "listopada": 11, "grudnia": 12,
          "styczniu": 1, "lutym": 2, "marcu": 3, "kwietniu": 4, "maju": 5, "czerwcu": 6, "lipcu": 7,
          "sierpniu": 8, "wrześniu": 9, "październiku": 10, "listopadzie": 11, "grudniu": 12}
MONTH = "(?:" + "|".join(MONTHS) + ")"
NUMBER = r"\d+(?:[ \xa0]\d{3})*(?:,\d+)?"
MULTIPLIERS = {"tys": 1e3, "mln": 1e6, "milion": 1e6, "mld": 1e9, "miliard": 1e9, "bln": 1e12, "bilion": 1e12}
CURRENCIES = {"zł": "PLN", "pln": "PLN", "euro": "EUR", "eur": "EUR", "dolar": "USD", "usd": "USD",
              "funt": "GBP", "gbp": "GBP", "frank": "CHF"}

PATTERNS = [
    ("DATE", r"\b\d{1,2} " + MONTH + r" \d{4}(?: roku| r\.)?"),
    ("DATE", r"\b\d{1,2}\.\d{2}\.\d{4}(?: roku| r\.)?"),
    ("DATE", r"\b\d{4}-\d{2}-\d{2}\b"),
    ("DATE", r"\b" + MONTH + r" \d{4}(?: roku| r\.)?"),
    ("DATE", r"\b\d{4} (?:roku|r\.)"),
    ("DATE", r"\b\d{1,2} " + MONTH + r"\b"),
    ("MONEY", r"\b" + NUMBER + r"(?: (?:tys\.|tysięcy|mln|milion\w*|mld|miliard\w*|bln|bilion\w*))?"
              r" (?:zł|złotych|złote|złoty|PLN|euro|EUR|dolarów|dolary|dolara|USD|funtów|GBP|franków)(?!\w)"),
    ("PERCENT", r"\b" + NUMBER + r"(?: ?%| proc\.| procent\w*)"),
    ("ORG", r"\b(?:Uniwersytet|Politechni|Ministerstw|Urz[ąę]d|Fundacj|Instytut|Akademi|Grup[aęyi]\b)\w*(?: [A-ZĄĆĘŁŃÓŚŹŻ]\w*)+"),
]
# po tych słowach zwykle stoi nazwa firmy pisana wielką literą
ORG_KEYWORDS = r"(?i:firma|firmy|firmie|firmę|spółka|spółki|spółce|spółkę|koncern\w*|startup\w*|fundusz\w*|studio|restauracja|kawiarni\w*)"
CAPITALIZED = r"[A-ZĄĆĘŁŃÓŚŹŻ][\w\-]*(?: [A-ZĄĆĘŁŃÓŚŹŻ][\w\-]*)*"

FIRST_NAMES = ["Adam", "Agnieszka", "Aleksandra", "Andrzej", "Anna", "Barbara", "Beata", "Dariusz", "Daniel", "Dawid",
               "Ewa", "Grzegorz", "Iga", "Jakub", "Jan", "Janusz", "Joanna", "Józef", "Kamil", "Karol", "Katarzyna",
               "Krzysztof", "Łukasz", "Maciej", "Magdalena", "Małgorzata", "Marcin", "Marek", "Maria", "Marta",
               "Mateusz", "Michał", "Mikołaj", "Monika", "Natalia", "Paweł", "Piotr", "Rafał", "Robert", "Ryszard",
               "Szymon", "Tadeusz", "Tomasz", "Wojciech", "Zbigniew", "Zofia"]
LOC_NAMES = ["Polska", "Niemcy", "Francja", "Czechy", "Ukraina", "Włochy", "Hiszpania", "Szwecja", "Rosja", "Europa",
             "Warszawa", "Kraków", "Gdańsk", "Wrocław", "Poznań", "Łódź", "Łodzi", "Szczecin", "Lublin", "Katowice", "Gdynia",
             "Bydgoszcz", "Białystok", "Toruń", "Rzeszów", "Opole", "Kielce", "Olsztyn", "Elbląg", "Wałbrzych",
             "Częstochowa", "Radom", "Sopot", "Londyn", "Paryż", "Berlin", "Bruksela", "Budapeszt", "Wiedeń", "Praga",
             "Rzym", "Madryt", "Lizbona", "Kijów", "Wisła", "Odra", "Bałtyk", "Tatry"]
ORG_NAMES = ["Orlen", "PKO BP", "PKO Bank Polski", "Bank Pekao", "Pekao", "PZU", "KGHM", "Allegro", "InPost", "Comarch",
             "LPP", "CD Projekt", "Asseco", "Budimex", "Polpharma", "Orange Polska", "Grupa Azoty", "Dino Polska",
             "Żabka", "Grupa Żywiec", "NBP", "Narodowy Bank Polski", "GUS", "Główny Urząd Statystyczny",
             "Komisja Europejska", "Unia Europejska", "Eurostat", "Bank Millennium", "ING Bank Śląski", "mBank",
             "Santander", "Microsoft", "Google", "Amazon", "Apple", "Netflix", "Tesla", "Toyota", "Volkswagen",
             "Samsung", "Ikea", "Mercedes-Benz", "Jaguar", "Omega", "Legia Warszawa", "Lech Poznań", "Wisła Kraków",
             "Cracovia", "FC Barcelona", "Real Madryt"]


def word_pattern(word):
    # odmiana przez przypadki: obcinamy końcówkę i pozwalamy na dowolną nową (Kraków -> Krakowie)
    if len(word) <= 3 or word.isupper():
        return re.escape(word)
    stem = word[:-1] if len(word) <= 5 else word[:-2]
    return re.escape(stem) + r"\w{0,5}"


def name_pattern(name):
    return r"\b" + " ".join(word_pattern(w) for w in name.split()) + r"\b"


DICT_PATTERNS = [("ORG", name_pattern(n)) for n in ORG_NAMES] + [("LOC", name_pattern(n)) for n in LOC_NAMES]
PER_PATTERN = r"\b(?:" + "|".join(word_pattern(n) for n in FIRST_NAMES) + r") [A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+(?:-[A-ZĄĆĘŁŃÓŚŹŻ][a-ząćęłńóśźż]+)?"


def remove_overlaps(entities):
    entities = sorted(entities, key=lambda e: (e["start"], -(e["end"] - e["start"])))
    result = []
    for e in entities:
        if not result or e["start"] >= result[-1]["end"]:
            result.append(e)
    return result


def ner_rules(text):
    found = []
    for ent_type, pattern in PATTERNS + DICT_PATTERNS + [("PER", PER_PATTERN)]:
        for m in re.finditer(pattern, text):
            found.append({"text": m.group(), "type": ent_type, "start": m.start(), "end": m.end()})
    for m in re.finditer(r"\b" + ORG_KEYWORDS + " (" + CAPITALIZED + ")", text):
        found.append({"text": m.group(1), "type": "ORG", "start": m.start(1), "end": m.end(1)})
    return remove_overlaps(found)


# ---------------- NER spaCy i Stanza ----------------

LABELS = {"persName": "PER", "orgName": "ORG", "placeName": "LOC", "geogName": "LOC", "date": "DATE"}


def ner_spacy(text):
    return [{"text": e.text, "type": LABELS[e.label_], "start": e.start_char, "end": e.end_char}
            for e in nlp(text).ents if e.label_ in LABELS]


def ner_stanza(text):
    global stanza_nlp
    if stanza_nlp is None:
        import stanza
        stanza_nlp = stanza.Pipeline("pl", processors="tokenize,ner", verbose=False, download_method=None)
    return [{"text": e.text, "type": LABELS[e.type], "start": e.start_char, "end": e.end_char}
            for e in stanza_nlp(text).ents if e.type in LABELS]


NER_METHODS = {"rules": ner_rules, "spacy": ner_spacy, "stanza": ner_stanza}

# ---------------- normalizacja ----------------


def normalize_date(text):
    m = re.search(r"(\d{1,2}) " + MONTH + r" (\d{4})", text)
    if m:
        month = MONTHS[text[m.start():m.end()].split()[1]]
        return f"{m.group(2)}-{month:02d}-{int(m.group(1)):02d}"
    m = re.search(r"(\d{1,2})\.(\d{2})\.(\d{4})", text)
    if m:
        return f"{m.group(3)}-{m.group(2)}-{int(m.group(1)):02d}"
    m = re.search(r"\d{4}-\d{2}-\d{2}", text)
    if m:
        return m.group()
    m = re.search(MONTH + r" (\d{4})", text)
    if m:
        return f"{m.group(1)}-{MONTHS[m.group().split()[0]]:02d}"
    m = re.search(r"\b(\d{4}) (?:roku|r\.)", text)
    if m:
        return m.group(1)
    return None  # np. "1 czerwca" - nie wiadomo, który rok


def normalize_money(text):
    m = re.search(NUMBER, text)
    if not m:
        return None
    amount = float(m.group().replace(" ", "").replace("\xa0", "").replace(",", "."))
    rest = text[m.end():].lower()
    for word, multiplier in MULTIPLIERS.items():
        if word in rest:
            amount *= multiplier
            break
    currency = None
    for word, code in CURRENCIES.items():
        if word in rest:
            currency = code
            break
    amount = round(amount, 2)
    if amount == int(amount):
        amount = int(amount)
    return {"amount": amount, "currency": currency}


def normalize_percent(text):
    m = re.search(NUMBER, text)
    return float(m.group().replace(" ", "").replace(",", ".")) if m else None


def normalize(entity):
    if entity["type"] == "DATE":
        return normalize_date(entity["text"])
    if entity["type"] == "MONEY":
        return normalize_money(entity["text"])
    if entity["type"] == "PERCENT":
        return normalize_percent(entity["text"])
    return None


def base_form(doc, entity):
    span = doc.char_span(entity["start"], entity["end"], alignment_mode="expand")
    if span is None:
        return entity["text"]
    feminine = any(t.pos_ in ("NOUN", "PROPN") and "Fem" in t.morph.get("Gender") for t in span)
    result = ""
    for t in span:
        lemma = t.lemma_
        if t.pos_ == "ADJ" and feminine and lemma[-1] in "iy":
            lemma = lemma[:-1] + "a"  # Komisji Europejskiej -> Komisja Europejska
        if t.text[0].isupper():
            lemma = lemma[0].upper() + lemma[1:]
        result += lemma + t.whitespace_
    return result.strip()

# ---------------- Wikidata: kandydaci, NED, NEL ----------------

API_URL = "https://www.wikidata.org/w/api.php"
HEADERS = {"User-Agent": "nlp-chatbot-ie/1.0 (https://github.com/adam-kostuch/nlp-chatbot)"}
CACHE_PATH = "data/wikidata_cache.json"
cache = json.load(open(CACHE_PATH)) if os.path.exists(CACHE_PATH) else {}


def save_cache():
    with open(CACHE_PATH, "w") as f:
        json.dump(cache, f, ensure_ascii=False)


def wikidata_request(params):
    params = dict(params, format="json", maxlag=5)
    for attempt in range(5):
        try:
            response = requests.get(API_URL, params=params, headers=HEADERS, timeout=20)
        except requests.RequestException as error:
            print("Błąd połączenia z Wikidata:", error)
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 429 or response.status_code >= 500:
            wait = response.headers.get("Retry-After", "")
            time.sleep(int(wait) if wait.isdigit() else 2 ** attempt)
            continue
        if response.status_code != 200:
            print("Wikidata zwróciła błąd HTTP", response.status_code)
            return None
        try:
            data = response.json()
        except ValueError:
            return None
        if "error" in data:
            if data["error"].get("code") == "maxlag":
                time.sleep(5)
                continue
            print("Błąd API Wikidata:", data["error"].get("info"))
            return None
        return data
    return None


def search_wikidata(name, limit=10):
    key = "search:" + name.lower()
    if key not in cache:
        data = wikidata_request({"action": "wbsearchentities", "search": name, "language": "pl",
                                 "uselang": "pl", "type": "item", "limit": limit})
        if data is None:
            return []
        cache[key] = [c["id"] for c in data.get("search", [])]
    return cache[key]


def get_entities(qids):
    missing = [q for q in qids if "entity:" + q not in cache]
    for i in range(0, len(missing), 50):
        data = wikidata_request({"action": "wbgetentities", "ids": "|".join(missing[i:i + 50]),
                                 "props": "labels|descriptions|aliases|claims|sitelinks", "languages": "pl|en"})
        if data is None:
            continue
        for qid, item in data.get("entities", {}).items():
            labels = item.get("labels", {})
            descriptions = item.get("descriptions", {})
            names = [v["value"] for v in labels.values()]
            for alias_list in item.get("aliases", {}).values():
                names += [a["value"] for a in alias_list]
            types = []
            for claim in item.get("claims", {}).get("P31", []):
                value = claim["mainsnak"].get("datavalue", {}).get("value", {})
                if isinstance(value, dict) and "id" in value:
                    types.append(value["id"])
            cache["entity:" + qid] = {
                "label": labels.get("pl", labels.get("en", {})).get("value", qid),
                "description": descriptions.get("pl", descriptions.get("en", {})).get("value", ""),
                "names": names, "types": types, "sitelinks": len(item.get("sitelinks", {}))}
    return {q: cache["entity:" + q] for q in qids if "entity:" + q in cache}


def get_candidates(entity):
    qids = []
    for query in [entity["base"], entity["text"]]:
        qids += [q for q in search_wikidata(query) if q not in qids]
    if not qids and len(entity["base"]) > 4:
        qids = search_wikidata(entity["base"][:-2])  # wyszukiwarka dopasowuje początek nazwy: InPostu -> InPos
    return qids


def similar_names(a, b):
    # te same słowa z dokładnością do końcówki: Cracovii ~ Cracovia, Krakowie ~ Kraków
    a, b = a.lower().split(), b.lower().split()
    return len(a) == len(b) and all(x[:max(3, len(y) - 2)] == y[:max(3, len(y) - 2)] for x, y in zip(a, b))


TYPE_QIDS = {"PER": {"Q5"},
             "ORG": {"Q4830453", "Q783794", "Q43229", "Q891723", "Q6881511", "Q167037", "Q476028", "Q3918", "Q22687"},
             "LOC": {"Q515", "Q6256", "Q1549591", "Q3957", "Q532", "Q4022", "Q5119", "Q925381", "Q82794"}}
TYPE_WORDS = {"PER": [],
              "ORG": ["przedsiębiorstwo", "firma", "spółka", "klub", "drużyna", "bank", "producent", "organizacja",
                      "uczelnia", "uniwersytet", "instytucja", "koncern", "operator", "ministerstwo", "urząd", "organ",
                      "służba", "grupa", "wydawca", "fundacja", "company", "club", "team", "organization",
                      "manufacturer", "university", "band", "agency", "ministry", "corporation", "business"],
              "LOC": ["miasto", "wieś", "państwo", "stolica", "rzeka", "pasmo", "region", "gmina", "dzielnica", "kraj",
                      "województwo", "wyspa", "jezioro", "kontynent", "city", "country", "river", "village", "town",
                      "capital", "mountain"]}
# słowa (początki słów) opisujące dziedzinę - porównujemy kontekst tekstu z opisem kandydata
TOPICS = {"piłka nożna": ["piłk", "piłkar", "gol", "bramk", "napastnik", "kapitan"],
          "hokej": ["hoke", "lodowisk", "krąż"],
          "sport": ["mecz", "klub", "drużyn", "sport", "trener", "kibic", "lig", "turniej", "skok"],
          "motoryzacja": ["samoch", "motoryz", "pojazd", "silnik", "elektryczn"],
          "zegarki": ["zegar", "chronometr"],
          "muzyka": ["muzy", "zespół", "koncert", "album", "rock"],
          "zwierzęta": ["zoo", "zwierz", "gatun", "ssak"],
          "gastronomia": ["restaurac", "kawiar", "kuchar", "kelner", "lokal"],
          "farmacja": ["lek", "farmac", "pharma"],
          "geografia": ["rzek", "wylał", "górsk", "pasm", "beskid"],
          "finanse": ["bank", "kredyt", "akcj", "giełd", "inflac", "stop", "finans", "ekonom"],
          "biznes": ["prezes", "przedsiębior", "menad", "menedż", "dyrektor", "zarząd", "firm", "spółk", "fabryk"],
          "polityka": ["polityk", "minist", "prezydent", "premier", "poseł", "parlament", "rząd"]}
GENERAL_TOPICS = {"sport", "finanse", "biznes", "polityka"}


def words(text):
    return re.findall(r"\w+", text.lower())


def topics_of(text):
    return {topic for topic, stems in TOPICS.items() if any(w.startswith(s) for w in words(text) for s in stems)}


def type_matches(info, ent_type):
    if set(info["types"]) & TYPE_QIDS[ent_type]:
        return True
    return any(word in info["description"].lower() for word in TYPE_WORDS[ent_type])


def link_entity(entity, context, strategy="context"):
    qids = get_candidates(entity)
    if not qids:
        return {"qid": "NIL", "nil_reason": "brak kandydatów", "candidates": []}
    infos = get_entities(qids)
    if strategy == "first":
        info = infos.get(qids[0], {})
        return {"qid": qids[0], "label": info.get("label"), "description": info.get("description"), "candidates": qids}

    context_topics = topics_of(context)
    context_stems = {w[:5] for w in words(context) if len(w) > 3 and w not in words(entity["text"])}
    scored = []
    for rank, qid in enumerate(qids):
        info = infos.get(qid)
        if info is None or not type_matches(info, entity["type"]):
            continue
        candidate_topics = topics_of(info["description"])
        special = candidate_topics - GENERAL_TOPICS
        special_context = context_topics - GENERAL_TOPICS
        if special and special_context and not special & special_context:
            continue  # sprzeczna dziedzina, np. producent samochodów w tekście o restauracji
        names = [n.lower() for n in info["names"]]
        if entity["base"].lower() in names or entity["text"].lower() in names:
            name_match = 2
        elif any(similar_names(entity["text"], n) or similar_names(entity["base"], n) for n in names):
            name_match = 1
        else:
            name_match = 0
        support = 2 * len(candidate_topics & context_topics) + len(context_stems & {w[:5] for w in words(info["description"])})
        score = name_match + support + 1 / (rank + 1)
        scored.append((score, name_match, support, info["sitelinks"], qid))

    if not scored:
        return {"qid": "NIL", "nil_reason": "brak kandydata zgodnego z typem i kontekstem", "candidates": qids}
    scored.sort(reverse=True)
    score, name_match, support, sitelinks, qid = scored[0]
    rivals = [s for s in scored[1:] if s[1] and s[3] * 3 > sitelinks]  # inne, podobnie popularne obiekty o tej nazwie
    namesakes = [s for s in scored[1:] if s[1] == 2]
    if not name_match and support == 0:
        return {"qid": "NIL", "nil_reason": "nazwa i kontekst nie pasują", "candidates": qids}
    if entity["type"] == "PER" and support == 0 and (namesakes or sitelinks < 5):
        return {"qid": "NIL", "nil_reason": "osoba bez potwierdzenia w kontekście", "candidates": qids}
    if support == 0 and rivals:
        return {"qid": "NIL", "nil_reason": "nazwa wieloznaczna bez wskazówek w kontekście", "candidates": qids}
    if support == 0 and sitelinks <= 1:
        return {"qid": "NIL", "nil_reason": "mało znany obiekt bez potwierdzenia w kontekście", "candidates": qids}
    return {"qid": qid, "label": infos[qid]["label"], "description": infos[qid]["description"], "candidates": qids}

# ---------------- relacje i zdarzenia ----------------

ROLE_WORDS = r"(?:wice)?prezes\w*|dyrektor\w*|kierownik\w*|rzeczni\w*|anality\w*|pracuje w|pracownik\w*|właściciel\w*|założy\w*|szef\w*|członk\w* zarządu|trener\w*"
# sprawdzamy formy wyrazów, bo lematyzator myli się np. dla "zatrudni"; "zatrudnia" (stan) pomijamy
TRIGGERS = {"INVESTMENT": r"^(?:zainwest|inwestycj|przeznacz)",
            "OPENING": r"^(?:otworz|otwar|otwier|uruchom)",
            "HIRING": r"^(?:zatrudni(?!a)|rekrut)"}


def sentence_of(doc, position):
    for i, sent in enumerate(doc.sents):
        if sent.start_char <= position < sent.end_char:
            return i
    return -1


def extract_relations(text, doc, entities):
    relations = []
    for a in entities:
        for b in entities:
            if a["start"] >= b["start"] or sentence_of(doc, a["start"]) != sentence_of(doc, b["start"]):
                continue
            gap = text[a["end"]:b["start"]]
            before = text[max(0, a["start"] - 25):a["start"]]
            if len(gap) > 45:
                continue  # samo współwystępowanie w zdaniu nie wystarcza
            pair = (a["type"], b["type"])
            relation = None
            if pair == ("PER", "ORG") and re.search(ROLE_WORDS, gap, re.I):
                relation = (a, "pracuje_w", b)
            elif pair == ("ORG", "PER") and gap.strip(" ,") == "" and re.search("(?:" + ROLE_WORDS + r")\s*$", before, re.I):
                relation = (b, "pracuje_w", a)
            elif pair == ("ORG", "LOC") and re.search(r"siedzib", gap):
                relation = (a, "siedziba_w", b)
            elif pair == ("ORG", "ORG") and re.search(r"przej[ęe]|kupi", gap):
                relation = (b, "przejęła", a) if "przez" in gap else (a, "przejęła", b)
            if relation:
                head, name, tail = relation
                relations.append({"head": head["text"], "relation": name, "tail": tail["text"],
                                  "head_start": head["start"], "tail_start": tail["start"]})
    return relations


def extract_events(doc, entities):
    events = []
    for sent in doc.sents:
        in_sentence = [e for e in entities if sent.start_char <= e["start"] < sent.end_char]
        found = set()
        for token in sent:
            for event_type, pattern in TRIGGERS.items():
                if not re.search(pattern, token.text.lower()) or event_type in found:
                    continue
                found.add(event_type)
                orgs = [e for e in in_sentence if e["type"] == "ORG"]
                locs = [e for e in in_sentence if e["type"] == "LOC"]
                locs_after = [e for e in locs if e["start"] > token.idx]
                dates = [e for e in in_sentence if e["type"] == "DATE"]
                money = [e for e in in_sentence if e["type"] == "MONEY"]
                event = {"event_type": event_type, "trigger": token.text,
                         "organization": orgs[0]["base"] if orgs else None,
                         "amount": None, "currency": None,
                         "location": (locs_after or locs)[0]["base"] if locs else None,
                         "date": dates[0].get("value") if dates else None}
                if event_type == "INVESTMENT" and money and money[0].get("value"):
                    event["amount"] = money[0]["value"]["amount"]
                    event["currency"] = money[0]["value"]["currency"]
                events.append(event)
    return events

# ---------------- cały proces ----------------


def process_text(text, method="spacy", linking="context", entities=None):
    doc = nlp(text)
    if entities is not None:
        entities = [{k: e[k] for k in ("text", "type", "start", "end")} for e in entities]  # np. encje złote
    elif method == "rules":
        entities = ner_rules(text)
    else:
        # modele ML nie znają kwot i procentów, więc dokładamy je z reguł
        numbers = [e for e in ner_rules(text) if e["type"] in ("MONEY", "PERCENT")]
        entities = remove_overlaps(NER_METHODS[method](text) + numbers)
    for e in entities:
        if e["type"] in ("DATE", "MONEY", "PERCENT"):
            e["value"] = normalize(e)
            continue
        e["base"] = base_form(doc, e)
        if linking != "none":
            e.update(link_entity(e, text, linking))
    return {"text": text, "entities": entities,
            "relations": extract_relations(text, doc, entities), "events": extract_events(doc, entities)}


def load_documents(path):
    if path.endswith(".txt"):
        return [{"id": os.path.basename(path), "text": open(path, encoding="utf-8").read().strip()}]
    if path.endswith(".jsonl"):
        lines = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    else:
        lines = json.load(open(path, encoding="utf-8"))
    documents = []
    for i, item in enumerate(lines):
        if isinstance(item, str):
            item = {"text": item}
        documents.append({"id": item.get("id", f"doc{i + 1}"), "text": item["text"]})
    return documents


def save_results(results, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    if path.endswith(".jsonl"):
        with open(path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    elif path.endswith(".csv"):
        rows = [{"id": r["id"], "text": r["text"],
                 "entities": json.dumps(r["entities"], ensure_ascii=False),
                 "relations": json.dumps(r["relations"], ensure_ascii=False),
                 "events": json.dumps(r["events"], ensure_ascii=False)} for r in results]
        pd.DataFrame(rows).to_csv(path, index=False)
    else:
        json.dump(results, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)

# ---------------- ocena NER ----------------


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0
    return precision, recall, f1


def evaluate_ner(gold_docs, predictions, types):
    tp = fp = fn = 0
    for doc, pred in zip(gold_docs, predictions):
        gold_set = {(e["start"], e["end"], e["type"]) for e in doc["entities"] if e["type"] in types}
        pred_set = {(e["start"], e["end"], e["type"]) for e in pred if e["type"] in types}
        tp += len(gold_set & pred_set)
        fp += len(pred_set - gold_set)
        fn += len(gold_set - pred_set)
    precision, recall, f1 = prf(tp, fp, fn)
    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3), "tp": tp, "fp": fp, "fn": fn}


def compare_ner(gold_docs, methods, types=("PER", "ORG", "LOC")):
    rows = []
    for method in methods:
        NER_METHODS[method]("Rozgrzewka modelu.")
        start = time.time()
        predictions = [NER_METHODS[method](d["text"]) for d in gold_docs]
        ms = (time.time() - start) / len(gold_docs) * 1000
        rows.append(dict(model=method, **evaluate_ner(gold_docs, predictions, types), ms_per_doc=round(ms, 1)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ekstrakcja informacji z polskich tekstów")
    parser.add_argument("--input", help="plik .txt, .json lub .jsonl")
    parser.add_argument("--text", help="pojedynczy tekst do analizy")
    parser.add_argument("--output", help="plik wynikowy .jsonl, .json lub .csv")
    parser.add_argument("--model", default="spacy", choices=list(NER_METHODS))
    parser.add_argument("--linking", default="context", choices=["context", "first", "none"])
    parser.add_argument("--compare", help="porównanie modeli NER, np. rules,spacy,stanza")
    parser.add_argument("--gold", default="data/gold.jsonl")
    args = parser.parse_args()

    if args.compare:
        gold = [json.loads(line) for line in open(args.gold, encoding="utf-8") if '"split": "test"' in line]
        table = pd.concat([compare_ner(gold, args.compare.split(","), ("PER", "ORG", "LOC")).assign(typy="PER/ORG/LOC"),
                           compare_ner(gold, args.compare.split(","), ("DATE", "MONEY", "PERCENT")).assign(typy="DATE/MONEY/PERCENT")])
        print(table.to_string(index=False))
        if args.output:
            table.to_csv(args.output, index=False)
    else:
        documents = [{"id": "text", "text": args.text}] if args.text else load_documents(args.input)
        results = []
        for d in documents:
            results.append(dict(id=d["id"], **process_text(d["text"], args.model, args.linking)))
        save_cache()
        if args.output:
            save_results(results, args.output)
            print("Zapisano", len(results), "wyników do", args.output)
        else:
            print(json.dumps(results, ensure_ascii=False, indent=2))
