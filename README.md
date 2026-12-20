# ChatBot TODO + NLP (Slack)

Bot w Slacku do zarządzania listą zadań TODO, który wykonuje operacje NLP na treści zadań.

## Pliki

- `chatbot.ipynb` – cały kod bota: baza zadań (SQLite), operacje NLP, komendy i połączenie ze Slackiem
- `slack_manifest.yml` – konfiguracja aplikacji Slack
- `sentiment_bot.ipynb` – zadanie projektowe: Discord Sentiment Bot (opis na końcu pliku)

## Uruchomienie

1. Na [api.slack.com/apps](https://api.slack.com/apps) kliknij **Create New App → From a manifest**
   i wklej zawartość `slack_manifest.yml`.
2. **Basic Information → App-Level Tokens**: wygeneruj token ze scope `connections:write` (`xapp-...`).
3. **Install App → Install to Workspace** i skopiuj **Bot User OAuth Token** (`xoxb-...`).
4. Zainstaluj biblioteki (wymagany Python 3.12) i otwórz notatnik:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # wpisz tokeny i numer albumu
jupyter notebook chatbot.ipynb
```

5. Uruchom komórki po kolei. Ostatnia sekcja startuje bota, który działa, dopóki notatnik jest otwarty.

## Komendy

| Komenda | Opis |
| --- | --- |
| `/tasks` | wyświetla wszystkie zadania |
| `/add [treść]` | dodaje zadanie; `/add [treść] \| [id]` dodaje podzadanie zadania o podanym id |
| `/update [id] [nowa treść]` | zmienia treść zadania; `/update [id] status=done` zmienia status |
| `/delete [id]` | usuwa zadanie |
| `/task [id] [operacja]` | wykonuje operację NLP na treści zadania |
| `/prepare_data_for_classification [todo\|20newsgroups]` | nadaje etykiety zadaniom TODO (`praca`, `dom`, `nauka`) albo wczytuje 4 tematy z 20 Newsgroups; wybrany zbiór staje się aktywny |
| `/classifier cleaning "tekst" [bow\|tfidf\|embedding] [svm\|logreg]` | klasyfikuje tekst (po `clean_text`) i zwraca klasę z prawdopodobieństwem |
| `/evaluate [bow\|tfidf\|embedding] [svm\|logreg]` | macierz pomyłek oraz ACC, ERR, Precision, Recall i F1 na zbiorze testowym |

Przykład:

```text
/add Przygotować prezentację z przetwarzania języka naturalnego
Utworzono zadanie: 550e8400-e29b-41d4-a716-446655440000

/task 550e8400-e29b-41d4-a716-446655440000 bigram
[('przygotować', 'prezentację'), ('prezentację', 'z'), ('z', 'przetwarzania'), ...]
```

## Struktura zadania

| Pole | Opis |
| --- | --- |
| `id` | UUID zadania |
| `description` | treść zadania |
| `relation` | id zadania nadrzędnego (opcjonalne) |
| `status` | `todo`, `in_progress` lub `done` |
| `created_at` | data utworzenia |
| `updated_at` | data ostatniej modyfikacji |
| `label` | klasa zadania nadawana przez `/prepare_data_for_classification` |

## Operacje NLP

| Operacja | Opis |
| --- | --- |
| `tokens` | tokenizacja NLTK i spaCy obok siebie (porównanie) |
| `clean` | `clean_text`: małe litery, bez liczb, interpunkcji, znaków specjalnych, pojedynczych znaków i nadmiarowych spacji |
| `normalize` | normalizacja Unicode (NFKC), ujednolicenie cudzysłowów i myślników, małe litery, białe znaki; dodatkowo wersja bez polskich znaków |
| `unigram`, `bigram`, `trigram` | n-gramy (NLTK) |
| `xgram` | indywidualny x-gram – x z ostatniej cyfry numeru albumu (4–9 → x, 0–3 → cyfra + 4) |
| `bow` | Bag of Words (`CountVectorizer`) |
| `tfidf` | TF-IDF (`TfidfVectorizer`) |
| `stem` | stemming – algorytm Stempel (NLTK nie ma stemmera dla polskiego) |
| `lemma` | lematyzacja spaCy (`pl_core_news_sm`) |
| `stopwords` | tekst oryginalny i tekst bez stopwords (polska lista ze spaCy, bo NLTK jej nie ma) |

## Parametry Bag of Words i TF-IDF

Słownik jest budowany na treściach wszystkich zadań, a bot pokazuje wektor wybranego zadania.

| Parametr | Wartość | Znaczenie |
| --- | --- | --- |
| `lowercase` | `True` | zamiana tekstu na małe litery przed liczeniem słów |
| `ngram_range` | `(1, 2)` | w słowniku są pojedyncze słowa i pary sąsiednich słów |
| `max_features` | `50` | słownik ma maksymalnie 50 najczęstszych terminów |
| `min_df` | `1` | termin musi wystąpić w co najmniej 1 zadaniu |
| `max_df` | `1.0` | nie odrzucamy terminów występujących we wszystkich zadaniach (przy małej liczbie zadań mniejsza wartość usunęłaby prawie wszystko) |
| `binary` (BoW) | `False` | liczymy, ile razy słowo wystąpiło; `True` dawałoby tylko 0 lub 1 |
| `use_idf` (TF-IDF) | `True` | słowa występujące w wielu zadaniach dostają mniejszą wagę |
| `smooth_idf` (TF-IDF) | `True` | do liczników IDF dodawane jest 1, żeby uniknąć dzielenia przez zero |
| `sublinear_tf` (TF-IDF) | `True` | zamiast liczby wystąpień używane jest 1 + log(TF), żeby powtórzenia nie dominowały |

## Klasyfikacja tekstu

- **Metody:** Linear SVM (`LinearSVC` + `CalibratedClassifierCV` dla prawdopodobieństw) i Logistic Regression – alfabetycznie najbliższe literze K.
- **Reprezentacje:** BoW, TF-IDF oraz embedding `paraphrase-multilingual-MiniLM-L12-v2` (sentence-transformers).
- **Dane:** 75 zadań TODO z etykietami z słów kluczowych oraz 3807 wiadomości z 20 Newsgroups (grafika, hokej, medycyna, kosmos); podział 80/20, stratyfikowany, `random_state=42`.

| Zbiór | Reprezentacja | Metoda | ACC | ERR | F1 (macro) |
| --- | --- | --- | --- | --- | --- |
| 20 Newsgroups | BoW | SVM | 0.837 | 0.163 | 0.837 |
| 20 Newsgroups | BoW | LogReg | 0.854 | 0.146 | 0.855 |
| 20 Newsgroups | TF-IDF | SVM | 0.916 | 0.084 | 0.916 |
| 20 Newsgroups | TF-IDF | LogReg | 0.899 | 0.101 | 0.899 |
| 20 Newsgroups | Embedding | SVM | **0.927** | **0.073** | **0.926** |
| 20 Newsgroups | Embedding | LogReg | 0.923 | 0.077 | 0.922 |
| TODO | BoW | SVM | 0.600 | 0.400 | 0.589 |
| TODO | BoW | LogReg | 0.533 | 0.467 | 0.484 |
| TODO | TF-IDF | SVM | 0.667 | 0.333 | 0.667 |
| TODO | TF-IDF | LogReg | 0.733 | 0.267 | 0.731 |
| TODO | Embedding | SVM | 1.000 | 0.000 | 1.000 |
| TODO | Embedding | LogReg | 1.000 | 0.000 | 1.000 |

Macierze pomyłek, metryki dla każdej klasy, walidacja na własnych zdaniach i wnioski są w notatniku (sekcja 6).

---

# Discord Bot – Sentyment (RNN, LSTM, GRU) + Agent AI (Gry komputerowe)

Bot Discord łączący dwa zadania:
1. Analiza sentymentu angielskiego tekstu trzema własnymi sieciami RNN/LSTM/GRU w PyTorch (`TweetEval`).
2. **Agentic AI Chatbot o grach komputerowych**: model decyzyjny (`qwen3:0.6b`, router JSON), główny LLM z Function Calling (`qwen3:4b` w Ollama), baza strukturalna **DuckDB**, wyszukiwanie semantyczne **ChromaDB** (RAG z `paraphrase-multilingual-MiniLM-L12-v2`) oraz zewnętrzne API **Wikipedii**.

## Pliki

- `sentiment_bot.ipynb`: cały kod – sieci RNN/LSTM/GRU, baza gier (DuckDB + ChromaDB), router, narzędzia Function Calling, testy i bot Discord.
- `data/games.json`: zbiór 35 gier komputerowych (parametry liczbowe i opisy po polsku).
- `RAPORT.md`: raport z analizy sentymentu.
- `RAPORT_AGENT.md`: raport z części agentowej.
- `models/`: zapisane wagi RNN/LSTM/GRU (`rnn.pt`, `lstm.pt`, `gru.pt`), słownik (`vocab.json`) oraz czasy treningu (`train_times.json`).
- `results/agent_router.csv`, `results/agent_tests.csv`: wyniki testów routera i agenta.
- `report/`: macierze pomyłek.

## Konfiguracja Discorda i Ollamy

1. Na [discord.com/developers/applications](https://discord.com/developers/applications) kliknij **New Application**.
2. W zakładce **Bot** kliknij **Reset Token** i skopiuj token do `DISCORD_TOKEN` w pliku `.env`. Bot nie potrzebuje żadnych „Privileged Gateway Intents”.
3. W zakładce **OAuth2 → URL Generator** zaznacz scope `bot` i `applications.commands`, a w uprawnieniach **Send Messages**. Otwórz wygenerowany link i dodaj bota do swojego serwera.
4. W Discordzie włącz **Ustawienia → Zaawansowane → Tryb dewelopera**. Kliknij prawym przyciskiem nazwę serwera, wybierz **Kopiuj ID serwera** i wpisz je do `DISCORD_GUILD_ID`.
5. Zainstaluj [Ollama](https://ollama.com/) i pobierz dwa lokalne modele:

```bash
ollama pull qwen3:0.6b
ollama pull qwen3:4b
```

## Uruchomienie

```bash
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # jeśli jeszcze nie ma; uzupełnij DISCORD_TOKEN i DISCORD_GUILD_ID
jupyter notebook sentiment_bot.ipynb
```

Uruchom komórki po kolei (Ollama musi działać w tle). Gotowe wagi sieci sentymentu są w `models/`, więc trening jest pomijany. Przedostatnia komórka startuje bota Discord, a ostatnia (`await client.close()`) go zatrzymuje.

Żeby wytrenować modele RNN/LSTM/GRU od nowa, ustaw `RETRAIN = True` w pierwszej komórce albo usuń folder `models/`.

## Komendy

| Komenda | Opis |
| --- | --- |
| `/sentiment <tekst>` | sentyment aktywnego modelu: klasa i pewność |
| `/model <rnn\|lstm\|gru>` | zmiana aktywnego modelu sentymentu |
| `/compare <tekst>` | porównanie RNN, LSTM i GRU |
| `/stats` | wyniki modeli sentymentu, stan agenta i liczniki użycia |
| `/ask <pytanie>` | zapytanie do agenta AI o gry (router → Function Calling: DuckDB, ChromaDB, Wikipedia) |
| `/router <pytanie>` | podgląd decyzji JSON z modelu decyzyjnego (`qwen3:0.6b`) |
| `/games` | podsumowanie bazy gier (liczba tytułów, gatunki, dostępne narzędzia) |

Bot przetwarza tylko tekst wpisany w komendzie. Nie czyta innych wiadomości (nie ma uprawnienia *Message Content*) i nie zapisuje historii; `/stats` przechowuje wyłącznie liczniki.

## Wyniki (sentyment – TweetEval, 12 284 tweety)

| Model | Accuracy | Precision | Recall | F1 (macro) | Trening [s] | Predykcja [ms] |
| --- | --- | --- | --- | --- | --- | --- |
| RNN | 0.556 | 0.546 | 0.565 | 0.551 | 32 | 0.18 |
| **LSTM** | **0.585** | **0.577** | 0.579 | **0.577** | 96 | 0.39 |
| GRU | 0.577 | 0.565 | **0.582** | 0.571 | 80 | 0.36 |

Szczegóły: `RAPORT.md` (sentyment) oraz `RAPORT_AGENT.md` (system agentowy).

---

# Ekstrakcja informacji z polskich tekstów (NER, NEL/NED, relacje, zdarzenia)

Encje (PER, ORG, LOC, DATE, MONEY, PERCENT), linkowanie do Wikidata (QID albo `NIL`), relacje i zdarzenia.

## Pliki

- `extract.py`: kod i CLI.
- `ekstrakcja_informacji.ipynb`: eksperymenty.
- `RAPORT_IE.md`: raport.
- `data/`: teksty (`documents.jsonl`), oznaczenia (`gold.jsonl`) i cache Wikidata.
- `results/`: wyniki i porównania.

## Uruchomienie

```bash
source .venv/bin/activate
pip install -r requirements.txt
python -c "import stanza; stanza.download('pl')"   # model Stanzy, jednorazowo

python extract.py --input data/documents.jsonl --output results.jsonl --model spacy
python extract.py --input tekst.txt --output wyniki.csv --model stanza
python extract.py --text "Comarch otworzył biuro w Krakowie." --model rules
python extract.py --compare rules,spacy,stanza --output porownanie.csv
```

| Opcja | Opis |
| --- | --- |
| `--input` | `.txt`, `.json` albo `.jsonl` |
| `--text` | pojedynczy tekst |
| `--output` | `.jsonl`, `.json` albo `.csv` (bez tej opcji wynik idzie na ekran) |
| `--model` | `rules`, `spacy` (domyślnie), `stanza` |
| `--linking` | `context` (domyślnie), `first`, `none` |
| `--compare` | porównanie metod NER na teście |

Notatnik z cache Wikidata wykonuje się w około 30 s.

## Format wyniku

```json
{"id": "d001", "text": "...",
 "entities": [{"text": "Krakowie", "type": "LOC", "start": 79, "end": 87, "base": "Kraków",
               "qid": "Q31487", "label": "Kraków", "description": "...", "candidates": ["Q31487", "..."]},
              {"text": "2 miliony złotych", "type": "MONEY", "start": 46, "end": 63,
               "value": {"amount": 2000000, "currency": "PLN"}}],
 "relations": [{"head": "Comarch", "relation": "siedziba_w", "tail": "Krakowie", "head_start": 6, "tail_start": 27}],
 "events": [{"event_type": "INVESTMENT", "trigger": "zainwestowała", "organization": "Comarch",
             "amount": 2000000, "currency": "PLN", "location": "Kraków", "date": "2026-05-15"}]}
```

Nieznana nazwa dostaje `"qid": "NIL"`, a brakujący argument zdarzenia `null`.

## Zasady oznaczania

- DATE obejmuje „roku” / „r.”, ale bez przyimka; data bez roku dostaje `null`.
- „firma”, „spółka” nie należą do nazwy, chyba że są jej częścią („Bank Pekao”).
- Relacje: `pracuje_w`, `siedziba_w`, `przejęła`. Zdarzenia: `INVESTMENT`, `OPENING`, `HIRING`.

## Wyniki (test)

| NER PER/ORG/LOC | F1 | ms / tekst |
| --- | --- | --- |
| reguły | 0.863 | 0.1 |
| spaCy | 0.761 | 2.8 |
| **Stanza** | **0.931** | 27.9 |

Daty, kwoty i procenty: reguły, F1 1.0. Linkowanie: context 0.846, first 0.679. Szczegóły są w `RAPORT_IE.md`.

---

# Transformery: Encoder-only, Decoder-only, Encoder–Decoder

Porównanie trzech rodzin Transformerów (Hugging Face, lokalnie na CPU): charakterystyka, tokenizacja, zadania, QA, attention, parametry generowania i wydajność.

## Pliki

- `transformery.ipynb`: cały kod i wyniki.
- `RAPORT_TRANSFORMERY.md`: raport.
- `data/lab5.json`: teksty i pytania testowe.
- `results/lab5/`: tabele wyników (CSV).
- `report/attention_*.png`: mapy attention.

## Modele

| Rodzina | Modele |
| --- | --- |
| Encoder-only | `allegro/herbert-base-cased`, `Voicelab/herbert-base-cased-sentiment`, `deepset/xlm-roberta-base-squad2` |
| Decoder-only | `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct` |
| Encoder–Decoder | `bigscience/mt0-base`, `gsarti/opus-mt-tc-en-pl`, `sshleifer/distilbart-cnn-12-6` |

## Uruchomienie

```bash
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook transformery.ipynb
```

Za pierwszym razem modele (ok. 10 GB) pobierają się z Hugging Face. Jeśli pobieranie stoi w miejscu, pomaga `export HF_HUB_DISABLE_XET=1` przed startem Jupytera. Z pobranymi modelami cały notatnik wykonuje się w około 9 minut na CPU.

## Wyniki (QA z kontekstem, 32 pytania)

| Model | Exact Match | F1 |
| --- | --- | --- |
| **XLM-R (encoder)** | **1.000** | **1.000** |
| Qwen2.5-0.5B (decoder) | 0.469 | 0.727 |
| Qwen2.5-1.5B (decoder) | 0.500 | 0.805 |
| mT0 (encoder–decoder) | 0.875 | 0.962 |

Szczegóły są w `RAPORT_TRANSFORMERY.md`.
