# Raport – Agentic AI Chatbot (Discord)

Kod i testy: `sentiment_bot.ipynb` (sekcje 8–10). Dane: `data/games.json`. Wyniki: `results/agent_router.csv`, `results/agent_tests.csv`. System jest podpięty pod istniejącego bota Discord (`discord.py`), obok komend analizy sentymentu.

## 1. Architektura

Przepływ obsługi zapytania użytkownika (`/ask <pytanie>`):

1. **Model decyzyjny (router) – `qwen3:0.6b` (0,6B parametrów, Ollama):** analizuje wiadomość i zwraca ustrukturyzowany JSON (`format` ze schematem) z polami `reason` i `action` (jedna z 5 akcji: `DIRECT_ANSWER`, `DATABASE_QUERY`, `SEMANTIC_SEARCH`, `TOOL_CALL`, `CLARIFICATION`).
2. **Główny LLM z Function Calling – `qwen3:4b` (Ollama):** dostaje zbiór narzędzi odpowiadający wybranej ścieżce, sam wybiera funkcje i ich argumenty oraz wykonuje do 4 kroków wywołań (w tym wielokrotne wywołania w ramach jednego zapytania).
3. **Bazy danych i zewnętrzne API:**
   - **DuckDB:** 35 gier z `data/games.json` (zapytania SQL `SELECT`, filtrowanie, agregowanie, porównywanie),
   - **ChromaDB + `paraphrase-multilingual-MiniLM-L12-v2`:** wyszukiwanie wektorowe po opisach gier (RAG),
   - **Wikipedia REST API:** aktualne opisy gier i studiów z zewnątrz (`pl.wikipedia.org`, fallback `en.wikipedia.org`).

## 2. Narzędzia (6 funkcji)

| Narzędzie | Ścieżki | Działanie |
| --- | --- | --- |
| `query_database(sql)` | `DATABASE_QUERY`, `TOOL_CALL` | bezpieczne zapytania `SELECT` w DuckDB (blokada zapisu/usuwania) |
| `semantic_search(query, top_k)` | `SEMANTIC_SEARCH` | wyszukiwanie wektorowe w ChromaDB (RAG, odległość cosinusowa) |
| `calculate_statistics(metric, group_by, genre)` | `DATABASE_QUERY`, `TOOL_CALL` | liczba, średnia, min, max, suma po wybranej kolumnie |
| `compare_records(game_a, game_b)` | wszystkie narzędziowe | porównanie dwóch gier z różnicami oceny, ceny, czasu gry i sprzedaży |
| `get_document(title)` | wszystkie narzędziowe | pobranie pełnego opisu i parametrów jednej gry |
| `get_external_data(query)` | `TOOL_CALL` | pobranie podsumowania artykułu z API Wikipedii |

Gdy zapytanie nie zwraca rekordów lub gra nie istnieje w bazie, narzędzie zwraca `found: false` z komunikatem, a LLM informuje użytkownika o braku danych zamiast zmyślać.

## 3. Wyniki modelu decyzyjnego (`qwen3:0.6b`, 15 pytań)

Skuteczność: **80,0% (12/15)**, średni czas decyzji: około **0,9 s**, 100% poprawnych JSON-ów dzięki schematowi `format`.

| Akcja | Trafione | Przykładowe pytanie |
| --- | --- | --- |
| `DIRECT_ANSWER` | 3/3 | „Wyjaśnij, co oznacza skrót FPS w grach.” |
| `DATABASE_QUERY` | 2/3 | „Jakie gry mają metascore co najmniej 95?” |
| `SEMANTIC_SEARCH` | 3/3 | „Poleć mi grę kooperacyjną dla dwóch osób na kanapę.” |
| `TOOL_CALL` | 2/3 | „Pobierz z Wikipedii opis gry Hollow Knight.” |
| `CLARIFICATION` | 2/3 | „Pomóż mi coś wybrać.” |

Błędy (3/15): „Ile gier w bazie ma tryb multiplayer?” trafiło do `SEMANTIC_SEARCH`, złożone pytanie o Valve i porównanie z bazą trafiło do `DATABASE_QUERY`, a „Porównaj tamtą grę z tą drugą.” do `SEMANTIC_SEARCH`.

## 4. Testy całego agenta (`qwen3:4b`)

| Pytanie | Akcja | Wywołane narzędzia | Czas [s] | Wynik |
| --- | --- | --- | --- | --- |
| Co oznacza skrót FPS w grach komputerowych? | `DIRECT_ANSWER` | brak | 11.7 | krótka poprawna definicja |
| Gry RPG < 200 zł i metascore ≥ 90 | `DATABASE_QUERY` | `query_database` | 21.4 | Wiedźmin 3, Disco Elysium, Skyrim |
| Porównaj Wiedźmina 3 i Elden Ring + średni metascore RPG | `DATABASE_QUERY` | `compare_records`, `calculate_statistics` | 58.4 | pełne porównanie + średnia 91,38 |
| Mroczna gra o przetrwaniu w mrozie z decyzjami moralnymi | `SEMANTIC_SEARCH` | `semantic_search` | 23.3 | Frostpunk #1, This War of Mine #2 |
| Wikipedia o CD Projekt Red + ich gry z bazy | `TOOL_CALL` | `get_external_data`, `query_database` | 76.1 | Warszawa od 2002 r. + Wiedźmin 3 i Cyberpunk 2077 |
| Powiedz coś o tamtej grze. | `CLARIFICATION` | brak | 14.0 | prośba o tytuł, gatunek, cenę lub klimat |
| Ile kosztuje GTA VI i jaki ma metascore w naszej bazie? | `DATABASE_QUERY` | `get_document` | 10.9 | uczciwa informacja o braku gry w bazie |

## 5. Integracja z Discordem

Do istniejącego bota w `sentiment_bot.ipynb` dodano 3 komendy slash:
- `/ask <pytanie>` – wywołuje `ask_agent` w osobnym wątku (`asyncio.to_thread`) po `interaction.response.defer(thinking=True)`, wypisuje akcję routera, użyte narzędzia, czas i odpowiedź (z przycięciem do limitu 2000 znaków Discorda),
- `/router <pytanie>` – zwraca czysty JSON z modelu `qwen3:0.6b`,
- `/games` – pokazuje podsumowanie bazy (35 gier, gatunki, średni Metascore, listę narzędzi).

Dotychczasowe komendy (`/sentiment`, `/model`, `/compare`, `/stats`) działają bez zmian.

## 6. Wnioski

1. Rozdzielenie ról działa dobrze: mały router (`qwen3:0.6b`) odpowiada w ~0,9 s i ogranicza zbiór narzędzi dla większego LLM-a (`qwen3:4b`), co zmniejsza liczbę błędnych wywołań.
2. `qwen3:4b` samodzielnie łączy dwa różne narzędzia w jednym zapytaniu (np. Wikipedia + DuckDB albo porównanie + statystyki).
3. DuckDB i ChromaDB dobrze się uzupełniają: SQL daje dokładne liczby i filtry, a embeddingi znajdują gry po opisie i klimacie.
4. Przy zapytaniach po polsku LLM potrafi przetłumaczyć tytuł w argumencie narzędzia („Wiedźmina 3” → „The Witcher 3”), więc dopasowanie odmiany i prostych aliasów po stronie narzędzia jest bardzo przydatne.
5. Na CPU odpowiedź agenta trwa 11–76 s, dlatego `defer()` i uruchomienie w tle (`asyncio.to_thread`) są konieczne w Discordzie.
