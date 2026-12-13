from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


DISCIPLINES = ("MD", "WD", "XD")
REQUIRED_COLUMNS = {"date", "discipline", "team1", "team2", "winner", "score"}
SCORE_PATTERN = re.compile(r"(\d+)\s*-\s*(\d+)")


def normalize_name(value: Any) -> str:
    if pd.isna(value):
        raise ValueError("Nama pemain kosong ditemukan.")
    return " ".join(str(value).strip().split())


def name_key(value: str) -> str:
    return normalize_name(value).casefold()


def load_aliases(path: str | Path | None) -> dict[str, str]:
    if path is None or not Path(path).exists():
        return {}
    aliases = pd.read_csv(path, dtype="string").fillna("")
    if not {"alias", "canonical_name"}.issubset(aliases.columns):
        raise ValueError("Berkas alias harus memiliki kolom alias,canonical_name.")

    mapping: dict[str, str] = {}
    for row in aliases.itertuples(index=False):
        alias = normalize_name(row.alias)
        canonical = normalize_name(row.canonical_name)
        key = name_key(alias)
        if not alias or not canonical:
            continue
        if key in mapping and name_key(mapping[key]) != name_key(canonical):
            raise ValueError(f"Alias {alias!r} dipetakan ke lebih dari satu nama.")
        mapping[key] = canonical
    return mapping


def canonicalize_name(value: Any, aliases: dict[str, str]) -> str:
    name = normalize_name(value)
    return aliases.get(name_key(name), name)


def parse_pair(value: Any, aliases: dict[str, str] | None = None) -> tuple[str, str]:
    if pd.isna(value):
        raise ValueError("Nama pasangan kosong ditemukan.")
    names = [part.strip() for part in re.split(r"\s*/\s*", str(value)) if part.strip()]
    if aliases:
        names = [canonicalize_name(name, aliases) for name in names]
    if len(names) != 2:
        raise ValueError(f"Sisi ganda harus berisi tepat dua pemain: {value!r}")
    if len({name_key(name) for name in names}) != 2:
        raise ValueError(f"Satu pemain tercatat dua kali dalam satu pasangan: {value!r}")
    return names[0], names[1]


def parse_score(value: Any) -> tuple[tuple[int, int], ...]:
    if pd.isna(value):
        return ()
    return tuple((int(a), int(b)) for a, b in SCORE_PATTERN.findall(str(value)))


def load_matches(
    path: str | Path,
    aliases_path: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    source = pd.read_csv(path)
    missing = REQUIRED_COLUMNS - set(source.columns)
    if missing:
        raise ValueError(f"Kolom wajib tidak tersedia: {sorted(missing)}")

    duplicate_count = int(source.duplicated().sum())
    frame = source.drop_duplicates().copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["discipline"] = (
        frame["discipline"].astype("string").str.strip().str.upper()
    )
    frame["winner"] = pd.to_numeric(frame["winner"], errors="coerce")

    frame = frame.loc[
        frame["discipline"].isin(DISCIPLINES)
        & frame["date"].dt.year.between(2022, 2025)
    ].copy()
    if frame.empty:
        raise ValueError("Tidak ditemukan pertandingan MD/WD/XD pada periode 2022-2025.")

    invalid = frame["date"].isna() | ~frame["winner"].isin([1, 2])
    if invalid.any():
        indices = frame.index[invalid].tolist()[:10]
        raise ValueError(f"Tanggal atau winner tidak valid pada baris: {indices}")

    aliases = load_aliases(aliases_path)
    frame["team1_players"] = frame["team1"].map(lambda value: parse_pair(value, aliases))
    frame["team2_players"] = frame["team2"].map(lambda value: parse_pair(value, aliases))
    frame["score_games"] = frame["score"].map(parse_score)
    frame = frame.sort_values(["date"], kind="stable").reset_index(drop=True)
    frame.insert(0, "match_id", np.arange(len(frame), dtype=np.int64))

    pair_seen: set[tuple[str, tuple[str, str]]] = set()
    alias_collisions: Counter[str] = Counter()
    canonical_display: dict[str, str] = {}
    for row in frame.itertuples():
        for player in row.team1_players + row.team2_players:
            key = name_key(player)
            canonical_display.setdefault(key, player)
            alias_collisions[key] += 1
        for players in (row.team1_players, row.team2_players):
            pair_seen.add(
                (row.discipline, tuple(sorted(name_key(name) for name in players)))
            )

    quality = {
        "source_rows": int(len(source)),
        "exact_duplicates_removed": duplicate_count,
        "project_rows": int(len(frame)),
        "rows_by_year": {
            str(int(year)): int(count)
            for year, count in frame.groupby(frame["date"].dt.year).size().items()
        },
        "rows_by_discipline": {
            str(discipline): int(count)
            for discipline, count in frame["discipline"].value_counts().items()
        },
        "unique_players_casefolded": int(len(canonical_display)),
        "unique_pairs_by_discipline": int(len(pair_seen)),
        "unparsed_score_rows": int(frame["score_games"].map(len).eq(0).sum()),
        "rows_with_missing_optional_fields": {
            str(column): int(count)
            for column, count in frame.isna().sum().items()
            if count and column not in {"team1_players", "team2_players", "score_games"}
        },
        "manual_aliases_applied": int(len(aliases)),
    }
    return frame, quality


def split_dates(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    date = frame["date"]
    return {
        "train": frame.loc[
            date.between(pd.Timestamp("2022-01-01"), pd.Timestamp("2024-06-30"))
        ].copy(),
        "validation": frame.loc[
            date.between(pd.Timestamp("2024-07-01"), pd.Timestamp("2024-12-31"))
        ].copy(),
        "test": frame.loc[
            date.between(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"))
        ].copy(),
    }


def parse_bool(value: Any) -> float:
    if pd.isna(value):
        return 0.0
    if isinstance(value, (bool, np.bool_)):
        return float(value)
    return float(str(value).strip().casefold() in {"true", "1", "yes", "y"})


def write_quality_report(quality: dict[str, Any], path: str | Path) -> None:
    Path(path).write_text(json.dumps(quality, indent=2, ensure_ascii=False) + "\n")


def load_historical_doubles(directory: str | Path) -> pd.DataFrame:
    """Convert the three archive-3 doubles files to the matches.csv schema."""
    player_columns = (
        "team_one_player_one", "team_one_player_two",
        "team_two_player_one", "team_two_player_two",
    )
    score_columns = ("game_1_score", "game_2_score", "game_3_score")
    countries = ("t1_p1_country_raw", "t1_p2_country_raw", "t2_p1_country_raw", "t2_p2_country_raw")
    rounds = {
        "Qualification quarter final": "Q Qual. QF",
        "Qualification round of 16": "Q Qual. R16",
        "Round of 32": "R32",
        "Round of 16": "R16",
        "Quarter final": "QF",
        "Semi final": "SF",
        "Round 1": "R1",
        "Round 2": "R2",
        "Round 3": "R3",
    }
    frames = []
    for discipline in DISCIPLINES:
        path = Path(directory) / f"{discipline.lower()}.csv"
        raw = pd.read_csv(path)
        required = {"date", "tournament", "tournament_type", "round", "discipline", "winner",
                    *player_columns, *score_columns}
        if missing := required - set(raw.columns):
            raise ValueError(f"{path}: kolom wajib hilang: {sorted(missing)}")
        if not raw["discipline"].astype(str).str.strip().str.upper().eq(discipline).all():
            raise ValueError(f"{path}: nomor pertandingan harus {discipline}.")

        frame = raw[["tournament", "round", "winner"]].copy()
        frame["date"] = pd.to_datetime(raw["date"], format="%d-%m-%Y", errors="coerce")
        frame["discipline"] = discipline
        frame["tier"] = raw["tournament_type"]
        frame["round"] = raw["round"].replace(rounds)
        frame["host_location"] = raw.get("country")
        for side, (first, second) in enumerate((player_columns[:2], player_columns[2:]), 1):
            a, b = raw[first].astype("string").str.strip(), raw[second].astype("string").str.strip()
            frame[f"team{side}"] = (a + " / " + b).where(a.ne("") & b.ne(""))
        frame["score"] = raw[list(score_columns)].apply(
            lambda games: " ".join(games.dropna().astype(str)), axis=1
        )
        for column, player in zip(countries, player_columns):
            frame[column] = raw.get(f"{player}_nationality")
        frame["sumber_data"] = f"archive-3/{path.name}"
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def recover_historical_doubles(
    archive: pd.DataFrame, reference: pd.DataFrame
) -> tuple[pd.DataFrame, pd.Series]:
    """Recover incomplete teams only when an oriented match is uniquely corroborated."""
    def player_key(name: str) -> tuple[str, ...]:
        name = re.sub(r"\[\d+\]", "", name)
        name = unicodedata.normalize("NFKC", name).casefold()
        return tuple(sorted(re.findall(r"[^\W_]+", name)))

    def team(text: Any) -> tuple[str, str] | None:
        try:
            pair = parse_pair(text)
        except ValueError:
            return None
        return pair if player_key(pair[0]) != player_key(pair[1]) else None

    def match_key(date, discipline, first, winner, score):
        return date, discipline, tuple(sorted(map(player_key, first))), winner, score

    def home(row, column):
        value = getattr(row, column, None)
        return None if pd.isna(value) else str(value).strip().casefold() in {"true", "1", "yes"}

    by_match = defaultdict(set)
    columns = ["date", "discipline", "team1", "team2", "score", "winner"]
    columns += [c for c in ("team1_at_home", "team2_at_home") if c in reference]
    for row in reference[columns].drop_duplicates().itertuples(index=False):
        a, b = team(row.team1), team(row.team2)
        score = parse_score(row.score)
        if not a or not b or len(score) < 2 or pd.isna(row.date) or row.winner not in (1, 2):
            continue
        ha, hb = home(row, "team1_at_home"), home(row, "team2_at_home")
        by_match[match_key(row.date, row.discipline, a, row.winner, score)].add((a, b, ha, hb))
        flipped = tuple((y, x) for x, y in score)
        by_match[match_key(row.date, row.discipline, b, 3 - row.winner, flipped)].add((b, a, hb, ha))

    recovered = []
    status = Counter()
    for row in archive.itertuples(index=False):
        a, b = team(row.team1), team(row.team2)
        if not a or row.winner not in (1, 2):
            status["label_atau_tim_1_tidak_valid"] += 1
            continue
        if b:
            recovered.append(row._asdict())
            status["susunan_sudah_lengkap"] += 1
            continue
        opponent_names = [part.strip() for part in str(row.team2).split("/") if part.strip()]
        known = set(map(player_key, opponent_names))
        score = parse_score(row.score)
        key = match_key(row.date, row.discipline, a, row.winner, score)
        options = [match for match in by_match.get(key, ()) if known and known <= set(map(player_key, match[1]))]
        if len(options) != 1:
            status["tanpa_kecocokan_unik"] += 1
            continue

        ref_a, ref_b, home_a, home_b = options[0]
        codes_a = dict(zip(map(player_key, a), (row.t1_p1_country_raw, row.t1_p2_country_raw)))
        codes_b = dict(zip(map(player_key, opponent_names), (row.t2_p1_country_raw, row.t2_p2_country_raw)))
        record = row._asdict()
        record.update(
            team1=" / ".join(ref_a), team2=" / ".join(ref_b),
            team1_at_home=home_a, team2_at_home=home_b,
            t1_p1_country_raw=codes_a.get(player_key(ref_a[0])),
            t1_p2_country_raw=codes_a.get(player_key(ref_a[1])),
            t2_p1_country_raw=codes_b.get(player_key(ref_b[0])),
            t2_p2_country_raw=codes_b.get(player_key(ref_b[1])),
        )
        recovered.append(record)
        status["tim_2_dipulihkan"] += 1

    if not recovered:
        return archive.iloc[:0].copy(), pd.Series(status, dtype=int)
    return pd.DataFrame(recovered), pd.Series(status, dtype=int)


def load_historical_country_map(
    directory: str | Path, *, require_consensus: bool = False
) -> dict[str, str]:
    """Map names to the leading historical code, optionally requiring all records to agree."""
    root = Path(directory)
    votes: dict[str, Counter[str]] = defaultdict(Counter)
    schemas = (
        ("team_one_player_one", "team_one_player_one_nationality"),
        ("team_one_player_two", "team_one_player_two_nationality"),
        ("team_two_player_one", "team_two_player_one_nationality"),
        ("team_two_player_two", "team_two_player_two_nationality"),
    )
    for discipline in DISCIPLINES:
        path = root / f"{discipline.lower()}.csv"
        if not path.exists():
            continue
        frame = pd.read_csv(path, usecols=lambda column: column in {c for pair in schemas for c in pair})
        for name_column, country_column in schemas:
            if name_column not in frame or country_column not in frame:
                continue
            for name, country in zip(frame[name_column], frame[country_column]):
                if pd.isna(name) or pd.isna(country):
                    continue
                code = str(country).strip().upper()
                if code and code not in {"NAN", "NONE"}:
                    votes[name_key(str(name))][code] += 1
    country_map: dict[str, str] = {}
    for player, counts in votes.items():
        most_common = counts.most_common()
        if len(most_common) == 1 or (
            not require_consensus and most_common[0][1] > most_common[1][1]
        ):
            country_map[player] = most_common[0][0]
    return country_map

