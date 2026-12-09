from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from itertools import chain
import json
import multiprocessing
import os
from pathlib import Path
import re
from time import perf_counter
from urllib.parse import unquote
import numpy as np
import pandas as pd
import snowballstemmer


TOKEN = re.compile(r"(?u)\b\w\w+\b")


CYRILLIC = re.compile(r"[а-яё]")


WEB = re.compile(r"^[a-z][a-z0-9+.-]*://", re.IGNORECASE)


RUSSIAN = snowballstemmer.stemmer("russian")


CACHE_VERSION = 1


BODY_POSITIONS_LIMIT = 1536


DOC_FIELDS = ("len_title", "len_body", "len_url", "unique_body_ratio", "title_body_overlap",
              "url_depth", "url_root", "url_has_query", "url_domain_len", "url_is_ru",
              "url_is_com", "url_is_other_cyrillic", "body_title_length_ratio",
              "title_tf_l2", "body_tf_l2", "url_tf_l2")


PAIR_FIELDS = ("phrase_title", "phrase_body", "phrase_url", "query_prefix_title",
               "minspan_title", "minspan_body", "first_match_body", "body_coverage_top50",
               "body_coverage_top200", "bigram_title", "bigram_body", "title_trigram_jaccard",
               "numeric_match_title", "numeric_match_body", "query_len", "query_unique_len",
               "query_chars", "query_numeric", "query_cyrillic", "title_has_query_first_word")


SOURCE_FILES = ("objects.csv", "vkmarco-doctrain-queries.tsv", "vkmarco-doctrain-qrels.tsv",
                "vkmarco-doceval-queries.tsv", "vkmarco-docs.tsv")


def _stem(token):
    return RUSSIAN.stemWord(token.replace("ё", "е")) if CYRILLIC.search(token) else token


def read_queries(path):
    queries = {}
    with path.open(encoding="utf-8-sig") as file:
        for line in file:
            if not line.strip():
                continue
            query_id, _, query = line.rstrip("\r\n").partition("\t")
            number = int(query_id)
            if number in queries:
                raise ValueError(f"duplicate query {number} in {path.name}")
            queries[number] = query
    return queries


def _load_pairs(data_dir):
    train = pd.read_csv(data_dir / "vkmarco-doctrain-qrels.tsv", sep=r"\s+", header=None,
                        names=["QueryId", "Unused", "DocumentId", "Label"],
                        dtype={"QueryId": "int64", "DocumentId": str, "Label": "int8"})
    train = train[["QueryId", "DocumentId", "Label"]]
    test = pd.read_csv(data_dir / "objects.csv", usecols=["ObjectId", "QueryId", "DocumentId"],
                       dtype={"ObjectId": "int64", "QueryId": "int64", "DocumentId": str})
    test = test[["ObjectId", "QueryId", "DocumentId"]]
    if len(train) == 0 or len(test) == 0:
        raise ValueError("train and test pairs must be nonempty")
    if train.DocumentId.isna().any() or test.DocumentId.isna().any():
        raise ValueError("empty DocumentId in candidate pairs")
    if test.ObjectId.duplicated().any():
        raise ValueError("duplicate ObjectId in objects.csv")
    if not train.Label.between(0, 3).all():
        raise ValueError("unexpected relevance grade outside 0-3")
    return train, test


def _ngrams3(text):
    return {text[i:i + 3] for i in range(len(text) - 2)}


def _minspan(w, positions):
    """Return the size of the shortest window containing the observed query words."""
    covered = [positions[term] for term in w if term in positions]
    if len(covered) < 2:
        return -1
    events = sorted((pos, term) for term, items in enumerate(covered) for pos in items)
    counts = [0] * len(covered)
    seen = left = 0
    best = events[-1][0] - events[0][0] + 1
    for pos, term in events:
        if counts[term] == 0:
            seen += 1
        counts[term] += 1
        while seen == len(covered):
            start, discarded = events[left]
            best = min(best, pos - start + 1)
            if best == len(covered):
                return best
            counts[discarded] -= 1
            left += 1
            if counts[discarded] == 0:
                seen -= 1
    return best


def _positions(words, target):
    result = defaultdict(list)
    for pos, word in enumerate(words):
        if word in target:
            result[word].append(pos)
    return result


def _as_rows(items, ncols, dtype):
    return np.asarray(items, dtype=dtype).reshape((-1, ncols))


def _prepare(data_dir, train, test):
    train_q = read_queries(data_dir / "vkmarco-doctrain-queries.tsv")
    test_q = read_queries(data_dir / "vkmarco-doceval-queries.tsv")
    if not train_q.keys().isdisjoint(test_q):
        if any(train_q[q] != test_q[q] for q in train_q.keys() & test_q.keys()):
            raise ValueError("a QueryId maps to different train and test queries")
    queries = train_q | test_q
    query_ids, query_table = np.unique(np.concatenate([train.QueryId, test.QueryId]), return_inverse=True)
    missing = [int(qid) for qid in query_ids if qid not in queries]
    if missing:
        raise ValueError(f"queries missing from the query files: {missing[:5]}")
    query_words = [tuple(TOKEN.findall(queries[qid].lower())) for qid in query_ids]
    vocabulary = sorted(set(chain.from_iterable(query_words)))
    exact_ids = {term: index for index, term in enumerate(vocabulary)}
    raw_to_stem = {term: _stem(term) for term in vocabulary}
    stem_ids = {term: index for index, term in enumerate(sorted(set(raw_to_stem.values())))}
    qdata = []
    for qid, words in zip(query_ids, query_words):
        unique = tuple(dict.fromkeys(words))
        stems = tuple(dict.fromkeys(stem_ids[raw_to_stem[word]] for word in unique))
        qtext = queries[qid]
        joined = " ".join(words)
        qdata.append((words, unique, stems, tuple(exact_ids[word] for word in unique),
                      f" {joined} ", tuple(zip(words, words[1:])), _ngrams3(joined),
                      tuple(word for word in unique if word[0].isdigit()), len(qtext),
                      int(bool(CYRILLIC.search(qtext)))))

    documents = pd.concat([train.DocumentId, test.DocumentId], ignore_index=True)
    doc_for_pair, doc_ids = pd.factorize(documents, sort=False)
    doc_lookup = {doc.encode("utf-8"): index for index, doc in enumerate(doc_ids)}
    adjacency = np.argsort(doc_for_pair, kind="stable").astype(np.int32)
    adj_offset = np.r_[0, np.cumsum(np.bincount(doc_for_pair))]
    return (query_table.astype(np.int32), doc_for_pair.astype(np.int32), doc_lookup,
            adjacency, adj_offset, qdata, exact_ids, stem_ids)


def _doc_stats(url, title, body, title_counts, body_counts, url_counts):
    host_and_path = WEB.sub("", url, count=1)
    host, _, _ = host_and_path.partition("/")
    host = host.split("?", 1)[0].split("#", 1)[0].split(":", 1)[0].removeprefix("www.")
    tld = host.rsplit(".", 1)[-1]
    path = host_and_path.partition("/")[2].split("?", 1)[0].split("#", 1)[0]
    t_len, b_len = len(title), len(body)
    features = (t_len, b_len, sum(url_counts.values()), len(body_counts) / max(b_len, 1),
                len(title_counts.keys() & body_counts.keys()) / max(len(title_counts), 1),
                path.count("/") + bool(path), int(not path), int("?" in url), len(host),
                int(tld == "ru"), int(tld == "com"), int(tld in {"рф", "su", "by", "kz", "xn--p1ai"}),
                np.log1p(b_len) / max(np.log1p(t_len), 1.0),
                sum(v * v for v in title_counts.values()), sum(v * v for v in body_counts.values()),
                sum(v * v for v in url_counts.values()))
    return features, host


def _sum_counts(counter, exact_ids, stem_index, df, collection, stem_counts):
    for word, count in counter.items():
        exact = exact_ids.get(word)
        if exact is not None:
            df[exact] += 1
            collection[exact] += count
        idx = stem_index(word)
        if idx >= 0:
            stem_counts[idx] = stem_counts.get(idx, 0) + count


def _pair_stats(query, title_text, body_text, url_text, title_first, title_tri, title_pos, body_pos,
                title_bigram, body_bigram, title_count, body_count):
    words, unique, _, _, phrase, bigrams, query_tri, numbers, qchars, qcyr = query
    title_exact = title_count.get
    body_exact = body_count.get
    denom = max(len(unique), 1)
    earliest = [body_pos[w][0] for w in unique if w in body_pos]
    q_trigram_union = len(query_tri | title_tri)
    q_trigram = len(query_tri & title_tri) / q_trigram_union if q_trigram_union else 0.0
    return (int(bool(words) and phrase in title_text), int(bool(words) and phrase in body_text),
            int(bool(words) and phrase in url_text), int(bool(words) and title_text.startswith(phrase)),
            _minspan(unique, title_pos), _minspan(unique, body_pos), min(earliest, default=-1),
            sum(pos < 50 for pos in earliest) / denom, sum(pos < 200 for pos in earliest) / denom,
            sum(pair in title_bigram for pair in bigrams) / max(len(bigrams), 1),
            sum(pair in body_bigram for pair in bigrams) / max(len(bigrams), 1), q_trigram,
            sum(title_exact(term, 0) > 0 for term in numbers) / max(len(numbers), 1),
            sum(body_exact(term, 0) > 0 for term in numbers) / max(len(numbers), 1),
            len(words), len(unique), qchars, len(numbers), qcyr,
            int(bool(words) and title_first == words[0]))


def _init_worker(docs_path, query_table, doc_lookup, adjacency, adj_offset, qdata, exact_ids, stem_ids):
    global _WORK
    _WORK = docs_path, query_table, doc_lookup, adjacency, adj_offset, qdata, exact_ids, stem_ids


def _shard(task):
    path, query_table, doc_lookup, adjacency, adj_offset, qdata, exact_ids, stem_ids = _WORK
    start, stop = task
    nwords, nstems = len(exact_ids), len(stem_ids)
    df = [[0] * nwords for _ in range(4)]
    frequency = [[0] * nwords for _ in range(3)]
    stem_df = [[0] * nstems for _ in range(4)]
    docs, doc_features, hosts, rows, pair_features, raw_exact, raw_stem = [], [], [], [], [], [], []
    stem_prefixes = {word[:2] for word in stem_ids}

    @lru_cache(maxsize=180_000)
    def stem_index(token):
        if token.replace("ё", "е")[:2] not in stem_prefixes:
            return -1
        return stem_ids.get(_stem(token), -1)

    with path.open("rb", buffering=2 ** 20) as corpus:
        if start:
            corpus.seek(start - 1)
            if corpus.read(1) != b"\n":
                corpus.readline()
        current = corpus.tell()
        while current < stop:
            line = corpus.readline()
            if not line:
                break
            current += len(line)
            document_id, separator, content = line.partition(b"\t")
            if not separator:
                continue
            doc_index = doc_lookup.get(document_id)
            if doc_index is None:
                continue
            fields = content.decode("utf-8", errors="replace").rstrip("\r\n").split("\t", 2)
            fields += [""] * (3 - len(fields))
            url, raw_title, raw_body = fields
            url = unquote(url).lower()
            title = TOKEN.findall(raw_title.lower())
            body = TOKEN.findall(raw_body.lower())
            url_words = TOKEN.findall(re.sub(r"[_\-]", " ", url))
            zone_counts = [Counter(words) for words in (title, body, url_words)]
            stems = [{}, {}, {}]
            exact_union = zone_counts[0].keys() | zone_counts[1].keys()
            for term in exact_union & exact_ids.keys():
                df[3][exact_ids[term]] += 1
            for field, counts in enumerate(zone_counts):
                _sum_counts(counts, exact_ids, stem_index, df[field], frequency[field], stems[field])
                for term in stems[field]:
                    stem_df[field][term] += 1
            for term in stems[0].keys() | stems[1].keys():
                stem_df[3][term] += 1

            docs.append(doc_index)
            doc_row, host = _doc_stats(url, title, body, *zone_counts)
            doc_features.append(doc_row)
            hosts.append(host)

            pair_rows = adjacency[adj_offset[doc_index]:adj_offset[doc_index + 1]]
            pair_queries = [qdata[query_table[row]] for row in pair_rows]
            relevant = set(chain.from_iterable(query[1] for query in pair_queries))
            short_body = body[:BODY_POSITIONS_LIMIT]
            title_pos, body_pos = _positions(title, relevant), _positions(short_body, relevant)
            text = " ".join(title)
            title_text, body_text = f" {text} ", " " + " ".join(short_body) + " "
            url_text = " " + " ".join(url_words) + " "
            title_tri = _ngrams3(text[:800])
            title_bigram = {pair for pair in zip(title, title[1:]) if pair[0] in relevant}
            body_bigram = {pair for pair in zip(short_body, short_body[1:]) if pair[0] in relevant}
            title_first = title[0] if title else ""
            title_count, body_count, url_count = zone_counts
            title_stem, body_stem, url_stem = stems
            for row, query in zip(pair_rows, pair_queries):
                rows.append(row)
                pair_features.append(_pair_stats(query, title_text, body_text, url_text, title_first,
                                                 title_tri, title_pos, body_pos, title_bigram, body_bigram,
                                                 title_count, body_count))
                raw_exact.extend((title_count.get(w, 0), body_count.get(w, 0), url_count.get(w, 0))
                                 for w in query[1])
                raw_stem.extend((title_stem.get(w, 0), body_stem.get(w, 0), url_stem.get(w, 0))
                                for w in query[2])

    return (np.asarray(docs, dtype=np.int32), _as_rows(doc_features, len(DOC_FIELDS), np.float32), hosts,
            np.asarray(rows, dtype=np.int32), _as_rows(pair_features, len(PAIR_FIELDS), np.float32),
            _as_rows(raw_exact, 3, np.uint32), _as_rows(raw_stem, 3, np.uint32),
            np.asarray(df, dtype=np.int64), np.asarray(frequency, dtype=np.int64),
            np.asarray(stem_df, dtype=np.int64))


def _query_slots(qdata, query_table, field):
    words = [query[field] for query in qdata]
    lengths = np.asarray([len(w) for w in words], dtype=np.int32)[query_table]
    offsets = np.r_[0, np.cumsum(lengths)]
    terms = np.fromiter(chain.from_iterable(words[i] for i in query_table), np.int32, count=int(offsets[-1]))
    return offsets, terms


def _slot_indices(offsets, rows):
    lengths = offsets[rows + 1] - offsets[rows]
    cumulative = np.cumsum(lengths)
    return np.arange(int(lengths.sum())) + np.repeat(offsets[rows] - cumulative + lengths, lengths)


def _scores(output, doc_row, offsets, terms, tf, df, frequency, n_documents, average_lengths, total_lengths, stem):
    prefix = "stem_" if stem else ""
    n_pairs = len(doc_row)
    pair = np.repeat(np.arange(n_pairs, dtype=np.int32), np.diff(offsets))
    denom = np.maximum(np.diff(offsets), 1)

    def gather(values):
        return np.bincount(pair, weights=values, minlength=n_pairs)

    normalizer = 1 - np.array([0.5, 0.75, 0.25]) + np.array([0.5, 0.75, 0.25]) * doc_row[:, :3] / average_lengths
    counts = tf.astype(np.float32)
    norm = normalizer[pair, :]
    idf = np.log1p((n_documents - df + 0.5) / (df + 0.5))
    applicable = idf[:, terms]
    n_idf = np.maximum(gather(applicable[3]), 1e-8)

    def bm25(weighted, weight):
        return gather(weight * 2.2 * weighted / (1.2 + weighted))

    fields = ("title", "body", "url")
    for field, name in enumerate(fields):
        raw = counts[:, field]
        matched = raw != 0
        output[f"{prefix}bm25_{name}"] = bm25(raw / norm[:, field], applicable[field])
        label = "stem" if stem else "exact"
        output[f"{label}_coverage_{name}"] = gather(matched) / denom
        if not stem:
            output[f"idf_coverage_{name}"] = gather(matched * applicable[3]) / n_idf
            p_collection = (frequency[field, terms] + 0.5) / max(total_lengths[field], 1.0)
            mu = (30.0, 1200.0, 15.0)[field]
            length = doc_row[pair, field]
            output[f"lm_{name}"] = gather(np.log1p(raw / (mu * p_collection)) - np.log1p(length / mu))
            l2 = doc_row[:, 13 + field]
            output[f"tf_cos_{name}"] = gather(raw) / np.sqrt(np.maximum(l2, 1.0) * denom)

    weighted = counts / norm
    combined = weighted[:, 0] * 2.5 + weighted[:, 1]
    output[f"{prefix}bm25f"] = bm25(combined, applicable[3])
    if not stem:
        output["bm25f_balanced"] = bm25(weighted[:, 0] + weighted[:, 1], applicable[3])
        output["bm25f_title4"] = bm25(weighted[:, 0] * 4.0 + weighted[:, 1], applicable[3])
        output["bm25f_url"] = bm25(combined + 0.6 * weighted[:, 2], applicable[3])
        output["bm25f_per_term"] = output["bm25f"] / denom
        output["query_idf_mean"] = n_idf / denom
    matched = (counts[:, 0] + counts[:, 1]) > 0
    output[("stem" if stem else "exact") + "_coverage_all"] = gather(matched) / denom
    if not stem:
        output["idf_coverage_all"] = gather(matched * applicable[3]) / n_idf


def _extract(data_dir, train, test, workers):
    (query_table, doc_for_pair, doc_lookup, adjacency, adj_offset, qdata,
     exact_ids, stem_ids) = _prepare(data_dir, train, test)
    exact_offsets, exact_terms = _query_slots(qdata, query_table, 3)
    stem_offsets, stem_terms = _query_slots(qdata, query_table, 2)

    n_docs, n_pairs = len(doc_lookup), len(query_table)
    stats_doc = np.zeros((n_docs, len(DOC_FIELDS)), np.float32)
    stats_pair = np.zeros((n_pairs, len(PAIR_FIELDS)), np.float32)
    seen_docs = np.zeros(n_docs, dtype=bool)
    stats_pair[:, [4, 5, 6]] = -1
    hostnames = np.empty(n_docs, dtype=object)
    hostnames[:] = ""
    exact_tf = np.zeros((len(exact_terms), 3), np.uint32)
    stem_tf = np.zeros((len(stem_terms), 3), np.uint32)
    exact_df = np.zeros((4, len(exact_ids)), np.int64)
    exact_frequency = np.zeros((3, len(exact_ids)), np.int64)
    stem_df = np.zeros((4, len(stem_ids)), np.int64)
    corpus = data_dir / "vkmarco-docs.tsv"
    size = corpus.stat().st_size
    chunk_target = max(1, min(4 * workers, (size + 100_000_000 - 1) // 100_000_000))
    step = (size + chunk_target - 1) // chunk_target if size else 1
    tasks = [(i, min(i + step, size)) for i in range(0, size, step)]
    args = (corpus, query_table, doc_lookup, adjacency, adj_offset, qdata, exact_ids, stem_ids)

    def collect(result):
        (docs, doc_features, hosts, rows, pair_features, raw_exact, raw_stem,
         e_df, e_freq, s_df) = result
        if len(docs) != len(np.unique(docs)) or seen_docs[docs].any():
            raise ValueError("duplicate document ID in vkmarco-docs.tsv")
        seen_docs[docs] = True
        stats_doc[docs] = doc_features
        hostnames[docs] = hosts
        stats_pair[rows] = pair_features
        exact_tf[_slot_indices(exact_offsets, rows)] = raw_exact
        stem_tf[_slot_indices(stem_offsets, rows)] = raw_stem
        exact_df[:] += e_df
        exact_frequency[:] += e_freq
        stem_df[:] += s_df

    start = perf_counter()
    print(f"Reading {n_docs:,} candidate documents for {n_pairs:,} pairs", flush=True)
    if len(tasks) <= 1 or workers == 1:
        _init_worker(*args)
        for task in tasks:
            collect(_shard(task))
    else:
        with ProcessPoolExecutor(min(workers, len(tasks)), mp_context=multiprocessing.get_context("spawn"),
                                 initializer=_init_worker, initargs=args) as executor:
            pending = {executor.submit(_shard, task) for task in tasks}
            for complete in as_completed(pending):
                pending.remove(complete)
                collect(complete.result())
                print(f"  {len(tasks) - len(pending)}/{len(tasks)} corpus chunks, {seen_docs.sum():,} docs, "
                      f"{perf_counter() - start:.1f} s", flush=True)

    n_documents = int(seen_docs.sum())
    if n_documents == 0:
        raise ValueError("none of the requested document IDs occur in vkmarco-docs.tsv")
    total_lengths = stats_doc[:, :3].sum(axis=0, dtype=np.float64)
    avg = np.maximum(total_lengths / n_documents, 1.0)
    host_size = Counter(hostnames[seen_docs])
    doc_row = stats_doc[doc_for_pair]
    features = {name: doc_row[:, i] for i, name in enumerate(DOC_FIELDS) if not name.endswith("_tf_l2")}
    features["domain_docs"] = np.log1p(np.asarray([host_size[host] for host in hostnames], np.float32)[doc_for_pair])
    features["missing_document"] = (~seen_docs[doc_for_pair]).astype(np.float32)
    features.update({name: stats_pair[:, i] for i, name in enumerate(PAIR_FIELDS)})
    _scores(features, doc_row, exact_offsets, exact_terms, exact_tf, exact_df, exact_frequency,
            n_documents, avg, total_lengths, stem=False)
    _scores(features, doc_row, stem_offsets, stem_terms, stem_tf, stem_df, None,
            n_documents, avg, total_lengths, stem=True)
    frame = pd.DataFrame(features, dtype=np.float32)
    print(f"Built {len(frame.columns)} text features in {perf_counter() - start:.1f} s; "
          f"{n_docs - n_documents} documents missing", flush=True)
    return frame


def _cache_signature(data_dir):
    return json.dumps([CACHE_VERSION, [(name, (data_dir / name).stat().st_size,
                                        (data_dir / name).stat().st_mtime_ns) for name in SOURCE_FILES]])


def build_features(data_dir: Path, cache_dir: Path | None = None, workers: int = 8):
    """Return aligned train/test DataFrames with identifiers and float32 lexical features."""
    data_dir = Path(data_dir).resolve()
    train, test = _load_pairs(data_dir)
    workers = max(1, int(workers))
    feature_frame = None
    if cache_dir is not None:
        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"text-features-v{CACHE_VERSION}.npz"
        signature = _cache_signature(data_dir)
        if cache_path.exists():
            try:
                with np.load(cache_path, allow_pickle=False) as cache:
                    if str(cache["signature"]) == signature:
                        feature_frame = pd.DataFrame(cache["values"], columns=cache["names"])
            except (OSError, ValueError, KeyError):
                print(f"Ignoring invalid feature cache: {cache_path}", flush=True)
    if feature_frame is None:
        feature_frame = _extract(data_dir, train, test, workers)
        if cache_dir is not None:
            temporary = cache_path.with_name(f"{cache_path.stem}.{os.getpid()}.npz")
            np.savez(temporary, signature=np.asarray(signature), values=feature_frame.to_numpy(),
                     names=feature_frame.columns.to_numpy(dtype=str))
            temporary.replace(cache_path)
    else:
        print(f"Loaded {len(feature_frame.columns)} text features from {cache_path}", flush=True)
    train = train.join(feature_frame.iloc[:len(train)].reset_index(drop=True))
    test = test.join(feature_frame.iloc[len(train):].reset_index(drop=True))
    return train, test
